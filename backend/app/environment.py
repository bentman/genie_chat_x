"""Non-destructive host hardware, OS/arch/emulation, Python/.venv, and runtime detection."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from app.api.geniex import (
    GENIEX_BASE_URL,
    find_geniex_binary,
    get_cli_version,
    get_disk_info,
    get_memory_info,
)

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows fallback
    winreg = None  # type: ignore[assignment]

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_PE_MACHINE_MAP = {
    0x8664: "x64",
    0xAA64: "arm64",
    0x014C: "x86",
}
_WOW64_MACHINE_MAP = {
    0x8664: "x64",
    0xAA64: "arm64",
    0x014C: "x86",
    0x0000: "",
}
_DISPLAY_CLASS_GUID = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
_PF_AVX2_INSTRUCTIONS_AVAILABLE = 40
_CUDA_VERSION_RE = re.compile(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_NVCC_RELEASE_RE = re.compile(r"release\s+(\d+\.\d+)", re.IGNORECASE)
_CUDART_DLL_RE = re.compile(r"cudart64_(\d+)(?:_(\d+))?\.dll", re.IGNORECASE)
_CUBLAS_DLL_RE = re.compile(r"cublas64_(\d+)\.dll", re.IGNORECASE)
_CUDA_DEVICE_RE = re.compile(r"\bCUDA\d*\s*:", re.IGNORECASE)
_COMPUTE_CAP_MAP = {
    # Fallback heuristics only when nvidia-smi omits compute_cap on older drivers.
    "rtx 50": "12.0",
    "rtx 40": "8.9",
    "rtx 30": "8.6",
    "rtx 20": "7.5",
    "gtx 16": "7.5",
    "gtx 10": "6.1",
    "gtx 9": "5.2",
    "gtx 750": "5.0",
    "gtx 7": "3.5",
    "gtx 6": "3.0",
}


def app_data_dir() -> Path:
    """Return the per-user GenieChatX LocalAppData directory without mutating config."""
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local_app) / "GenieChatX"


def llama_hf_cache_dir() -> Path:
    """Return llama.exe's Hugging Face Hub cache directory (matching HF_HUB_CACHE / ~/.cache/huggingface/hub)."""
    for var in ("LLAMA_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        raw = os.environ.get(var, "").strip()
        if raw:
            return Path(raw).expanduser()
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def normalize_arch(raw: str | None) -> str:
    """Normalize architecture strings into 'x64', 'arm64', 'x86', or 'unknown'."""
    val = (raw or "").strip().lower()
    if val in {"amd64", "x86_64", "x64"}:
        return "x64"
    if val in {"arm64", "aarch64"}:
        return "arm64"
    if val in {"x86", "i386", "i686"}:
        return "x86"
    return "unknown"


def read_pe_machine(path: str | Path) -> str | None:
    """Read COFF Machine architecture from a Windows PE executable without executing it."""
    target = Path(path)
    if not target.is_file():
        return None
    try:
        with target.open("rb") as fh:
            dos = fh.read(64)
            if len(dos) < 64 or dos[:2] != b"MZ":
                return "unknown"
            pe_offset = struct.unpack_from("<I", dos, 0x3C)[0]
            if pe_offset > 1024 * 1024:
                return "unknown"
            fh.seek(pe_offset)
            pe_hdr = fh.read(6)
            if len(pe_hdr) < 6 or pe_hdr[:4] != b"PE\x00\x00":
                return "unknown"
            machine = struct.unpack_from("<H", pe_hdr, 4)[0]
            return _PE_MACHINE_MAP.get(machine, "unknown")
    except OSError:
        return None


def _run_probe(
    cmd: list[str],
    *,
    timeout: float = 5.0,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run a read-only external probe safely with CREATE_NO_WINDOW."""
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            creationflags=_CREATE_NO_WINDOW,
            check=False,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError):
        return -1, "", ""


def _parse_version_tuple(raw: str | None) -> tuple[int, ...]:
    if not raw:
        return ()
    nums = [int(part) for part in re.findall(r"\d+", raw)]
    return tuple(nums)


def _probe_is_wow64_process2() -> tuple[str | None, str | None]:
    """Return (process_arch, native_arch) via kernel32.IsWow64Process2 when available."""
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return None, None
    try:
        kernel32 = ctypes.windll.kernel32
        get_current_process = kernel32.GetCurrentProcess
        get_current_process.restype = ctypes.c_void_p
        proc_machine = ctypes.c_ushort(0)
        native_machine = ctypes.c_ushort(0)
        is_wow64_2 = getattr(kernel32, "IsWow64Process2", None)
        if is_wow64_2 is None:
            return None, None
        ok = is_wow64_2(
            get_current_process(),
            ctypes.byref(proc_machine),
            ctypes.byref(native_machine),
        )
        if not ok:
            return None, None
        native_arch = _WOW64_MACHINE_MAP.get(native_machine.value) or None
        proc_arch = _WOW64_MACHINE_MAP.get(proc_machine.value) or None
        return proc_arch, native_arch
    except Exception:
        return None, None


def detect_os_and_arch() -> dict[str, Any]:
    """Detect Windows version, native machine architecture, process architecture, and emulation."""
    system = (platform.system() or "").strip()
    is_windows = system.lower() == "windows" or sys.platform == "win32"
    win_ver_str = platform.version() or platform.release() or "unknown"
    build = 0
    major = 0
    os_label = f"{system} {platform.release()}".strip()

    if is_windows and hasattr(sys, "getwindowsversion"):
        try:
            wv = sys.getwindowsversion()
            major = int(wv.major)
            build = int(wv.build)
            win_ver_str = f"{wv.major}.{wv.minor}.{wv.build}"
            if wv.major == 10 and build >= 22000:
                os_label = f"Windows 11 (Build {build})"
            elif wv.major == 10:
                os_label = f"Windows 10 (Build {build})"
            else:
                os_label = f"Windows {wv.major}.{wv.minor} (Build {build})"
        except Exception:
            pass

    proc_arch = normalize_arch(os.environ.get("PROCESSOR_ARCHITECTURE") or platform.machine())
    env_native = normalize_arch(os.environ.get("PROCESSOR_ARCHITEW6432"))

    wow_proc, wow_native = _probe_is_wow64_process2()
    if wow_proc:
        proc_arch = wow_proc
    elif sys.maxsize > 2**32 and proc_arch == "unknown":
        proc_arch = normalize_arch(platform.machine())

    if wow_native:
        native_arch = wow_native
    elif env_native != "unknown":
        native_arch = env_native
    else:
        native_arch = proc_arch

    # Python compiled for x64 running under Prism on ARM64 reports proc=x64, native=arm64.
    if proc_arch == "unknown":
        proc_arch = normalize_arch(platform.machine())
    if native_arch == "unknown":
        native_arch = proc_arch

    emulated = native_arch != "unknown" and proc_arch != "unknown" and native_arch != proc_arch
    if emulated:
        emulation_detail = (
            f"Process is running as {proc_arch} under {native_arch} emulation; "
            f"native {native_arch} Python and runtime binaries are recommended."
        )
    else:
        emulation_detail = ""

    return {
        "osName": "windows" if is_windows else system.lower() or "unknown",
        "osLabel": os_label,
        "osVersion": win_ver_str,
        "osMajor": major,
        "osBuild": build,
        "nativeArch": native_arch,
        "processArch": proc_arch,
        "emulated": emulated,
        "emulationDetail": emulation_detail,
    }


def _read_cpu_name_from_registry() -> str | None:
    if winreg is None:
        return None
    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            text = str(val or "").strip()
            return text or None
    except OSError:
        return None


def _detect_avx2(native_arch: str) -> bool | None:
    if native_arch != "x64":
        return None
    if sys.platform != "win32" or not hasattr(ctypes, "windll"):
        return None
    try:
        fn = getattr(ctypes.windll.kernel32, "IsProcessorFeaturePresent", None)
        if fn is None:
            return None
        return bool(fn(_PF_AVX2_INSTRUCTIONS_AVAILABLE))
    except Exception:
        return None


def _detect_physical_cores() -> int | None:
    if sys.platform != "win32":
        return None
    code, out, _ = _run_probe(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum",
        ],
        timeout=4.0,
    )
    if code == 0 and out.strip().isdigit():
        cores = int(out.strip())
        return cores if cores > 0 else None
    return None


def detect_cpu_info(os_info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Detect CPU model, logical/physical cores, AVX2 support, and Qualcomm SoC hint."""
    os_data = os_info or detect_os_and_arch()
    native_arch = str(os_data.get("nativeArch") or "unknown")
    name = _read_cpu_name_from_registry() or (platform.processor() or "").strip() or "Unknown CPU"
    logical = os.cpu_count() or 0
    physical = _detect_physical_cores()
    lower = name.lower()
    is_qualcomm = any(tok in lower for tok in ("qualcomm", "snapdragon", "oryon"))
    return {
        "name": name,
        "logicalCores": logical,
        "physicalCores": physical,
        "avx2": _detect_avx2(native_arch),
        "isQualcomm": is_qualcomm,
    }


def _normalize_gpu_vendor(text: str | None) -> str:
    lower = (text or "").lower()
    if "nvidia" in lower or "geforce" in lower or "quadro" in lower or "rtx" in lower or "gtx" in lower:
        return "nvidia"
    if "amd" in lower or "radeon" in lower:
        return "amd"
    if "intel" in lower or "arc" in lower or "uhd" in lower or "iris" in lower:
        return "intel"
    if "qualcomm" in lower or "adreno" in lower:
        return "qualcomm"
    return "unknown"


def _infer_compute_cap_from_name(name: str) -> str | None:
    lower = name.lower()
    for prefix, cc in _COMPUTE_CAP_MAP.items():
        if prefix in lower:
            return cc
    return None


def _probe_nvidia_smi() -> tuple[list[dict[str, Any]], str | None]:
    """Query NVIDIA GPUs via nvidia-smi; returns (gpus, driver_max_cuda)."""
    driver_max_cuda: str | None = None
    code_hdr, out_hdr, _ = _run_probe(["nvidia-smi"], timeout=5.0)
    if code_hdr == 0 and out_hdr:
        match = _CUDA_VERSION_RE.search(out_hdr)
        if match:
            driver_max_cuda = match.group(1)

    query_fields = "index,name,memory.total,memory.free,driver_version,compute_cap"
    code, out, _ = _run_probe(
        ["nvidia-smi", f"--query-gpu={query_fields}", "--format=csv,noheader,nounits"],
        timeout=5.0,
    )
    has_cc = True
    if code != 0 or not out.strip():
        has_cc = False
        query_fields = "index,name,memory.total,memory.free,driver_version"
        code, out, _ = _run_probe(
            ["nvidia-smi", f"--query-gpu={query_fields}", "--format=csv,noheader,nounits"],
            timeout=5.0,
        )
    if code != 0 or not out.strip():
        return [], driver_max_cuda

    gpus: list[dict[str, Any]] = []
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        name = parts[1]
        try:
            total_mib = float(parts[2])
            total_bytes: int | None = int(total_mib * 1024 * 1024)
        except ValueError:
            total_bytes = None
        try:
            free_mib = float(parts[3])
            free_bytes: int | None = int(free_mib * 1024 * 1024)
        except ValueError:
            free_bytes = None
        driver_ver = parts[4] if parts[4] and parts[4].lower() != "[n/a]" else None
        cc = parts[5] if has_cc and len(parts) >= 6 and parts[5].lower() != "[n/a]" else None
        if not cc:
            cc = _infer_compute_cap_from_name(name)

        gpus.append(
            {
                "index": int(parts[0]) if parts[0].isdigit() else len(gpus),
                "vendor": "nvidia",
                "name": name,
                "totalVramBytes": total_bytes,
                "freeVramBytes": free_bytes,
                "vramStatus": "detected" if total_bytes else "unknown",
                "vramSource": "nvidia-smi",
                "driverVersion": driver_ver,
                "computeCap": cc,
                "driverMaxCuda": driver_max_cuda,
            }
        )
    return gpus, driver_max_cuda


def _probe_display_adapters_registry() -> list[dict[str, Any]]:
    """Read display adapters and 64-bit HardwareInformation.qwMemorySize from Windows registry."""
    if winreg is None:
        return []
    adapters: list[dict[str, Any]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS_GUID) as root:
            idx = 0
            while True:
                try:
                    sub_name = winreg.EnumKey(root, idx)
                except OSError:
                    break
                idx += 1
                if not sub_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub_name) as sub:
                        desc, _ = winreg.QueryValueEx(sub, "DriverDesc")
                        name = str(desc or "").strip()
                        if not name:
                            continue
                        provider = ""
                        try:
                            prov_val, _ = winreg.QueryValueEx(sub, "ProviderName")
                            provider = str(prov_val or "").strip()
                        except OSError:
                            pass
                        driver_ver = None
                        try:
                            dv, _ = winreg.QueryValueEx(sub, "DriverVersion")
                            driver_ver = str(dv or "").strip() or None
                        except OSError:
                            pass
                        vram_bytes: int | None = None
                        try:
                            qmem, _ = winreg.QueryValueEx(sub, "HardwareInformation.qwMemorySize")
                            if isinstance(qmem, int) and qmem > 0:
                                vram_bytes = int(qmem)
                            elif isinstance(qmem, bytes) and len(qmem) in (4, 8):
                                fmt = "<Q" if len(qmem) == 8 else "<I"
                                val = struct.unpack(fmt, qmem)[0]
                                if val > 0:
                                    vram_bytes = int(val)
                        except OSError:
                            pass
                        if vram_bytes is None:
                            try:
                                mem32, _ = winreg.QueryValueEx(sub, "HardwareInformation.MemorySize")
                                if isinstance(mem32, int) and mem32 > 0:
                                    vram_bytes = int(mem32)
                                elif isinstance(mem32, bytes) and len(mem32) == 4:
                                    val = struct.unpack("<I", mem32)[0]
                                    if val > 0:
                                        vram_bytes = int(val)
                            except OSError:
                                pass
                        vendor = _normalize_gpu_vendor(f"{provider} {name}")
                        # Registry MemorySize capped at 0xFFF00000 (~4 GiB) on some 32-bit entries -> unknown.
                        capped_32 = vram_bytes is not None and vram_bytes >= 0xFFF00000 and vram_bytes <= 0x100000000
                        adapters.append(
                            {
                                "vendor": vendor,
                                "name": name,
                                "totalVramBytes": None if capped_32 else vram_bytes,
                                "freeVramBytes": None,
                                "vramStatus": "unknown" if (capped_32 or vram_bytes is None) else "detected",
                                "vramSource": "windows-registry",
                                "driverVersion": driver_ver,
                                "computeCap": None,
                                "driverMaxCuda": None,
                            }
                        )
                except OSError:
                    continue
    except OSError:
        return []
    return adapters


def _probe_display_adapters_wmi() -> list[dict[str, Any]]:
    """Fallback Windows WMI probe for GPU names when registry enumeration is empty."""
    if sys.platform != "win32":
        return []
    code, out, _ = _run_probe(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM,DriverVersion | ConvertTo-Json -Compress",
        ],
        timeout=5.0,
    )
    if code != 0 or not out.strip():
        return []
    try:
        payload = json.loads(out)
    except json.JSONDecodeError:
        return []
    items = [payload] if isinstance(payload, dict) else (payload if isinstance(payload, list) else [])
    out_list: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("Name") or "").strip()
        if not name:
            continue
        ram = item.get("AdapterRAM")
        vram_bytes: int | None = None
        vram_status = "unknown"
        # WMI AdapterRAM is uint32 and caps at 4 GiB (0xFFF00000 / 0xFFFFFFFF).
        if isinstance(ram, (int, float)) and 0 < ram < 0xFFF00000:
            vram_bytes = int(ram)
            vram_status = "detected"
        out_list.append(
            {
                "vendor": _normalize_gpu_vendor(name),
                "name": name,
                "totalVramBytes": vram_bytes,
                "freeVramBytes": None,
                "vramStatus": vram_status,
                "vramSource": "windows-wmi",
                "driverVersion": str(item.get("DriverVersion") or "").strip() or None,
                "computeCap": None,
                "driverMaxCuda": None,
            }
        )
    return out_list


def detect_gpus() -> list[dict[str, Any]]:
    """Detect all display/compute GPUs without stopping at integrated graphics."""
    nv_gpus, _ = _probe_nvidia_smi()
    reg_gpus = _probe_display_adapters_registry()
    if not reg_gpus:
        reg_gpus = _probe_display_adapters_wmi()

    merged: list[dict[str, Any]] = list(nv_gpus)
    seen_names = {str(g["name"]).lower() for g in merged}
    for adapter in reg_gpus:
        aname = str(adapter["name"]).lower()
        if any(aname in s or s in aname for s in seen_names):
            continue
        if "microsoft basic display" in aname or "microsoft remote display" in aname:
            continue
        merged.append(adapter)
        seen_names.add(aname)
    return merged


def evaluate_nvidia_cuda_compatibility(
    gpu: dict[str, Any],
    binary_cuda: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate NVIDIA GPU architecture + driver + llama.cpp CUDA binary compatibility."""
    name = str(gpu.get("name") or "NVIDIA GPU")
    cc_str = str(gpu.get("computeCap") or "").strip()
    cc_tuple = _parse_version_tuple(cc_str)
    driver_cuda_str = str(gpu.get("driverMaxCuda") or "").strip()
    driver_cuda_tuple = _parse_version_tuple(driver_cuda_str)
    driver_ver = str(gpu.get("driverVersion") or "").strip()

    bin_major = binary_cuda.get("cudaMajor") if binary_cuda else None
    bin_minor = binary_cuda.get("cudaMinor") if binary_cuda else None

    if not cc_tuple:
        # Without compute capability we cannot promise which CUDA build matches.
        if bin_major and driver_cuda_tuple and driver_cuda_tuple[0] < int(bin_major):
            return {
                "status": "incompatible",
                "archFamily": "unknown",
                "recommendedBuild": "Windows x64 CUDA 12.x-compatible llama.cpp release (or update NVIDIA driver)",
                "reason": (
                    f"{name}: installed NVIDIA driver {driver_ver or '?'} supports up to CUDA {driver_cuda_str}, "
                    f"which is older than the detected CUDA {bin_major}.x llama.exe build."
                ),
            }
        return {
            "status": "unknown",
            "archFamily": "unknown",
            "recommendedBuild": "Verify GPU compute capability via nvidia-smi and match the official llama.cpp CUDA release",
            "reason": f"{name}: compute capability unavailable; cannot verify CUDA build compatibility automatically.",
        }

    cc_val = cc_tuple[0] + (cc_tuple[1] / 10.0 if len(cc_tuple) > 1 else 0.0)

    if cc_val < 5.0:
        return {
            "status": "incompatible",
            "archFamily": "Kepler",
            "recommendedBuild": "Windows x64 CPU llama.cpp release (CUDA builds dropped Kepler; Vulkan deferred)",
            "reason": f"{name} (compute capability {cc_str}, Kepler) is too old for current CUDA llama.cpp builds.",
        }
    if cc_val < 6.0:
        return {
            "status": "incompatible",
            "archFamily": "Maxwell",
            "recommendedBuild": "Windows x64 CPU llama.cpp release (modern CUDA 12.4+/13.x prebuilts generally target Pascal 6.1+)",
            "reason": f"{name} (compute capability {cc_str}, Maxwell) is generally unsupported by current prebuilt CUDA 12.4+/13.x llama.cpp releases.",
        }

    if cc_val < 7.0:
        arch_family = "Pascal"
        required_guidance = "Windows x64 CUDA 12.4-compatible llama.cpp release (CUDA 13.x dropped Pascal)"
        note = "Pascal lacks Tensor Cores (FP16 performance is limited, but Q4_K_M works)."
    elif cc_val < 8.0:
        arch_family = "Turing"
        required_guidance = "Windows x64 CUDA 12.4+ or CUDA 13.x llama.cpp release matching your NVIDIA driver"
        note = "GTX 16-series lacks Tensor Cores; RTX 20-series supports Tensor Cores." if "gtx" in name.lower() else ""
    elif cc_val < 10.0:
        arch_family = "Ampere/Ada"
        required_guidance = "Windows x64 CUDA 12.4+ or CUDA 13.x llama.cpp release matching your NVIDIA driver"
        note = ""
    else:
        arch_family = "Blackwell"
        required_guidance = "Windows x64 CUDA 12.8+ or CUDA 13.x llama.cpp release (driver >= 572.x)"
        note = ""

    # Validate binary against GPU architecture & driver when a CUDA binary is present.
    if binary_cuda and binary_cuda.get("cudaDeviceVerified"):
        reason = (
            f"{name} ({arch_family}, CC {cc_str}, driver CUDA {driver_cuda_str or 'unknown'}) "
            f"verified via CUDA device probe ({binary_cuda.get('version') or binary_cuda.get('path')})."
        )
        if note:
            reason = f"{reason} {note}"
        return {
            "status": "detected",
            "archFamily": arch_family,
            "recommendedBuild": required_guidance,
            "reason": reason,
        }

    if bin_major is not None:
        bin_ver = (int(bin_major), int(bin_minor or 0))
        if arch_family == "Pascal" and bin_ver[0] >= 13:
            return {
                "status": "incompatible",
                "archFamily": arch_family,
                "recommendedBuild": required_guidance,
                "reason": (
                    f"{name} (Pascal, CC {cc_str}) is incompatible with the detected CUDA {bin_major}.x "
                    "llama.exe build because CUDA 13 dropped Pascal support. Use a CUDA 12.4-compatible build."
                ),
            }
        if arch_family == "Blackwell" and bin_ver < (12, 8):
            return {
                "status": "incompatible",
                "archFamily": arch_family,
                "recommendedBuild": required_guidance,
                "reason": (
                    f"{name} (Blackwell, CC {cc_str}) requires a CUDA 12.8+ / 13.x llama.exe build; "
                    f"the detected CUDA {bin_major}.{bin_minor or 0} build is too old."
                ),
            }
        if driver_cuda_tuple and driver_cuda_tuple[0] < bin_ver[0]:
            return {
                "status": "incompatible",
                "archFamily": arch_family,
                "recommendedBuild": f"Update NVIDIA driver for CUDA {bin_major}.x or use a CUDA {driver_cuda_str}-compatible llama.cpp build",
                "reason": (
                    f"Installed NVIDIA driver {driver_ver or '?'} supports up to CUDA {driver_cuda_str}, "
                    f"which is older than the detected CUDA {bin_major}.x llama.exe build."
                ),
            }
        if not driver_cuda_tuple:
            return {
                "status": "unknown",
                "archFamily": arch_family,
                "recommendedBuild": required_guidance,
                "reason": f"{name} ({arch_family}, CC {cc_str}): driver max CUDA version could not be verified.",
            }

        reason = f"{name} ({arch_family}, CC {cc_str}, driver CUDA {driver_cuda_str}) is compatible with the detected CUDA {bin_major}.x build."
        if note:
            reason = f"{reason} {note}"
        return {
            "status": "detected",
            "archFamily": arch_family,
            "recommendedBuild": required_guidance,
            "reason": reason,
        }

    # No CUDA binary inspected yet — report hardware readiness & build guidance.
    if driver_cuda_tuple and driver_cuda_tuple < (12, 4):
        return {
            "status": "incompatible",
            "archFamily": arch_family,
            "recommendedBuild": required_guidance,
            "reason": (
                f"{name} ({arch_family}, CC {cc_str}) has driver {driver_ver or '?'} (max CUDA {driver_cuda_str}); "
                "update the NVIDIA driver (do not expect CUDA 12.4+ builds to run without driver update)."
            ),
        }
    return {
        "status": "detected",
        "archFamily": arch_family,
        "recommendedBuild": required_guidance,
        "reason": f"{name} ({arch_family}, CC {cc_str}, driver CUDA {driver_cuda_str or 'unknown'}) supports {required_guidance}."
        + (f" {note}" if note else ""),
    }


def _probe_pnp_qualcomm() -> bool:
    if sys.platform != "win32":
        return False
    code, out, _ = _run_probe(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_PnPEntity | Where-Object { $_.Name -match 'Qualcomm|Hexagon|Snapdragon|NPU' } | Select-Object -First 3 -ExpandProperty Name",
        ],
        timeout=5.0,
    )
    return code == 0 and bool(out.strip())


def _probe_http_models(base_url: str, timeout: float = 0.8) -> tuple[bool, list[str]]:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False, []
            payload = json.loads(resp.read().decode("utf-8"))
            models = [
                str(item["id"])
                for item in payload.get("data", [])
                if isinstance(item, dict) and item.get("id")
            ]
            return True, models
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return False, []


def detect_qualcomm_and_geniex(
    os_info: dict[str, Any],
    cpu_info: dict[str, Any],
    gpus: list[dict[str, Any]],
) -> dict[str, Any]:
    """Detect Qualcomm ARM64 hardware, Hexagon NPU signal, and GenieX CLI availability."""
    native_arch = str(os_info.get("nativeArch") or "unknown")
    has_qcom_gpu = any(g.get("vendor") == "qualcomm" for g in gpus)
    has_qcom_cpu = bool(cpu_info.get("isQualcomm"))
    npu_detected = False
    if native_arch == "arm64":
        npu_detected = has_qcom_cpu or has_qcom_gpu or _probe_pnp_qualcomm()

    hardware_detected = native_arch == "arm64" and (has_qcom_cpu or has_qcom_gpu or npu_detected)

    geniex_path = find_geniex_binary()
    geniex_arch = read_pe_machine(geniex_path) if geniex_path else None
    cli_version = get_cli_version(geniex_path) if geniex_path else None
    server_running, serving_models = _probe_http_models(GENIEX_BASE_URL)
    cache_dir = Path.home() / ".cache" / "geniex" / "models"
    cached_count = sum(1 for _ in cache_dir.iterdir()) if cache_dir.is_dir() else 0

    if not hardware_detected and native_arch != "arm64":
        status = "incompatible"
        reason = "GenieX requires Windows on Qualcomm Snapdragon ARM64 hardware."
    elif not geniex_path:
        status = "missing"
        reason = "geniex.exe not found on PATH or in %LOCALAPPDATA%\\GenieX CLI."
    elif geniex_arch and geniex_arch not in ("arm64", "unknown") and native_arch == "arm64":
        status = "incompatible"
        reason = f"Found geniex.exe ({geniex_arch}) which does not match native ARM64."
    else:
        status = "detected"
        reason = f"GenieX CLI {cli_version or 'ready'} detected on Qualcomm ARM64."

    return {
        "status": status,
        "reason": reason,
        "hardwareDetected": hardware_detected,
        "npuDetected": npu_detected,
        "geniexInstalled": geniex_path is not None,
        "geniexPath": geniex_path,
        "geniexArch": geniex_arch,
        "cliVersion": cli_version,
        "serverRunning": server_running,
        "servingModels": serving_models,
        "cacheDir": str(cache_dir),
        "cachedModelEntries": cached_count,
    }


def _read_dist_version(site_packages: Path, package_name: str) -> str | None:
    if not site_packages.is_dir():
        return None
    prefix = package_name.lower().replace("-", "_")
    for dist in site_packages.glob("*.dist-info"):
        if dist.name.lower().startswith(prefix + "-"):
            meta = dist / "METADATA"
            if meta.is_file():
                try:
                    for line in meta.read_text(encoding="utf-8", errors="replace").splitlines():
                        if line.lower().startswith("version:"):
                            return line.split(":", 1)[1].strip()
                except OSError:
                    return "installed"
            return "installed"
    return None


def _parse_pyvenv_cfg(cfg_path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not cfg_path.is_file():
        return out
    try:
        for line in cfg_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                out[k.strip().lower()] = v.strip()
    except OSError:
        pass
    return out


def _discover_python_interpreters() -> list[dict[str, Any]]:
    seen_paths: set[str] = set()
    results: list[dict[str, Any]] = []

    def _add(path_str: str, version_hint: str | None = None) -> None:
        p = Path(path_str.strip().strip('"'))
        if not p.is_file():
            return
        if ".venv" in {part.lower() for part in p.parts}:
            return
        # Skip Windows Store execution aliases (0-byte reparse points that fail when inaccessible).
        if "windowsapps" in str(p).lower():
            try:
                if p.stat().st_size == 0:
                    return
            except OSError:
                return
        key = str(p).lower()
        if key in seen_paths:
            return
        seen_paths.add(key)
        arch = read_pe_machine(p) or "unknown"
        ver = version_hint
        if not ver:
            m = re.search(r"Python(\d)(\d+)(?:-arm64)?", str(p), re.IGNORECASE)
            if m:
                ver = f"{m.group(1)}.{m.group(2)}"
            else:
                m_uv = re.search(r"cpython-(\d+\.\d+(?:\.\d+)?)", str(p), re.IGNORECASE)
                if m_uv:
                    ver = m_uv.group(1)
        results.append({"path": str(p), "version": ver or "unknown", "arch": arch})

    code, out, _ = _run_probe(["py", "-0p"], timeout=3.0)
    if code == 0 and out:
        for line in out.splitlines():
            m = re.match(r"^\s*-(?:V:)?(\S+)\s+(.+?\.exe)\s*$", line, re.IGNORECASE)
            if m:
                _add(m.group(2), m.group(1).lstrip("-"))

    local_prog = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "Programs" / "Python"
    for base_dir in (local_prog, Path(r"C:\Program Files"), Path("C:\\")):
        if base_dir.is_dir():
            for exe in base_dir.glob("Python*/python.exe"):
                _add(str(exe))

    which_py = shutil.which("python")
    if which_py:
        _add(which_py)
    _add(sys.executable, f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    return results


def select_recommended_python(
    interpreters: list[dict[str, Any]],
    native_arch: str,
) -> dict[str, Any] | None:
    """Choose the best native-architecture Python >= 3.10, preferring standard installs over tool caches."""
    minor_pref = {13: 0, 12: 1, 11: 2, 10: 3}
    candidates: list[tuple[tuple[int, int, int, int], dict[str, Any]]] = []

    for interp in interpreters:
        arch = str(interp.get("arch") or "unknown")
        if native_arch != "unknown":
            if arch != native_arch:
                continue
        elif arch not in {"x64", "arm64"}:
            continue

        ver_str = str(interp.get("version") or "unknown")
        ver_tuple = _parse_version_tuple(ver_str)
        if len(ver_tuple) >= 2:
            major, minor = ver_tuple[0], ver_tuple[1]
            if (major, minor) < (3, 10):
                continue
            ver_rank = minor_pref.get(minor, 4) if major == 3 else 5
            parsed_penalty = 0
        else:
            ver_rank = 6
            parsed_penalty = 1

        lower_path = str(interp.get("path") or "").lower().replace("/", "\\")
        if any(tok in lower_path for tok in ("\\uv\\python\\", "\\conda", "\\miniconda", "\\anaconda", "\\pyenv", "\\scoop\\")):
            source_rank = 2
        elif any(tok in lower_path for tok in ("\\programs\\python\\", "c:\\python", "\\program files\\python")):
            source_rank = 0
        else:
            source_rank = 1

        candidates.append(((source_rank, parsed_penalty, ver_rank, -len(ver_tuple)), interp))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def detect_python_and_venv(
    repo_root: Path,
    os_info: dict[str, Any],
    *,
    required_packages: tuple[str, ...] = ("pypdf", "ddgs"),
) -> dict[str, Any]:
    """Inspect current Python, installed interpreters, and backend/.venv compatibility."""
    native_arch = str(os_info.get("nativeArch") or "unknown")
    current_arch = str(os_info.get("processArch") or normalize_arch(platform.machine()))
    current_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    interpreters = _discover_python_interpreters()
    native_py = select_recommended_python(interpreters, native_arch)
    venv_dir = repo_root / "backend" / ".venv"
    venv_python = venv_dir / "Scripts" / "python.exe"
    cfg = _parse_pyvenv_cfg(venv_dir / "pyvenv.cfg")

    if not venv_dir.exists():
        if native_py:
            rec = (
                f"Create backend\\.venv using native {native_arch} Python ({native_py['path']}): "
                f'"{native_py["path"]}" -m venv .\\backend\\.venv && '
                ".\\backend\\.venv\\Scripts\\python.exe -m pip install -r .\\backend\\requirements.txt"
            )
        else:
            rec = (
                f"Install native Windows {native_arch} Python 3.12 or 3.13, then create backend\\.venv "
                "and install backend\\requirements.txt."
            )
        venv_info: dict[str, Any] = {
            "status": "missing",
            "exists": False,
            "path": str(venv_dir),
            "pythonPath": str(venv_python),
            "version": None,
            "arch": None,
            "packages": {},
            "missingPackages": list(required_packages),
            "recommendation": rec,
        }
    elif not venv_python.is_file():
        venv_info = {
            "status": "incompatible",
            "exists": True,
            "path": str(venv_dir),
            "pythonPath": str(venv_python),
            "version": cfg.get("version_info") or cfg.get("version") or None,
            "arch": None,
            "packages": {},
            "missingPackages": list(required_packages),
            "recommendation": (
                f"Existing backend\\.venv directory is incomplete (missing Scripts\\python.exe). "
                f"Remove backend\\.venv manually and recreate it with native {native_arch} Python."
            ),
        }
    else:
        venv_arch = read_pe_machine(venv_python) or "unknown"
        venv_ver = cfg.get("version_info") or cfg.get("version") or "unknown"
        site_pkgs = venv_dir / "Lib" / "site-packages"
        pkgs = {pkg: _read_dist_version(site_pkgs, pkg) for pkg in required_packages}
        missing_pkgs = [pkg for pkg, ver in pkgs.items() if not ver]

        if native_arch != "unknown" and venv_arch not in ("unknown", native_arch):
            status = "incompatible"
            rec = (
                f"Existing backend\\.venv uses {venv_arch} Python on a {native_arch} host. "
                f"Do not mix architectures; remove backend\\.venv manually and recreate it with native {native_arch} Python 3.12/3.13."
            )
        elif missing_pkgs:
            status = "incompatible"
            rec = (
                f"backend\\.venv is missing {', '.join(missing_pkgs)}. Run: "
                ".\\backend\\.venv\\Scripts\\python.exe -m pip install -r .\\backend\\requirements.txt"
            )
        else:
            status = "detected"
            rec = f"Compatible {venv_arch} backend\\.venv ({venv_ver}) with required packages."

        venv_info = {
            "status": status,
            "exists": True,
            "path": str(venv_dir),
            "pythonPath": str(venv_python),
            "version": venv_ver,
            "arch": venv_arch,
            "packages": pkgs,
            "missingPackages": missing_pkgs,
            "recommendation": rec,
        }

    return {
        "current": {
            "executable": sys.executable,
            "version": current_ver,
            "arch": current_arch,
            "compatibleWithHost": native_arch == "unknown" or current_arch == native_arch,
        },
        "venv": venv_info,
        "installedInterpreters": interpreters,
        "recommendedInterpreter": native_py,
    }


def _inspect_cuda_root(root: Path) -> dict[str, Any] | None:
    if not root.is_dir():
        return None
    bin_x64 = root / "bin" / "x64"
    bin_dir = root / "bin"
    dll_dirs: list[str] = []
    cudart_dll: str | None = None
    cuda_major: int | None = None
    cuda_minor: int | None = None

    for candidate_dir in (bin_x64, bin_dir):
        if not candidate_dir.is_dir():
            continue
        dlls = sorted(p.name for p in candidate_dir.glob("*.dll"))
        has_cuda_dll = any(
            _CUDART_DLL_RE.match(name) or _CUBLAS_DLL_RE.match(name)
            for name in dlls
        )
        if has_cuda_dll:
            dll_dirs.append(str(candidate_dir))
            if cudart_dll is None:
                for name in dlls:
                    m = _CUDART_DLL_RE.match(name)
                    if m:
                        cudart_dll = str(candidate_dir / name)
                        cuda_major = int(m.group(1))
                        cuda_minor = int(m.group(2)) if m.group(2) else 0
                        break
                if cudart_dll is None:
                    for name in dlls:
                        m = _CUBLAS_DLL_RE.match(name)
                        if m:
                            cuda_major = int(m.group(1))
                            cuda_minor = 0
                            break

    if not dll_dirs and bin_dir.is_dir():
        dll_dirs.append(str(bin_dir))

    nvcc = next((p for p in (bin_dir / "nvcc.exe", bin_x64 / "nvcc.exe") if p.is_file()), None)
    if not dll_dirs and nvcc is None:
        return None

    ver_str: str | None = None
    if nvcc is not None:
        code, out, err = _run_probe([str(nvcc), "--version"], timeout=4.0)
        if code == 0:
            m_nvcc = _NVCC_RELEASE_RE.search(out or err)
            if m_nvcc:
                ver_str = m_nvcc.group(1)

    if not ver_str:
        m_dir = re.search(r"v?(\d+\.\d+)", root.name, re.IGNORECASE)
        if m_dir:
            ver_str = m_dir.group(1)
        elif cuda_major is not None:
            ver_str = f"{cuda_major}.{cuda_minor or 0}"

    ver_tuple = _parse_version_tuple(ver_str)
    if cuda_major is None and ver_tuple:
        cuda_major = ver_tuple[0]
        cuda_minor = ver_tuple[1] if len(ver_tuple) > 1 else 0
    elif len(ver_tuple) >= 2 and cuda_major == ver_tuple[0]:
        cuda_minor = ver_tuple[1]

    path_entries = {p.strip().rstrip("\\/").lower() for p in os.environ.get("PATH", "").split(";") if p.strip()}
    on_path = any(d.rstrip("\\/").lower() in path_entries for d in dll_dirs)

    return {
        "version": ver_str or "unknown",
        "major": cuda_major,
        "minor": cuda_minor,
        "path": str(root),
        "nvccPath": str(nvcc) if nvcc else None,
        "dllDirs": dll_dirs,
        "cudartDll": cudart_dll,
        "onPath": on_path,
    }


def detect_cuda_toolkit() -> dict[str, Any]:
    """Detect installed NVIDIA CUDA Toolkit(s), including CUDA 13.x bin\\x64 DLL layouts."""
    candidates: list[Path] = []
    cuda_env = os.environ.get("CUDA_PATH", "").strip()
    if cuda_env:
        candidates.append(Path(cuda_env))

    versioned_env = [
        (k, v.strip())
        for k, v in os.environ.items()
        if k.upper().startswith("CUDA_PATH_V") and v.strip()
    ]
    versioned_env.sort(key=lambda item: _parse_version_tuple(item[0]), reverse=True)
    for _, val in versioned_env:
        candidates.append(Path(val))

    toolkit_root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA GPU Computing Toolkit" / "CUDA"
    if toolkit_root.is_dir():
        subdirs = sorted(
            (d for d in toolkit_root.iterdir() if d.is_dir()),
            key=lambda d: _parse_version_tuple(d.name),
            reverse=True,
        )
        candidates.extend(subdirs)

    which_nvcc = shutil.which("nvcc")
    if which_nvcc:
        nvcc_path = Path(which_nvcc).resolve()
        if nvcc_path.parent.name.lower() == "x64" and nvcc_path.parent.parent.name.lower() == "bin":
            candidates.append(nvcc_path.parent.parent.parent)
        elif nvcc_path.parent.name.lower() == "bin":
            candidates.append(nvcc_path.parent.parent)

    installations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand).rstrip("\\/").lower()
        if not key or key in seen:
            continue
        seen.add(key)
        info = _inspect_cuda_root(cand)
        if info:
            installations.append(info)

    active: dict[str, Any] | None = None
    if cuda_env:
        cuda_env_key = cuda_env.rstrip("\\/").lower()
        active = next((item for item in installations if item["path"].rstrip("\\/").lower() == cuda_env_key), None)
    if active is None and installations:
        active = max(installations, key=lambda item: _parse_version_tuple(item.get("version")))

    if active:
        dll_note = "on PATH" if active["onPath"] else f"DLL dir: {active['dllDirs'][0] if active['dllDirs'] else active['path']}"
        reason = f"CUDA Toolkit v{active['version']} detected at {active['path']} ({dll_note})."
        status = "detected"
    else:
        reason = "No local NVIDIA CUDA Toolkit installation detected."
        status = "missing"

    return {
        "status": status,
        "active": active,
        "installations": installations,
        "reason": reason,
    }


def build_cuda_subprocess_env(cuda_toolkit: dict[str, Any] | None) -> dict[str, str] | None:
    """Return a subprocess environment with active CUDA DLL dirs (incl. bin\\x64) prepended to PATH."""
    active = (cuda_toolkit or {}).get("active") if isinstance(cuda_toolkit, dict) else None
    if not isinstance(active, dict):
        return None
    dll_dirs = [str(d) for d in (active.get("dllDirs") or []) if d]
    cuda_root = str(active.get("path") or "").strip()
    if not dll_dirs and not cuda_root:
        return None

    env = os.environ.copy()
    existing_parts = [p for p in env.get("PATH", "").split(";") if p.strip()]
    existing_lower = {p.rstrip("\\/").lower() for p in existing_parts}
    prepend = [d for d in dll_dirs if d.rstrip("\\/").lower() not in existing_lower]
    if prepend:
        env["PATH"] = ";".join([*prepend, *existing_parts])
    if cuda_root:
        env["CUDA_PATH"] = cuda_root
    return env


def llama_server_command_prefix(path: str | Path) -> list[str]:
    """Return command prefix to run server mode (`llama.exe serve`)."""
    return [str(Path(path)), "serve"]


def llama_download_command_prefix(path: str | Path) -> list[str]:
    """Return command prefix to run Hugging Face model downloads (`llama.exe download`)."""
    return [str(Path(path)), "download"]


def find_llama_binary(custom_path: str | None = None, repo_root: Path | None = None) -> str | None:
    """Locate llama.exe using explicit config, PATH, WindowsApps, or runtime folders."""
    root = repo_root or Path(__file__).resolve().parents[2]
    for cand in _candidate_llama_paths(root, custom_path=custom_path):
        if cand.is_file():
            return str(cand)
    return None


def inspect_llama_binary(
    path: str | Path,
    *,
    cuda_toolkit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Inspect a llama.exe binary's architecture, backend, and devices."""
    exe = Path(path)
    arch = read_pe_machine(exe) or "unknown"
    parent = exe.parent
    dll_names = {p.name.lower() for p in parent.glob("*.dll")} if parent.is_dir() else set()

    cuda_major: int | None = None
    cuda_minor: int | None = None
    for dll in sorted(dll_names):
        m = _CUDART_DLL_RE.match(dll)
        if m:
            cuda_major = int(m.group(1))
            cuda_minor = int(m.group(2)) if m.group(2) else 0
            break
    if cuda_major is None:
        for dll in sorted(dll_names):
            m = _CUBLAS_DLL_RE.match(dll)
            if m:
                cuda_major = int(m.group(1))
                cuda_minor = 0
                break

    has_cuda_dll = ("ggml-cuda.dll" in dll_names) or (cuda_major is not None)
    has_vulkan_dll = "ggml-vulkan.dll" in dll_names

    if has_cuda_dll:
        kind = "cuda"
    elif has_vulkan_dll:
        kind = "vulkan"
    else:
        kind = "cpu"

    prefix = llama_server_command_prefix(exe)
    sub_env = build_cuda_subprocess_env(cuda_toolkit)
    version = None
    devices_text = ""
    if arch == "x64":
        code_v, out_v, err_v = _run_probe([*prefix, "--version"], timeout=4.0, env=sub_env)
        if code_v == 0:
            lines = [ln.strip() for ln in (out_v or err_v).splitlines() if ln.strip()]
            version = lines[0] if lines else None
        code_d, out_d, _ = _run_probe([*prefix, "--list-devices"], timeout=5.0, env=sub_env)
        if code_d == 0:
            devices_text = out_d.strip()

    cuda_device_verified = bool(_CUDA_DEVICE_RE.search(devices_text or ""))
    if cuda_device_verified:
        kind = "cuda"
    elif kind == "cpu" and "vulkan" in (devices_text or "").lower():
        kind = "vulkan"

    if kind == "cuda" and cuda_major is None and isinstance(cuda_toolkit, dict):
        active_tk = cuda_toolkit.get("active")
        if isinstance(active_tk, dict) and active_tk.get("major"):
            cuda_major = int(active_tk["major"])
            cuda_minor = int(active_tk.get("minor") or 0)

    return {
        "path": str(exe),
        "arch": arch,
        "kind": kind,
        "serverArgs": prefix[1:],
        "cudaDeviceVerified": cuda_device_verified,
        "cudaMajor": cuda_major,
        "cudaMinor": cuda_minor,
        "version": version,
        "devicesOutput": devices_text,
    }


def _candidate_llama_paths(repo_root: Path, custom_path: str | None = None) -> list[Path]:
    local_app = app_data_dir()
    base_local = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    candidates: list[Path] = []

    for raw in (custom_path, os.environ.get("LLAMA_PATH"), os.environ.get("LLAMA_SERVER_PATH")):
        if raw and str(raw).strip():
            candidates.append(Path(str(raw).strip()))

    for name in ("llama", "llama.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))

    candidates.append(base_local / "Microsoft" / "WindowsApps" / "llama.exe")

    for sub in ("llama-cuda", "llama-cpu", ""):
        p_local = local_app / "runtimes" / sub / "llama.exe" if sub else local_app / "runtimes" / "llama.exe"
        p_repo = repo_root / "runtimes" / sub / "llama.exe" if sub else repo_root / "runtimes" / "llama.exe"
        candidates.extend([p_local, p_repo])

    unique: list[Path] = []
    seen: set[str] = set()
    for cand in candidates:
        key = str(cand).lower()
        if key not in seen:
            seen.add(key)
            unique.append(cand)
    return unique


def detect_llama_runtimes(
    repo_root: Path,
    os_info: dict[str, Any],
    gpus: list[dict[str, Any]],
    *,
    custom_path: str | None = None,
    llama_base_url: str | None = None,
    cuda_toolkit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Discover llama.exe builds and classify llama-cuda / llama-cpu / deferred-vulkan status."""
    native_arch = str(os_info.get("nativeArch") or "unknown")
    host = os.environ.get("LLAMA_SERVER_HOST", "127.0.0.1:18182")
    base_url = (llama_base_url or f"http://{host}").rstrip("/")
    server_running, external_models = _probe_http_models(base_url)

    inspected: list[dict[str, Any]] = []
    for cand in _candidate_llama_paths(repo_root, custom_path=custom_path):
        if cand.is_file():
            inspected.append(inspect_llama_binary(cand, cuda_toolkit=cuda_toolkit))

    nvidia_gpu = next((g for g in gpus if g.get("vendor") == "nvidia"), None)
    other_gpu = next((g for g in gpus if g.get("vendor") in ("amd", "intel")), None)

    cuda_bins = [b for b in inspected if b["kind"] == "cuda"]
    cpu_bins = [b for b in inspected if b["kind"] == "cpu"]
    vulkan_bins = [b for b in inspected if b["kind"] == "vulkan"]

    # Evaluate llama-cuda
    if native_arch != "x64":
        cuda_status = "incompatible"
        cuda_reason = "Windows x64 NVIDIA CUDA runtime is only applicable on x64 hosts."
        cuda_bin = None
        cuda_compat = None
    elif not nvidia_gpu:
        cuda_status = "missing"
        cuda_reason = "No NVIDIA GPU detected."
        cuda_bin = None
        cuda_compat = None
    elif not cuda_bins:
        cuda_compat = evaluate_nvidia_cuda_compatibility(nvidia_gpu, None)
        cuda_status = "missing" if cuda_compat["status"] != "incompatible" else "incompatible"
        cuda_bin = None
        active_tk = (cuda_toolkit or {}).get("active") if isinstance(cuda_toolkit, dict) else None
        tk_prefix = (
            f"CUDA Toolkit v{active_tk['version']} detected ({active_tk['path']}), but no CUDA llama.exe was found. "
            if isinstance(active_tk, dict)
            else ""
        )
        cuda_reason = (
            f"{tk_prefix}{cuda_compat['reason']} Install llama.exe via `irm https://llama.app/install.ps1 | iex` "
            "(or set Custom llama.exe Path in Models)."
        )
    else:
        # Prefer first x64 CUDA binary that matches GPU+driver; otherwise surface mismatch clearly.
        best_bin = None
        best_compat = None
        for b in cuda_bins:
            if b["arch"] != "x64":
                best_bin = b
                best_compat = {
                    "status": "incompatible",
                    "recommendedBuild": "Windows x64 CUDA llama.exe build",
                    "reason": f"Found {b['path']} ({b['arch']}), which does not match x64 Windows.",
                }
                continue
            comp = evaluate_nvidia_cuda_compatibility(nvidia_gpu, b)
            best_bin = b
            best_compat = comp
            if comp["status"] == "detected":
                break
        cuda_bin = best_bin
        cuda_compat = best_compat
        cuda_status = str(best_compat["status"])
        cuda_reason = str(best_compat["reason"])

    # Evaluate llama-cpu
    if native_arch == "arm64":
        cpu_status = "incompatible"
        cpu_reason = "On Qualcomm ARM64 Windows, use GenieX instead of the x64 CPU llama.cpp runtime."
        cpu_bin = None
    else:
        chosen_cpu = next((b for b in cpu_bins if b["arch"] == "x64"), None)
        # Note: a compatible CUDA llama.exe can also run in CPU-only mode (-ngl 0) if no separate CPU binary exists.
        if chosen_cpu:
            cpu_bin = chosen_cpu
            cpu_status = "detected"
            cpu_reason = f"CPU llama.exe detected ({chosen_cpu['version'] or chosen_cpu['path']})."
        elif cuda_status == "detected" and cuda_bin is not None:
            cpu_bin = cuda_bin
            cpu_status = "detected"
            cpu_reason = f"CPU mode (-ngl 0) available via {cuda_bin['path']}."
        elif cpu_bins:
            cpu_bin = cpu_bins[0]
            cpu_status = "incompatible"
            cpu_reason = f"Found {cpu_bin['path']} ({cpu_bin['arch']}), expected x64."
        else:
            cpu_bin = None
            cpu_status = "missing"
            cpu_reason = (
                "No Windows x64 llama.exe found. Install llama.exe via `irm https://llama.app/install.ps1 | iex` "
                "or set Custom llama.exe Path in Models."
            )

    # Report Vulkan / non-NVIDIA GPU status explicitly as deferred (leaving room for future update)
    vulkan_note = ""
    if other_gpu and not nvidia_gpu and native_arch == "x64":
        vulkan_note = (
            f"Detected {other_gpu['name']} ({other_gpu['vendor'].upper()}); "
            "Vulkan GPU acceleration is deferred to a future update — using Windows x64 CPU (llama-cpu) for now."
        )
    elif vulkan_bins:
        vulkan_note = (
            f"Found Vulkan llama.exe at {vulkan_bins[0]['path']}, but Vulkan runtime execution is deferred "
            "in this update (CUDA and CPU runtimes are active)."
        )

    return {
        "baseUrl": base_url,
        "serverRunning": server_running,
        "externalModels": external_models,
        "inspectedBinaries": inspected,
        "llama-cuda": {
            "status": cuda_status,
            "reason": cuda_reason,
            "binary": cuda_bin,
            "gpuCompatibility": cuda_compat,
            "recommendedFolder": str(app_data_dir() / "runtimes" / "llama-cuda"),
        },
        "llama-cpu": {
            "status": cpu_status,
            "reason": cpu_reason,
            "binary": cpu_bin,
            "recommendedFolder": str(app_data_dir() / "runtimes" / "llama-cpu"),
        },
        "llama-vulkan": {
            "status": "deferred",
            "supportedInThisRelease": False,
            "detectedBinary": vulkan_bins[0] if vulkan_bins else None,
            "reason": vulkan_note or "Vulkan GPU acceleration for AMD/Intel GPUs is deferred to a future update.",
        },
    }


def _build_recommendations(
    *,
    os_info: dict[str, Any],
    memory: dict[str, int],
    gpus: list[dict[str, Any]],
    qualcomm: dict[str, Any],
    python_info: dict[str, Any],
    llama_info: dict[str, Any],
) -> dict[str, Any]:
    warnings: list[str] = []
    setup_steps: list[str] = []

    if os_info.get("emulated"):
        warnings.append(str(os_info["emulationDetail"]))

    venv = python_info.get("venv") or {}
    if venv.get("status") != "detected" and venv.get("recommendation"):
        warnings.append(f"Python environment ({venv.get('status')}): {venv['recommendation']}")
        setup_steps.append(str(venv["recommendation"]))

    native_arch = str(os_info.get("nativeArch") or "unknown")
    nvidia_gpu = next((g for g in gpus if g.get("vendor") == "nvidia"), None)
    other_gpu = next((g for g in gpus if g.get("vendor") in ("amd", "intel")), None)

    cuda_rt = llama_info["llama-cuda"]
    cpu_rt = llama_info["llama-cpu"]
    vulkan_rt = llama_info["llama-vulkan"]

    default_runtime: str | None = None
    recommended_quant = "Q4_K_M"
    recommended_context = 4096
    summary = ""

    if native_arch == "arm64":
        if qualcomm.get("status") == "detected":
            default_runtime = "geniex"
            recommended_quant = "Q4_0"
            recommended_context = 4096
            summary = "Qualcomm Snapdragon ARM64 detected with GenieX ready."
        else:
            default_runtime = "geniex" if qualcomm.get("hardwareDetected") else None
            recommended_quant = "Q4_0"
            summary = str(qualcomm.get("reason") or "Qualcomm GenieX is not ready.")
            setup_steps.append(
                "Install Qualcomm GenieX CLI so geniex.exe is on PATH or in %LOCALAPPDATA%\\GenieX CLI\\geniex.exe."
            )
    else:
        # Windows x64 host
        if nvidia_gpu:
            vram_bytes = nvidia_gpu.get("totalVramBytes") or 0
            vram_gb = vram_bytes / (1024**3) if vram_bytes else 0.0
            recommended_context = 16384 if vram_gb >= 15.5 else (8192 if vram_gb >= 7.5 else 4096)
            recommended_quant = "Q5_K_M" if vram_gb >= 15.5 else ("Q4_K_M" if vram_gb >= 5.5 else "Q4_K_S")

        if cuda_rt["status"] == "detected":
            default_runtime = "llama-cuda"
            summary = f"Windows x64 with NVIDIA CUDA ready ({nvidia_gpu['name']})."
        elif nvidia_gpu and cuda_rt["status"] in ("missing", "incompatible"):
            warnings.append(str(cuda_rt["reason"]))
            setup_steps.append(str(cuda_rt["reason"]))
            if cpu_rt["status"] == "detected":
                default_runtime = "llama-cpu"
                summary = f"NVIDIA GPU detected ({nvidia_gpu['name']}), but CUDA runtime is {cuda_rt['status']}; defaulting to llama-cpu."
            else:
                default_runtime = "llama-cuda" if cuda_rt["status"] == "missing" else "llama-cpu"
                summary = f"NVIDIA GPU detected ({nvidia_gpu['name']}); CUDA llama.exe is {cuda_rt['status']}."
                setup_steps.append(str(cpu_rt["reason"]))
        elif cpu_rt["status"] == "detected":
            default_runtime = "llama-cpu"
            total_ram_gb = (memory.get("totalBytes") or 0) / (1024**3)
            recommended_context = 4096
            recommended_quant = "Q4_K_M" if total_ram_gb >= 12 else "Q4_0"
            summary = "Windows x64 CPU runtime (llama-cpu) ready."
            if other_gpu:
                warnings.append(str(vulkan_rt["reason"]))
        else:
            default_runtime = None
            summary = str(cpu_rt["reason"])
            setup_steps.append(str(cpu_rt["reason"]))
            if other_gpu:
                warnings.append(str(vulkan_rt["reason"]))

    return {
        "defaultRuntime": default_runtime,
        "recommendedQuant": recommended_quant,
        "recommendedContext": recommended_context,
        "summary": summary,
        "warnings": warnings,
        "setupSteps": setup_steps,
        "deferredCapabilities": {
            "vulkan": vulkan_rt["reason"],
        },
    }


def detect_environment(
    *,
    repo_root: Path | None = None,
    custom_llama_path: str | None = None,
    llama_base_url: str | None = None,
) -> dict[str, Any]:
    """Run full non-destructive host environment detection and return structured diagnostics."""
    root = repo_root or Path(__file__).resolve().parents[2]
    os_info = detect_os_and_arch()
    cpu_info = detect_cpu_info(os_info)
    memory = get_memory_info()
    disk = {
        "geniexCache": get_disk_info(Path.home() / ".cache"),
        "ggufCache": get_disk_info(llama_hf_cache_dir()),
    }
    gpus = detect_gpus()
    cuda_toolkit = detect_cuda_toolkit() if os_info.get("nativeArch") == "x64" else {
        "status": "incompatible",
        "active": None,
        "installations": [],
        "reason": "CUDA Toolkit detection applies to x64 Windows hosts.",
    }
    qualcomm = detect_qualcomm_and_geniex(os_info, cpu_info, gpus)
    python_info = detect_python_and_venv(root, os_info)
    llama_info = detect_llama_runtimes(
        root,
        os_info,
        gpus,
        custom_path=custom_llama_path,
        llama_base_url=llama_base_url,
        cuda_toolkit=cuda_toolkit,
    )

    runtimes = {
        "geniex": {
            "id": "geniex",
            "label": "Qualcomm GenieX (NPU / Adreno)",
            "status": qualcomm["status"],
            "reason": qualcomm["reason"],
            "serverRunning": qualcomm["serverRunning"],
        },
        "llama-cuda": {
            "id": "llama-cuda",
            "label": "llama.cpp (NVIDIA CUDA)",
            "status": llama_info["llama-cuda"]["status"],
            "reason": llama_info["llama-cuda"]["reason"],
            "binary": llama_info["llama-cuda"]["binary"],
            "serverRunning": llama_info["serverRunning"],
        },
        "llama-cpu": {
            "id": "llama-cpu",
            "label": "llama.cpp (x64 CPU)",
            "status": llama_info["llama-cpu"]["status"],
            "reason": llama_info["llama-cpu"]["reason"],
            "binary": llama_info["llama-cpu"]["binary"],
            "serverRunning": llama_info["serverRunning"],
        },
        "llama-vulkan": llama_info["llama-vulkan"],
    }

    recommendation = _build_recommendations(
        os_info=os_info,
        memory=memory,
        gpus=gpus,
        qualcomm=qualcomm,
        python_info=python_info,
        llama_info=llama_info,
    )

    return {
        "os": os_info,
        "cpu": cpu_info,
        "memory": memory,
        "disk": disk,
        "gpus": gpus,
        "cudaToolkit": cuda_toolkit,
        "qualcomm": qualcomm,
        "python": python_info,
        "llama": llama_info,
        "runtimes": runtimes,
        "recommendation": recommendation,
    }


def format_environment_report(report: dict[str, Any]) -> str:
    """Format an environment report cleanly for console preflight output (--check)."""
    os_info = report["os"]
    cpu = report["cpu"]
    mem = report["memory"]
    gpus = report["gpus"]
    venv = report["python"]["venv"]
    rec = report["recommendation"]
    runtimes = report["runtimes"]

    lines = [
        "=== genie_chat_x Environment Check ===",
        f"OS:           {os_info['osLabel']} ({os_info['osVersion']})",
        f"Architecture: native={os_info['nativeArch']} | process={os_info['processArch']}"
        + (" [EMULATED]" if os_info["emulated"] else ""),
        f"CPU:          {cpu['name']} ({cpu['logicalCores']} logical cores"
        + (f", {cpu['physicalCores']} physical" if cpu.get("physicalCores") else "")
        + (f", AVX2={'yes' if cpu['avx2'] else 'no'}" if cpu.get("avx2") is not None else "")
        + ")",
        f"RAM:          {mem['availBytes'] / (1024**3):.1f} GiB available / {mem['totalBytes'] / (1024**3):.1f} GiB total",
        f"Python .venv: [{venv['status']}] {venv['pythonPath']}"
        + (f" (arch={venv['arch']}, ver={venv['version']})" if venv.get("exists") else ""),
    ]

    if gpus:
        for idx, g in enumerate(gpus):
            vram = (
                f"{g['totalVramBytes'] / (1024**3):.1f} GiB"
                if g.get("totalVramBytes")
                else f"unknown ({g.get('vramStatus', 'unknown')})"
            )
            extra = []
            if g.get("freeVramBytes") is not None:
                extra.append(f"free {g['freeVramBytes'] / (1024**3):.1f} GiB")
            if g.get("driverVersion"):
                extra.append(f"driver {g['driverVersion']}")
            if g.get("computeCap"):
                extra.append(f"CC {g['computeCap']}")
            if g.get("driverMaxCuda"):
                extra.append(f"max CUDA {g['driverMaxCuda']}")
            lines.append(
                f"GPU[{idx}]:       {g['name']} [{g['vendor']}] — VRAM {vram}"
                + (f" ({', '.join(extra)})" if extra else "")
            )
    else:
        lines.append("GPUs:         none detected")

    cuda_tk = report.get("cudaToolkit") or {}
    if os_info.get("nativeArch") == "x64":
        lines.append(f"CUDA Toolkit: [{cuda_tk.get('status', 'unknown')}] {cuda_tk.get('reason', '')}")

    lines.append("Runtimes:")
    for key in ("geniex", "llama-cuda", "llama-cpu", "llama-vulkan"):
        rt = runtimes[key]
        lines.append(f"  - {key:12s} [{rt['status']}] {rt['reason']}")

    lines.append(f"Recommended:  runtime={rec['defaultRuntime'] or 'none'}, quant={rec['recommendedQuant']}, ctx={rec['recommendedContext']}")
    lines.append(f"Summary:      {rec['summary']}")

    if rec["warnings"]:
        lines.append("Warnings:")
        for w in rec["warnings"]:
            lines.append(f"  * {w}")
    if rec["setupSteps"]:
        lines.append("Recommended Setup Steps:")
        for step in rec["setupSteps"]:
            lines.append(f"  -> {step}")
    return "\n".join(lines)
