"""Windows hardware and local runtime-presence probes."""

from __future__ import annotations

import json
import re
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from typing import Any

_DISPLAY_CLASS_GUID = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"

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

def probe_nvidia_free_vram() -> int | None:
    """Return current free VRAM in bytes for GPU[0] via nvidia-smi, or None if unavailable."""
    from app import environment

    code, out, _ = environment._run_probe(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        timeout=1.5,
    )
    if code != 0 or not out:
        return None
    first = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
    try:
        mib = int(float(first))
    except ValueError:
        return None
    return mib * 1024 * 1024 if mib > 0 else None


def _probe_nvidia_smi() -> tuple[list[dict[str, Any]], str | None]:
    """Query NVIDIA GPUs via nvidia-smi; returns (gpus, driver_max_cuda)."""
    from app import environment

    _run_probe = environment._run_probe
    _CUDA_VERSION_RE = environment._CUDA_VERSION_RE
    driver_max_cuda: str | None = None
    query_fields = "index,name,memory.total,memory.free,driver_version,compute_cap"
    with ThreadPoolExecutor(max_workers=2) as pool:
        hdr_fut = pool.submit(_run_probe, ["nvidia-smi"], timeout=5.0)
        gpu_fut = pool.submit(
            _run_probe,
            ["nvidia-smi", f"--query-gpu={query_fields}", "--format=csv,noheader,nounits"],
            timeout=5.0,
        )
        code_hdr, out_hdr, _ = hdr_fut.result()
        code, out, _ = gpu_fut.result()
    if code_hdr == 0 and out_hdr:
        match = _CUDA_VERSION_RE.search(out_hdr)
        if match:
            driver_max_cuda = match.group(1)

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
    from app import environment

    winreg = environment.winreg
    display_class_guid = _DISPLAY_CLASS_GUID
    if winreg is None:
        return []
    adapters: list[dict[str, Any]] = []
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, display_class_guid) as root:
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
                        except OSError as exc:
                            _LOGGER.debug("Could not read virtual environment configuration %s: %s", cfg_path, exc)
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
    from app import environment

    _run_probe = environment._run_probe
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
    with ThreadPoolExecutor(max_workers=2) as pool:
        nv_fut = pool.submit(_probe_nvidia_smi)
        reg_fut = pool.submit(_probe_display_adapters_registry)
        nv_gpus, _ = nv_fut.result()
        reg_gpus = reg_fut.result()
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
    from app import environment

    _parse_version_tuple = environment._parse_version_tuple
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
    from app import environment

    _run_probe = environment._run_probe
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
    from app import environment

    find_geniex_binary = environment.find_geniex_binary
    get_cli_version = environment.get_cli_version
    read_pe_machine = environment.read_pe_machine
    geniex_base_url = environment.GENIEX_BASE_URL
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
    server_running, serving_models = _probe_http_models(geniex_base_url)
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
