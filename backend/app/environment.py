"""Non-destructive host hardware, OS/arch/emulation, Python/.venv, and runtime detection."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import platform
import re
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
_PF_AVX2_INSTRUCTIONS_AVAILABLE = 40
_CUDA_VERSION_RE = re.compile(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_LOGGER = logging.getLogger(__name__)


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
    except (OSError, subprocess.SubprocessError) as exc:
        _LOGGER.debug("Optional environment probe %s is unavailable: %s", cmd[0], exc)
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
    except (AttributeError, OSError, ctypes.ArgumentError):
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
        except (AttributeError, OSError):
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
    except (AttributeError, OSError, ctypes.ArgumentError):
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
    from app.environment_hardware import _normalize_gpu_vendor as normalize

    return normalize(text)


def _infer_compute_cap_from_name(name: str) -> str | None:
    from app.environment_hardware import _infer_compute_cap_from_name as infer

    return infer(name)


def _probe_nvidia_smi() -> tuple[list[dict[str, Any]], str | None]:
    from app.environment_hardware import _probe_nvidia_smi as probe

    return probe()


def _probe_display_adapters_registry() -> list[dict[str, Any]]:
    from app.environment_hardware import _probe_display_adapters_registry as probe

    return probe()


def _probe_display_adapters_wmi() -> list[dict[str, Any]]:
    from app.environment_hardware import _probe_display_adapters_wmi as probe

    return probe()


def detect_gpus() -> list[dict[str, Any]]:
    from app.environment_hardware import detect_gpus as detect

    return detect()


def evaluate_nvidia_cuda_compatibility(
    gpu: dict[str, Any],
    binary_cuda: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from app.environment_hardware import evaluate_nvidia_cuda_compatibility as evaluate

    return evaluate(gpu, binary_cuda)


def _probe_pnp_qualcomm() -> bool:
    from app.environment_hardware import _probe_pnp_qualcomm as probe

    return probe()


def _probe_http_models(base_url: str, timeout: float = 0.8) -> tuple[bool, list[str]]:
    from app.environment_hardware import _probe_http_models as probe

    return probe(base_url, timeout)


def detect_qualcomm_and_geniex(
    os_info: dict[str, Any],
    cpu_info: dict[str, Any],
    gpus: list[dict[str, Any]],
) -> dict[str, Any]:
    from app.environment_hardware import detect_qualcomm_and_geniex as detect

    return detect(os_info, cpu_info, gpus)


def llama_server_command_prefix(path: str | Path) -> list[str]:
    """Return command prefix to run server mode (`llama.exe serve`)."""
    return [str(Path(path)), "serve"]


def llama_download_command_prefix(path: str | Path) -> list[str]:
    """Return command prefix to run Hugging Face model downloads (`llama.exe download`)."""
    return [str(Path(path)), "download"]


def detect_cuda_toolkit() -> dict[str, Any]:
    from app.environment_runtime import detect_cuda_toolkit as detect

    return detect()


def build_cuda_subprocess_env(cuda_toolkit: dict[str, Any] | None) -> dict[str, str] | None:
    from app.environment_runtime import build_cuda_subprocess_env as build

    return build(cuda_toolkit)


def find_llama_binary(custom_path: str | None = None, repo_root: Path | None = None) -> str | None:
    from app.environment_runtime import find_llama_binary as find

    return find(custom_path, repo_root)


def inspect_llama_binary(
    path: str | Path,
    *,
    cuda_toolkit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from app.environment_runtime import inspect_llama_binary as inspect

    return inspect(path, cuda_toolkit=cuda_toolkit)


def detect_llama_runtimes(
    repo_root: Path,
    os_info: dict[str, Any],
    gpus: list[dict[str, Any]],
    *,
    custom_path: str | None = None,
    llama_base_url: str | None = None,
    cuda_toolkit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from app.environment_runtime import detect_llama_runtimes as detect

    return detect(
        repo_root,
        os_info,
        gpus,
        custom_path=custom_path,
        llama_base_url=llama_base_url,
        cuda_toolkit=cuda_toolkit,
    )


def _read_dist_version(site_packages: Path, package_name: str) -> str | None:
    from app.environment_python import _read_dist_version as read

    return read(site_packages, package_name)


def _parse_pyvenv_cfg(cfg_path: Path) -> dict[str, str]:
    from app.environment_python import _parse_pyvenv_cfg as parse

    return parse(cfg_path)


def _discover_python_interpreters() -> list[dict[str, Any]]:
    from app.environment_python import _discover_python_interpreters as discover

    return discover()


def select_recommended_python(
    interpreters: list[dict[str, Any]],
    native_arch: str,
) -> dict[str, Any] | None:
    from app.environment_python import select_recommended_python as select

    return select(interpreters, native_arch)


def detect_python_and_venv(
    repo_root: Path,
    os_info: dict[str, Any],
    *,
    required_packages: tuple[str, ...] = ("pypdf", "ddgs"),
) -> dict[str, Any]:
    from app.environment_python import detect_python_and_venv as detect

    return detect(repo_root, os_info, required_packages=required_packages)


_NVIDIA_FIT_HINTS = (  # by total GPU memory; each bound sits half a GiB above a real card size
    (5.5, "1-4B models at Q4_K_M"),
    (11.5, "4B models at Q8_0, or 7-9B at Q4_K_M"),
    (15.5, "8B models at Q6_K/Q8_0, or 12-14B at Q4_K_M"),
    (23.5, "14B models at Q6_K, or 20-24B at Q4_K_M"),
    (31.5, "27-32B models at Q4_K_M/Q5_K_M"),
    (47.5, "32B models at Q6_K/Q8_0"),
)


def _nvidia_fit_hint(total_vram_bytes: int | None) -> str:
    gib = (total_vram_bytes or 0) / (1024**3)
    return next((hint for below, hint in _NVIDIA_FIT_HINTS if gib < below), "70B models at Q4_K_M and up")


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
    notes: list[str] = []

    if native_arch == "arm64":
        # Q4_0 is the Hexagon NPU starting point; GenieX GGUF chats default to 8192 (AI Hub models are fixed at 4096).
        recommended_quant = "Q4_0"
        recommended_context = 8192
        if qualcomm.get("status") == "detected" or qualcomm.get("hardwareDetected"):
            notes.append(
                "GGUF models start chats at 8,192 tokens of context (change it per model under Models > Profile). "
                "Qualcomm AI Hub models are fixed at 4,096."
            )
        if qualcomm.get("status") == "detected":
            default_runtime = "geniex"
            summary = "Qualcomm Snapdragon ARM64 detected with GenieX ready."
        else:
            default_runtime = "geniex" if qualcomm.get("hardwareDetected") else None
            summary = str(qualcomm.get("reason") or "Qualcomm GenieX is not ready.")
            setup_steps.append(
                "Install Qualcomm GenieX CLI so geniex.exe is on PATH or in %LOCALAPPDATA%\\GenieX CLI\\geniex.exe."
            )
    else:
        # Windows x64 host
        chat_note = (
            f"Chats start at {recommended_context:,} tokens of context and use less if the model would not fit "
            "(change it per model under Models > Profile)."
        )
        if cuda_rt["status"] == "detected":
            default_runtime = "llama-cuda"
            summary = f"Windows x64 with NVIDIA CUDA ready ({nvidia_gpu['name']})."
            # 0: the model's own context, fitted to free GPU memory by llama serve.
            recommended_context = 0
            recommended_quant = "Q4_K_M or larger"
            chat_note = (
                "Chats use the model's own context, fitted to free GPU memory by llama serve, which also places "
                "the GPU layers (set either per model under Models > Profile)."
            )
            notes.append(f"Fits this GPU well: {_nvidia_fit_hint(nvidia_gpu.get('totalVramBytes'))}.")
            notes.append(
                "Pick the largest quant the Models tab shows as a GPU fit; Q4_K_M is the smallest worth using."
            )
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
        if default_runtime:
            notes.append(chat_note)

    if default_runtime == "geniex":
        notes.append(
            "Coding agents started with genie pick their own context from the model and free memory (16,384 tokens or more)."
        )
    elif default_runtime:
        notes.append("Coding agents started with genie use the model's own context, fitted to free memory by llama serve.")

    return {
        "defaultRuntime": default_runtime,
        "recommendedQuant": recommended_quant,
        "recommendedContext": recommended_context,
        "summary": summary,
        "notes": notes,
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

    ctx_text = rec["recommendedContext"] or "model's own (fitted by llama serve)"
    lines.append(f"Recommended:  runtime={rec['defaultRuntime'] or 'none'}, quant={rec['recommendedQuant']}, ctx={ctx_text}")
    lines.append(f"Summary:      {rec['summary']}")
    for note in rec.get("notes") or []:
        lines.append(f"Note:         {note}")

    if rec["warnings"]:
        lines.append("Warnings:")
        for w in rec["warnings"]:
            lines.append(f"  * {w}")
    if rec["setupSteps"]:
        lines.append("Recommended Setup Steps:")
        for step in rec["setupSteps"]:
            lines.append(f"  -> {step}")
    return "\n".join(lines)
