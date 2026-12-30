"""CUDA toolkit and llama.cpp runtime discovery."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any

_CUDA_VERSION_RE = re.compile(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_NVCC_RELEASE_RE = re.compile(r"release\s+(\d+\.\d+)", re.IGNORECASE)
_CUDART_DLL_RE = re.compile(r"cudart64_(\d+)(?:_(\d+))?\.dll", re.IGNORECASE)
_CUBLAS_DLL_RE = re.compile(r"cublas64_(\d+)\.dll", re.IGNORECASE)
_CUDA_DEVICE_RE = re.compile(r"\bCUDA\d*\s*:", re.IGNORECASE)
_OPENCL_DEVICE_RE = re.compile(r"\b(GPUOpenCL|OpenCL\d*)\s*:", re.IGNORECASE)
_VULKAN_DEVICE_RE = re.compile(r"\bVulkan\d*\s*:", re.IGNORECASE)

def _inspect_cuda_root(root: Path) -> dict[str, Any] | None:
    from app import environment

    _parse_version_tuple = environment._parse_version_tuple
    _run_probe = environment._run_probe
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
    from app import environment

    _parse_version_tuple = environment._parse_version_tuple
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
    """Inspect a llama.exe or llama-server.exe binary's architecture, binaryKind, backends, and devices."""
    from app import environment

    read_pe_machine = environment.read_pe_machine
    is_standalone_llama_server = environment.is_standalone_llama_server
    llama_server_command_prefix = environment.llama_server_command_prefix
    build_cuda_subprocess_env = environment.build_cuda_subprocess_env
    _run_probe = environment._run_probe
    exe = Path(path)
    arch = read_pe_machine(exe) or "unknown"
    binary_kind = "llama-server" if is_standalone_llama_server(exe) else "llama-serve"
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
    # Note: adreno-opencl-kernels.dll is optional and never required for OpenCL eligibility.
    has_opencl_dll = "ggml-opencl.dll" in dll_names
    has_vulkan_dll = "ggml-vulkan.dll" in dll_names

    prefix = llama_server_command_prefix(exe)
    sub_env = build_cuda_subprocess_env(cuda_toolkit) if arch == "x64" else None
    version = None
    devices_text = ""
    if arch in ("x64", "arm64"):
        code_v, out_v, err_v = _run_probe([*prefix, "--version"], timeout=4.0, env=sub_env)
        if code_v == 0:
            lines = [ln.strip() for ln in (out_v or err_v).splitlines() if ln.strip()]
            version = lines[0] if lines else None
        code_d, out_d, err_d = _run_probe([*prefix, "--list-devices"], timeout=5.0, env=sub_env)
        if code_d == 0:
            devices_text = (out_d or err_d).strip()

    cuda_device_verified = bool(_CUDA_DEVICE_RE.search(devices_text or ""))
    opencl_match = _OPENCL_DEVICE_RE.search(devices_text or "")
    opencl_device_verified = bool(opencl_match or "opencl" in (devices_text or "").lower())
    opencl_device = opencl_match.group(1) if opencl_match else ("GPUOpenCL" if opencl_device_verified else None)
    vulkan_device_verified = bool(_VULKAN_DEVICE_RE.search(devices_text or "") or "vulkan" in (devices_text or "").lower())

    backends: list[str] = []
    if cuda_device_verified or has_cuda_dll:
        backends.append("cuda")
    if opencl_device_verified or has_opencl_dll:
        backends.append("opencl")
    if vulkan_device_verified or has_vulkan_dll:
        backends.append("vulkan")
    backends.append("cpu")

    # Prefer CUDA on x64, OpenCL on combined ARM64 builds (even when Vulkan is also present).
    if "cuda" in backends:
        kind = "cuda"
    elif "opencl" in backends:
        kind = "opencl"
    elif "vulkan" in backends:
        kind = "vulkan"
    else:
        kind = "cpu"

    if kind == "cuda" and cuda_major is None and isinstance(cuda_toolkit, dict):
        active_tk = cuda_toolkit.get("active")
        if isinstance(active_tk, dict) and active_tk.get("major"):
            cuda_major = int(active_tk["major"])
            cuda_minor = int(active_tk.get("minor") or 0)

    return {
        "path": str(exe),
        "arch": arch,
        "binaryKind": binary_kind,
        "kind": kind,
        "backends": backends,
        "serverArgs": prefix[1:],
        "cudaDeviceVerified": cuda_device_verified,
        "openclDeviceVerified": opencl_device_verified,
        "openclDevice": opencl_device,
        "cudaMajor": cuda_major,
        "cudaMinor": cuda_minor,
        "version": version,
        "devicesOutput": devices_text,
    }

def _candidate_llama_paths(repo_root: Path, custom_path: str | None = None) -> list[Path]:
    from app import environment

    app_data_dir = environment.app_data_dir
    local_app = app_data_dir()
    base_local = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    candidates: list[Path] = []

    for raw in (custom_path, os.environ.get("LLAMA_PATH"), os.environ.get("LLAMA_SERVER_PATH")):
        if raw and str(raw).strip():
            candidates.append(Path(str(raw).strip()))

    for name in ("llama-server", "llama-server.exe", "llama", "llama.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))

    candidates.append(base_local / "Microsoft" / "WinGet" / "Links" / "llama-server.exe")
    winget_pkgs = base_local / "Microsoft" / "WinGet" / "Packages"
    if winget_pkgs.is_dir():
        for pkg in sorted(winget_pkgs.glob("ggml.llamacpp*")):
            if pkg.is_dir():
                candidates.extend(sorted(pkg.rglob("llama-server.exe")))

    candidates.append(base_local / "Microsoft" / "WindowsApps" / "llama-server.exe")
    candidates.append(base_local / "Microsoft" / "WindowsApps" / "llama.exe")

    for sub in ("llama-cuda", "llama-opencl", "llama-cpu", ""):
        for exe_name in ("llama-server.exe", "llama.exe"):
            p_local = local_app / "runtimes" / sub / exe_name if sub else local_app / "runtimes" / exe_name
            p_repo = repo_root / "runtimes" / sub / exe_name if sub else repo_root / "runtimes" / exe_name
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
    from app import environment

    _probe_http_models = environment._probe_http_models
    evaluate_nvidia_cuda_compatibility = environment.evaluate_nvidia_cuda_compatibility
    app_data_dir = environment.app_data_dir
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
    opencl_bins = [b for b in inspected if "opencl" in (b.get("backends") or []) or b["kind"] == "opencl"]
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
            "(or set Custom llama.exe Path in Settings > Models)."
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

    # Evaluate llama-opencl (ARM64 Adreno OpenCL)
    if native_arch != "arm64":
        opencl_status = "incompatible"
        opencl_reason = "Windows ARM64 OpenCL runtime is only applicable on ARM64 hosts."
        opencl_bin = None
    else:
        arm64_opencl = [b for b in opencl_bins if b["arch"] == "arm64"]
        if arm64_opencl:
            opencl_bin = arm64_opencl[0]
            opencl_status = "detected"
            dev_label = opencl_bin.get("openclDevice") or "OpenCL"
            opencl_reason = f"ARM64 OpenCL {opencl_bin.get('binaryKind', 'llama-server')} detected ({dev_label}; {opencl_bin['version'] or opencl_bin['path']})."
        elif opencl_bins:
            opencl_bin = opencl_bins[0]
            opencl_status = "incompatible"
            opencl_reason = f"Found {opencl_bin['path']} ({opencl_bin['arch']}), expected arm64."
        elif any(b["arch"] == "arm64" for b in inspected):
            opencl_bin = None
            opencl_status = "missing"
            opencl_reason = (
                "Found ARM64 llama.cpp without OpenCL support. Install WinGet ggml.llamacpp: "
                "`winget install --id ggml.llamacpp --exact --source winget --architecture arm64 --scope user`."
            )
        else:
            opencl_bin = None
            opencl_status = "missing"
            opencl_reason = (
                "No ARM64 llama-server.exe found. Install via "
                "`winget install --id ggml.llamacpp --exact --source winget --architecture arm64 --scope user` "
                "(or set Custom llama Path in Settings > Models)."
            )

    # Evaluate llama-cpu
    if native_arch == "arm64":
        arm64_cpu = next((b for b in inspected if b["arch"] == "arm64" and b["kind"] == "cpu"), None)
        arm64_any = next((b for b in inspected if b["arch"] == "arm64"), None)
        if arm64_cpu:
            cpu_bin = arm64_cpu
            cpu_status = "detected"
            cpu_reason = f"ARM64 CPU {arm64_cpu.get('binaryKind', 'llama-server')} detected ({arm64_cpu['version'] or arm64_cpu['path']})."
        elif arm64_any:
            cpu_bin = arm64_any
            cpu_status = "detected"
            cpu_reason = f"ARM64 CPU mode (-ngl 0) available via {arm64_any['path']}."
        elif inspected:
            cpu_bin = inspected[0]
            cpu_status = "incompatible"
            cpu_reason = f"Found {cpu_bin['path']} ({cpu_bin['arch']}), expected arm64."
        else:
            cpu_bin = None
            cpu_status = "missing"
            cpu_reason = (
                "No ARM64 llama-server.exe found. Install via "
                "`winget install --id ggml.llamacpp --exact --source winget --architecture arm64 --scope user`."
            )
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
                "or set Custom llama.exe Path in Settings > Models."
            )

    # Vulkan GPU acceleration for non-NVIDIA GPUs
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
        "llama-opencl": {
            "status": opencl_status,
            "reason": opencl_reason,
            "binary": opencl_bin,
            "recommendedFolder": str(app_data_dir() / "runtimes" / "llama-opencl"),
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
