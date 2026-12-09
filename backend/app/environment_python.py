"""Python interpreter and backend virtual-environment discovery."""

from __future__ import annotations

import os
import logging
import platform
import re
import shutil
import sys
from pathlib import Path
from typing import Any

_LOGGER = logging.getLogger(__name__)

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
    except OSError as exc:
        _LOGGER.debug("Could not read virtual environment configuration %s: %s", cfg_path, exc)
        pass
    return out

def _discover_python_interpreters() -> list[dict[str, Any]]:
    from app import environment

    _run_probe = environment._run_probe
    read_pe_machine = environment.read_pe_machine
    normalize_arch = environment.normalize_arch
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
    from app import environment

    _parse_version_tuple = environment._parse_version_tuple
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
    from app import environment

    _discover_python_interpreters = environment._discover_python_interpreters
    _parse_pyvenv_cfg = environment._parse_pyvenv_cfg
    _read_dist_version = environment._read_dist_version
    normalize_arch = environment.normalize_arch
    read_pe_machine = environment.read_pe_machine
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
