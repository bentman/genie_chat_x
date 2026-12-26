"""GenieX runtime lifecycle, health checks, and host hardware telemetry."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

GENIEX_HOST = os.environ.get("GENIEX_HOST", "127.0.0.1:18181")
GENIEX_BASE_URL = f"http://{GENIEX_HOST}"
DEFAULT_KEEPALIVE_SECONDS = 900


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def find_geniex_binary() -> str | None:
    """Locate geniex.exe on PATH or the standard per-user install directory."""
    found = shutil.which("geniex") or shutil.which("geniex.exe")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    candidate = Path(local_app) / "GenieX CLI" / "geniex.exe"
    return str(candidate) if candidate.is_file() else None


def get_cli_version(binary: str | None = None) -> str | None:
    """Return the installed GenieX CLI version string, or None if unavailable."""
    exe = binary or find_geniex_binary()
    if not exe:
        return None
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [exe, "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            creationflags=flags,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in proc.stdout.splitlines():
        if "GenieX CLI Version:" in line:
            return line.split(":", 1)[1].strip()
    return None


def get_memory_info() -> dict[str, int]:
    """Read total and currently available physical RAM in bytes on Windows."""
    if hasattr(ctypes, "windll") and hasattr(ctypes.windll, "kernel32"):
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {
                "totalBytes": int(status.ullTotalPhys),
                "availBytes": int(status.ullAvailPhys),
            }
    return {"totalBytes": 16 * 1024**3, "availBytes": 8 * 1024**3}


def get_disk_info(path: Path | None = None) -> dict[str, int]:
    """Read free and total disk space for the GenieX cache drive."""
    target = path or (Path.home() / ".cache")
    while not target.exists() and target.parent != target:
        target = target.parent
    usage = shutil.disk_usage(target)
    return {"freeBytes": int(usage.free), "totalBytes": int(usage.total)}


class GenieXManager:
    """Manages health checks and owned-only lifecycle for `geniex serve`."""

    def __init__(self, base_url: str = GENIEX_BASE_URL) -> None:
        self.base_url = base_url.rstrip("/")
        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._cli_version_cache: str | None = None

    def health_check(self, timeout: float = 1.5) -> tuple[bool, list[str]]:
        """Probe /v1/models on geniex serve; returns (online, model_ids)."""
        req = urllib.request.Request(
            f"{self.base_url}/v1/models",
            headers={"Accept": "application/json"},
        )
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

    def get_server_status(self, timeout: float = 1.2) -> dict[str, object] | None:
        """Probe /status on geniex serve; returns parsed JSON or None when unavailable."""
        req = urllib.request.Request(
            f"{self.base_url}/status",
            headers={"Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                payload = json.loads(resp.read().decode("utf-8"))
                return payload if isinstance(payload, dict) else None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return None

    def is_loading_model(self, timeout: float = 1.0) -> bool:
        """Return True if /health reports 503 Loading model."""
        req = urllib.request.Request(
            f"{self.base_url}/health",
            headers={"Accept": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout):
                return False
        except urllib.error.HTTPError as exc:
            return exc.code == 503
        except (urllib.error.URLError, TimeoutError, OSError):
            return False

    def is_owned_running(self) -> bool:
        """Return True only if this process spawned a still-running geniex serve."""
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def get_status(self) -> dict[str, object]:
        """Return GenieX server state, CLI presence, and host RAM/disk stats."""
        binary = find_geniex_binary()
        if binary and self._cli_version_cache is None:
            self._cli_version_cache = get_cli_version(binary)
        online, models = self.health_check()
        return {
            "geniexInstalled": binary is not None,
            "cliVersion": self._cli_version_cache,
            "serverRunning": online,
            "ownedByApp": self.is_owned_running(),
            "geniexBaseUrl": self.base_url,
            "servingModels": models,
            "memory": get_memory_info(),
            "disk": get_disk_info(),
        }

    def ensure_started(
        self,
        *,
        app_origin: str | None = None,
        wait_seconds: float = 15.0,
        keepalive_seconds: int = DEFAULT_KEEPALIVE_SECONDS,
        extra_options: str = "",
    ) -> dict[str, object]:
        """Start `geniex serve` only if offline; never replaces an external listener."""
        online, _ = self.health_check()
        if online:
            return self.get_status()

        binary = find_geniex_binary()
        if not binary:
            raise FileNotFoundError(
                "geniex.exe was not found on PATH or in %LOCALAPPDATA%\\GenieX CLI"
            )

        ka = max(60, min(86400, int(keepalive_seconds or DEFAULT_KEEPALIVE_SECONDS)))
        cmd = [binary, "serve", "--host", GENIEX_HOST, "--keepalive", str(ka)]
        if app_origin:
            cmd.extend(["--origins", app_origin])
        if extra_options:
            from app.runtimes.profiles import GENIEX_APP_OPTIONS, parse_extra_options

            cmd.extend(f"--{name}={value}" for name, value in parse_extra_options(extra_options, GENIEX_APP_OPTIONS))

        with self._lock:
            if self._process is None or self._process.poll() is not None:
                flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                self._process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    creationflags=flags,
                )

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            online, _ = self.health_check(timeout=1.0)
            if online:
                return self.get_status()
            with self._lock:
                if self._process is not None and self._process.poll() is not None:
                    raise RuntimeError(
                        f"geniex serve exited early with code {self._process.returncode}"
                        + (". Check the extra GenieX options under Hardware & setup." if extra_options else "")
                    )
            time.sleep(0.4)

        raise TimeoutError("Timed out waiting for geniex serve to become ready")

    def stop_owned(self) -> dict[str, object]:
        """Stop `geniex serve` only if this app spawned it."""
        with self._lock:
            proc = self._process
            self._process = None

        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

        return self.get_status()
