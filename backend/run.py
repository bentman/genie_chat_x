"""Single-instance desktop entrypoint for genie_chat_x (Edge App Mode + Python backend)."""

from __future__ import annotations

import argparse
import atexit
import ctypes
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.environment import (
    detect_environment,
    detect_os_and_arch,
    detect_python_and_venv,
    format_environment_report,
)
from app.server import create_http_server, create_services

DEFAULT_PORT = int(os.environ.get("GENIE_CHAT_X_PORT", "18383"))
_CTRL_HANDLER_REF = None


def _app_data_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    path = Path(local_app) / "GenieChatX"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _instance_file() -> Path:
    return _app_data_dir() / "instance.json"


def _probe_existing_instance(port: int, timeout: float = 0.8) -> bool:
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{port}/health")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("app") == "genie_chat_x" and data.get("ok") is True
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return False


def find_running_instance_port(instance_path: Path | None = None) -> int | None:
    """Return port of an already-running healthy genie_chat_x instance, if any."""
    file_path = instance_path or _instance_file()
    if not file_path.is_file():
        return None
    try:
        meta = json.loads(file_path.read_text(encoding="utf-8"))
        port = int(meta.get("port") or 0)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    if port > 0 and _probe_existing_instance(port):
        return port
    return None


def pick_bind_port(preferred: int = DEFAULT_PORT) -> int:
    """Return preferred port if unbound on 127.0.0.1, otherwise allocate a free ephemeral port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    return 0


def find_edge_binary() -> str | None:
    """Locate Microsoft Edge for standalone App Mode windowing on Windows."""
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        / "Microsoft"
        / "Edge"
        / "Application"
        / "msedge.exe",
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Microsoft"
        / "Edge"
        / "Application"
        / "msedge.exe",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def _default_window_size() -> tuple[int, int]:
    """Choose a balanced desktop window size clamped cleanly inside the Windows work area."""
    if sys.platform == "win32":
        try:
            import ctypes.wintypes

            rect = ctypes.wintypes.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(rect), 0):
                work_w = max(800, rect.right - rect.left)
                work_h = max(600, rect.bottom - rect.top)
                return min(1320, int(work_w * 0.88)), min(840, int(work_h * 0.88))
        except Exception:
            pass
    return 1280, 820


def launch_desktop_window(url: str) -> None:
    """Open genie_chat_x in Microsoft Edge App Mode, falling back to default browser."""
    edge = find_edge_binary()
    if edge:
        profile_dir = _app_data_dir() / "edge-profile"
        profile_dir.mkdir(parents=True, exist_ok=True)
        w, h = _default_window_size()
        subprocess.Popen(
            [
                edge,
                f"--app={url}",
                f"--user-data-dir={profile_dir}",
                f"--window-size={w},{h}",
                "--no-first-run",
                "--no-default-browser-check",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
        )
        return
    webbrowser.open(url)


def _register_shutdown_hooks(server, services) -> None:
    def _shutdown() -> None:
        services.pulls.stop_all()
        failures = services.runtimes.stop_all_owned()
        for failure in failures:
            print(f"Warning: failed to stop runtime {failure}")
        threading.Thread(target=server.shutdown, daemon=True).start()

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            signal.signal(sig, lambda _s, _f: _shutdown())

    if sys.platform == "win32":
        global _CTRL_HANDLER_REF
        handler_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_ulong)

        def _ctrl_handler(_ctrl_type: int) -> bool:
            _shutdown()
            return False

        _CTRL_HANDLER_REF = handler_type(_ctrl_handler)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(_CTRL_HANDLER_REF, True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch genie_chat_x desktop app.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--no-autostart-geniex", action="store_true")
    parser.add_argument("--no-autostart-runtime", action="store_true")
    parser.add_argument("--check", action="store_true", help="Inspect host hardware, Python/.venv, and runtimes without modifying anything.")
    parser.add_argument("--json", action="store_true", help="Output --check report as JSON.")
    parser.add_argument(
        "--print-recommended-python",
        action="store_true",
        help="Print the path to the recommended native-architecture Python interpreter and exit.",
    )
    args = parser.parse_args()

    if args.print_recommended_python:
        os_info = detect_os_and_arch()
        py_info = detect_python_and_venv(BACKEND_DIR.parent, os_info)
        rec_py = py_info.get("recommendedInterpreter") or {}
        rec_path = str(rec_py.get("path") or "").strip()
        if rec_path:
            print(rec_path)
            return
        sys.exit(1)

    if args.check:
        report = detect_environment()
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_environment_report(report))
        return

    existing_port = find_running_instance_port()
    if existing_port is not None:
        url = f"http://127.0.0.1:{existing_port}/"
        print(f"genie_chat_x is already running at {url}; reopening window.")
        if not args.no_open:
            launch_desktop_window(url)
        return

    bind_port = pick_bind_port(args.port)
    services = create_services(port=bind_port)
    server, services = create_http_server(port=bind_port, services=services)
    actual_port = server.server_port
    app_origin = f"http://127.0.0.1:{actual_port}"
    url = f"{app_origin}/"

    inst_file = _instance_file()

    def _cleanup() -> None:
        services.pulls.stop_all()
        failures = services.runtimes.stop_all_owned()
        for failure in failures:
            print(f"Warning: failed to stop runtime {failure}")
        try:
            if inst_file.is_file():
                meta = json.loads(inst_file.read_text(encoding="utf-8"))
                if int(meta.get("pid") or 0) == os.getpid():
                    inst_file.unlink(missing_ok=True)
        except OSError:
            pass

    atexit.register(_cleanup)
    _register_shutdown_hooks(server, services)

    inst_file.write_text(
        json.dumps({"pid": os.getpid(), "port": actual_port}),
        encoding="utf-8",
    )

    active = services.runtimes.get_active()
    rec = services.environment.get("recommendation") or {}
    print(f"Active runtime: {active.display_name} ({rec.get('summary') or ''})")
    for warn in rec.get("warnings") or []:
        print(f"Notice: {warn}")

    no_autostart = args.no_autostart_geniex or args.no_autostart_runtime
    if not no_autostart and active.runtime_id == "geniex":
        try:
            print("Checking / starting GenieX server on 127.0.0.1:18181...")
            services.geniex.ensure_started(app_origin=app_origin)
        except Exception as exc:
            print(f"Warning: could not auto-start geniex serve ({exc}).")

    print(f"genie_chat_x running at {url}")
    if not args.no_open:
        threading.Timer(0.25, lambda: launch_desktop_window(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down genie_chat_x...")
    finally:
        server.server_close()
        _cleanup()


if __name__ == "__main__":
    main()
