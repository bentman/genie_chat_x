"""Shared boundaries for offline tests. Real hardware checks live in test_hardware."""
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

# Search builds its user agent at import time. platform.machine() runs cmd /c ver on Windows.
with patch("platform.machine", return_value="AMD64"):
    import app.api.search  # noqa: F401


class IsolatedTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        home = cls.enterClassContext(tempfile.TemporaryDirectory())
        paths = ("USERPROFILE", "HOME", "APPDATA", "LOCALAPPDATA", "CODEX_HOME", "HF_HOME",
                 "LLAMA_CACHE", "HF_HUB_CACHE", "GENIEX_DATADIR")
        env = dict.fromkeys(paths, home)
        if not getattr(cls, "refresh_catalog", False):
            env.update(NO_PROXY="*", no_proxy="*", HF_TOKEN="", TAVILY_API_KEY="")
        cls.enterClassContext(patch.dict(os.environ, env))
        cls.enterClassContext(patch.object(tempfile, "tempdir", str(Path(home).resolve())))
        # Record even probes whose exceptions the app catches.
        blocked = []

        def reject(what):
            blocked.append(what)
            raise AssertionError(f"Unexpected test dependency: {what}")

        def check():
            if blocked:
                raise AssertionError(f"Unmocked dependencies in {cls.__name__}: {blocked}")

        cls.addClassCleanup(check)
        def no_process(args, *unused, **kwargs):
            reject(f"subprocess {args[0] if isinstance(args, (list, tuple)) else str(args).split()[0]}")

        cls.enterClassContext(patch.object(subprocess, "Popen", no_process))
        # The adapter imports the finder directly. Tests opt in to a simulated CLI.
        cls.enterClassContext(patch("app.api.geniex.find_geniex_binary", return_value=None))
        cls.enterClassContext(patch("app.runtimes.geniex_adapter.find_geniex_binary", return_value=None))
        if getattr(cls, "refresh_catalog", False):
            return
        # Register only ephemeral loopback servers started by this test class.
        addresses = set()
        bind, resolve, connect = HTTPServer.server_bind, socket.getaddrinfo, socket.socket.connect

        def bind_test_server(server):
            if server.server_address != ("127.0.0.1", 0):
                reject(server.server_address)
            bind(server)
            addresses.add(server.server_address)

        def resolve_local(host, port, *args, **kwargs):
            if host not in ("127.0.0.1", "::1", "localhost"):
                reject(host)
            return resolve(host, port, *args, **kwargs)

        def local_only(method):
            def checked(sock, address):
                if address not in addresses:
                    reject(address)
                return method(sock, address)
            return checked

        cls.enterClassContext(patch.object(HTTPServer, "server_bind", bind_test_server))
        cls.enterClassContext(patch.object(socket, "getaddrinfo", resolve_local))
        cls.enterClassContext(patch.object(socket.socket, "connect", local_only(connect)))
        cls.enterClassContext(patch.object(socket.socket, "connect_ex", local_only(socket.socket.connect_ex)))


def fake_x64_env(total_vram_gb: int = 12, free_vram_gb: int = 10) -> dict[str, object]:
    return {
        "os": {"osName": "windows", "osLabel": "Windows 11", "osVersion": "10.0.26100", "nativeArch": "x64", "processArch": "x64", "emulated": False},
        "cpu": {"name": "Intel Core i9", "logicalCores": 16, "physicalCores": 8, "avx2": True, "isQualcomm": False},
        "memory": {"totalBytes": 32 * 1024**3, "availBytes": 20 * 1024**3},
        "gpus": [
            {
                "index": 0,
                "vendor": "nvidia",
                "name": "NVIDIA GeForce RTX 3060",
                "totalVramBytes": total_vram_gb * 1024**3,
                "freeVramBytes": free_vram_gb * 1024**3,
                "vramStatus": "detected",
                "driverVersion": "560.70",
                "computeCap": "8.6",
                "driverMaxCuda": "12.6",
            }
        ],
        "python": {"venv": {"status": "detected"}},
        "runtimes": {
            "geniex": {"id": "geniex", "status": "incompatible", "reason": "x64 host"},
            "llama-cuda": {"id": "llama-cuda", "status": "detected", "reason": "CUDA ready", "binary": {"path": "C:\\llama\\llama.exe", "version": "b5000", "arch": "x64", "kind": "cuda"}},
            "llama-cpu": {"id": "llama-cpu", "status": "detected", "reason": "CPU ready", "binary": {"path": "C:\\llama\\llama.exe", "version": "b5000", "arch": "x64", "kind": "cpu"}},
            "llama-vulkan": {"id": "llama-vulkan", "status": "deferred", "reason": "Vulkan deferred"},
        },
        "recommendation": {
            "defaultRuntime": "llama-cuda",
            "recommendedQuant": "Q4_K_M",
            "recommendedContext": 8192,
            "summary": "CUDA ready",
            "warnings": [],
            "setupSteps": [],
            "deferredCapabilities": {"vulkan": "deferred"},
        },
    }


def serve(server, cleanup):
    cleanup(server.server_close)
    threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True).start()
    cleanup(server.shutdown)
    return f"http://127.0.0.1:{server.server_port}"


def start_app(cleanup, token, *, env=None, upstream=None):
    """Run the real HTTP app with disposable stores and a simulated host."""
    from app.api.launch import LaunchHelper
    from app.server import create_http_server, create_services

    tmp = tempfile.TemporaryDirectory()
    cleanup(tmp.cleanup)
    root = Path(tmp.name)
    services = create_services(
        port=0, session_token=token, env_report=env or fake_x64_env(),
        conversations_path=root / "conv.json", search_config_path=root / "search.json",
        runtime_config_path=root / "rt.json", gguf_catalog_path=root / "gguf.json",
        model_profiles_path=root / "profiles.json", hf_cache_dir=root / "hf",
        llama_base_url=upstream.url if upstream else None,
    )
    services.launch = LaunchHelper(root / "launch.json")
    server, _ = create_http_server(port=0, services=services)
    url = serve(server, cleanup)
    return server, services, url


class FakeModel:
    """Loopback upstream. Supply scripted replies or a responder(request_number, payload)."""

    def __init__(self, cleanup, model=None):
        self.requests = []
        self.script = []
        self.responder = None
        self.hung_up = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def send_json(self, status, data):
                body = json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                routes = {
                    "/health": {"status": "ok"},
                    "/v1/models": {"data": [{"id": model}]},
                    "/props": {"default_generation_settings": {"n_ctx": 8192}},
                }
                if model and self.path in routes:
                    self.send_json(200, routes[self.path])
                else:
                    self.send_json(404, {})

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(payload)
                answer = fake.responder(len(fake.requests), payload) if fake.responder else fake.script.pop(0)
                if isinstance(answer, tuple):
                    status, answer = answer
                    if status != 200:
                        self.send_json(status, answer)
                        return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                try:
                    for chunk in answer:
                        if isinstance(chunk, float):
                            time.sleep(chunk)
                            continue
                        self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    fake.hung_up.set()

        self.url = serve(ThreadingHTTPServer(("127.0.0.1", 0), Handler), cleanup)
