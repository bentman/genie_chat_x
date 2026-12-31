"""Non-destructive host hardware verification tests skipped automatically when hardware is absent."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.geniex import find_geniex_binary
from app.environment import (
    detect_cuda_toolkit,
    detect_environment,
    detect_gpus,
    detect_os_and_arch,
    find_llama_binary,
    inspect_llama_binary,
    llama_hf_cache_dir,
)
from app.runtimes import GenieXAdapter, GgufModelStore, LlamaCppAdapter, list_hf_cached_models, read_gguf_metadata

_IS_WINDOWS = sys.platform == "win32"
try:
    _OS_INFO = detect_os_and_arch()
except Exception:
    _OS_INFO = {}
_IS_ARM64 = _OS_INFO.get("nativeArch") == "arm64"
try:
    _GPUS = detect_gpus() if _IS_WINDOWS else []
except Exception:
    _GPUS = []
_NVIDIA_GPUS = [g for g in _GPUS if g.get("vendor") == "nvidia"]
try:
    _LLAMA_BIN = find_llama_binary()
except Exception:
    _LLAMA_BIN = None
try:
    _GENIEX_BIN = find_geniex_binary()
except Exception:
    _GENIEX_BIN = None


class HostHardwareTests(unittest.TestCase):
    """Read-only checks exercising actual host hardware/binaries when present."""

    @unittest.skipUnless(_IS_WINDOWS, "Requires Windows host")
    def test_real_windows_environment_detection(self) -> None:
        rep = detect_environment()
        self.assertTrue(rep.get("os", {}).get("nativeArch"))
        self.assertTrue(rep.get("cpu", {}).get("name"))
        self.assertGreater(int(rep.get("memory", {}).get("totalBytes") or 0), 0)
        self.assertIn("runtimes", rep)
        self.assertTrue(rep.get("recommendation", {}).get("defaultRuntime"))

    @unittest.skipUnless(bool(_NVIDIA_GPUS), "No NVIDIA GPU detected on this host")
    def test_real_nvidia_cuda_gpu_and_toolkit(self) -> None:
        gpu = _NVIDIA_GPUS[0]
        self.assertTrue(gpu.get("name"))
        self.assertGreater(int(gpu.get("totalVramBytes") or 0), 0)
        self.assertTrue(gpu.get("driverVersion"))
        tk = detect_cuda_toolkit()
        self.assertIn(tk.get("status"), {"detected", "missing"})

    @unittest.skipUnless(bool(_LLAMA_BIN), "llama.exe not installed on this host")
    def test_real_llama_binary_cli_flags_and_cache(self) -> None:
        assert _LLAMA_BIN is not None
        info = inspect_llama_binary(_LLAMA_BIN)
        self.assertIn(info.get("arch"), {"x64", "arm64"})
        self.assertIsInstance(info.get("serverArgs"), list)

        with tempfile.TemporaryDirectory() as tmp:
            adapter = LlamaCppAdapter(
                mode="cuda" if _NVIDIA_GPUS else "cpu",
                gguf_store=GgufModelStore(catalog_path=Path(tmp) / "gguf.json"),
            )
            adapter._probe_cli_flags(_LLAMA_BIN)
            self.assertIsInstance(adapter._supports_reasoning_flag, bool)
            self.assertIsInstance(adapter._supports_reasoning_budget, bool)
            self.assertIsInstance(adapter._supports_flash_attn, bool)
            self.assertIsInstance(adapter._supports_kv_type_k, bool)
            self.assertIsInstance(adapter._supports_kv_type_v, bool)

        cache_dir = llama_hf_cache_dir()
        cached = list_hf_cached_models(binary=_LLAMA_BIN, cache_dir=cache_dir)
        self.assertIsInstance(cached, list)
        first_gguf: Path | None = None
        for entry in cached:
            variants = entry.get("variants") if isinstance(entry.get("variants"), dict) else {}
            for v in variants.values():
                ep = Path(str(v.get("entryPath") or ""))
                if ep.is_file() and ep.suffix.lower() == ".gguf":
                    first_gguf = ep
                    break
            if first_gguf is not None:
                break
        if first_gguf is None:
            self.skipTest("No cached GGUF model found in Hugging Face hub cache")
        meta = read_gguf_metadata(first_gguf)
        self.assertTrue(meta)

    @unittest.skipUnless(_IS_ARM64 and bool(_GENIEX_BIN), "Requires Windows ARM64 with Qualcomm GenieX installed")
    def test_real_arm64_geniex_cli_and_server(self) -> None:
        adapter = GenieXAdapter()
        try:
            installed = adapter.list_installed_models()
        except Exception as exc:
            if "Access is denied" in str(exc) or "WinError 5" in str(exc):
                self.skipTest(f"GenieX CLI blocked by sandbox/permissions: {exc}")
            raise
        self.assertIsInstance(installed, list)
        if not adapter.manager.health_check()[0]:
            self.skipTest("GenieX CLI verified; local GenieX server is not currently running")
        samplers = adapter._probe_supported_samplers()
        self.assertTrue(samplers)

    @unittest.skipUnless(_IS_ARM64, "Requires Windows ARM64 host")
    def test_real_arm64_llama_server_opencl(self) -> None:
        from app.environment import _run_probe
        from app.environment_runtime import find_llama_binary, inspect_llama_binary

        binary = find_llama_binary()
        if not binary:
            self.skipTest("No ARM64 llama-server.exe / llama.exe installed on this host")
        info = inspect_llama_binary(binary)
        self.assertEqual(info["arch"], "arm64")
        if "opencl" not in (info.get("backends") or []):
            self.skipTest("Installed ARM64 llama binary does not report OpenCL backend")
        if not info["devicesOutput"]:
            # Some builds (13849) list devices on screen but return nothing when captured; a failed run still fails here.
            code, out, err = _run_probe([binary, *info["serverArgs"], "--list-devices"])
            self.assertEqual(code, 0, "llama-server --list-devices failed")
            if not (out or err).strip():
                self.skipTest("This llama-server returns an empty device list when its output is captured")
        self.assertTrue(info["openclDeviceVerified"])


if __name__ == "__main__":
    unittest.main()
