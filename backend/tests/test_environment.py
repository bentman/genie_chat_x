"""Portable unit tests for environment detection, PE arch reading, CUDA compatibility, and .venv checks."""

from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from tests.support import IsolatedTestCase

from app.environment import (
    _build_recommendations,
    build_cuda_subprocess_env,
    detect_cuda_toolkit,
    detect_os_and_arch,
    detect_python_and_venv,
    evaluate_nvidia_cuda_compatibility,
    llama_download_command_prefix,
    llama_hf_cache_dir,
    llama_server_command_prefix,
    read_pe_machine,
    select_recommended_python,
)


def _write_synthetic_pe(path: Path, machine: int) -> None:
    """Create a minimal valid PE header with the given COFF Machine word."""
    buf = bytearray(0x90)
    buf[0:2] = b"MZ"
    struct.pack_into("<I", buf, 0x3C, 0x80)
    buf[0x80:0x84] = b"PE\x00\x00"
    struct.pack_into("<H", buf, 0x84, machine)
    path.write_bytes(bytes(buf))


class PeAndArchTests(IsolatedTestCase):
    def test_read_pe_machine_identifies_x64_arm64_x86_and_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p_x64 = root / "x64.exe"
            p_arm64 = root / "arm64.exe"
            p_x86 = root / "x86.exe"
            p_bad = root / "bad.exe"

            _write_synthetic_pe(p_x64, 0x8664)
            _write_synthetic_pe(p_arm64, 0xAA64)
            _write_synthetic_pe(p_x86, 0x014C)
            p_bad.write_bytes(b"NOT_A_PE")

            self.assertEqual(read_pe_machine(p_x64), "x64")
            self.assertEqual(read_pe_machine(p_arm64), "arm64")
            self.assertEqual(read_pe_machine(p_x86), "x86")
            self.assertEqual(read_pe_machine(p_bad), "unknown")
            self.assertIsNone(read_pe_machine(root / "missing.exe"))

    def test_detect_os_and_arch_catches_emulation(self) -> None:
        with (
            patch("app.environment._probe_is_wow64_process2", return_value=("x64", "arm64")),
            patch("app.environment.platform.system", return_value="Windows"),
            patch("app.environment.platform.version", return_value="10.0.26100"),
            patch("app.environment.platform.release", return_value="11"),
            patch("app.environment.platform.machine", return_value="AMD64"),
            patch("app.environment.sys.getwindowsversion", create=True) as version,
        ):
            version.return_value.configure_mock(major=10, minor=0, build=26100)
            info = detect_os_and_arch()
        self.assertEqual(info["nativeArch"], "arm64")
        self.assertEqual(info["processArch"], "x64")
        self.assertTrue(info["emulated"])
        self.assertIn("emulation", info["emulationDetail"].lower())


class NvidiaCudaCompatibilityTests(IsolatedTestCase):
    def test_nvidia_cuda_compatibility_matrix(self) -> None:
        kepler = {"name": "NVIDIA GeForce GTX 770", "computeCap": "3.0", "driverMaxCuda": "11.4", "driverVersion": "474.0"}
        self.assertEqual(evaluate_nvidia_cuda_compatibility(kepler, {"cudaMajor": 12, "cudaMinor": 4})["status"], "incompatible")

        maxwell = {"name": "NVIDIA GeForce GTX 970", "computeCap": "5.2", "driverMaxCuda": "12.4", "driverVersion": "551.61"}
        self.assertEqual(evaluate_nvidia_cuda_compatibility(maxwell, {"cudaMajor": 12, "cudaMinor": 4})["status"], "incompatible")

        pascal = {"name": "NVIDIA GeForce GTX 1080", "computeCap": "6.1", "driverMaxCuda": "12.6", "driverVersion": "560.70"}
        bad_pascal = evaluate_nvidia_cuda_compatibility(pascal, {"cudaMajor": 13, "cudaMinor": 0})
        self.assertEqual(bad_pascal["status"], "incompatible")
        self.assertIn("12.4", bad_pascal["reason"])
        self.assertEqual(evaluate_nvidia_cuda_compatibility(pascal, {"cudaMajor": 12, "cudaMinor": 4})["status"], "detected")

        rtx4070 = {"name": "NVIDIA GeForce RTX 4070", "computeCap": "8.9", "driverMaxCuda": "12.2", "driverVersion": "535.98"}
        self.assertEqual(evaluate_nvidia_cuda_compatibility(rtx4070, {"cudaMajor": 13, "cudaMinor": 0})["status"], "incompatible")

        rtx5080 = {"name": "NVIDIA GeForce RTX 5080", "computeCap": "12.0", "driverMaxCuda": "13.0", "driverVersion": "572.16"}
        self.assertEqual(evaluate_nvidia_cuda_compatibility(rtx5080, {"cudaMajor": 12, "cudaMinor": 4})["status"], "incompatible")
        self.assertEqual(evaluate_nvidia_cuda_compatibility(rtx5080, {"cudaMajor": 12, "cudaMinor": 8})["status"], "detected")


class VenvAndEnvironmentMatrixTests(IsolatedTestCase):
    def test_missing_and_wrong_arch_venv_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "backend").mkdir()
            os_x64 = {"nativeArch": "x64", "processArch": "x64"}

            with patch("app.environment._discover_python_interpreters", return_value=[{"path": "C:\\Py312\\python.exe", "version": "3.12", "arch": "x64"}]):
                missing = detect_python_and_venv(repo, os_x64)
            self.assertEqual(missing["venv"]["status"], "missing")
            self.assertFalse((repo / "backend" / ".venv").exists())

            # Create wrong-arch (ARM64) .venv on x64 host -> must report incompatible without altering it.
            scripts = repo / "backend" / ".venv" / "Scripts"
            scripts.mkdir(parents=True)
            _write_synthetic_pe(scripts / "python.exe", 0xAA64)
            (repo / "backend" / ".venv" / "pyvenv.cfg").write_text("version_info = 3.13.1\n", encoding="utf-8")
            site = repo / "backend" / ".venv" / "Lib" / "site-packages"
            (site / "pypdf-6.21.4.dist-info").mkdir(parents=True)
            (site / "pypdf-6.21.4.dist-info" / "METADATA").write_text("Version: 6.21.4\n", encoding="utf-8")
            (site / "ddgs-9.16.1.dist-info").mkdir(parents=True)
            (site / "ddgs-9.16.1.dist-info" / "METADATA").write_text("Version: 9.16.1\n", encoding="utf-8")

            with patch("app.environment._discover_python_interpreters", return_value=[]):
                wrong = detect_python_and_venv(repo, os_x64)
            self.assertEqual(wrong["venv"]["status"], "incompatible")
            self.assertEqual(wrong["venv"]["arch"], "arm64")

            # Valid x64 .venv
            _write_synthetic_pe(scripts / "python.exe", 0x8664)
            with patch("app.environment._discover_python_interpreters", return_value=[]):
                valid = detect_python_and_venv(repo, os_x64)
            self.assertEqual(valid["venv"]["status"], "detected")

            # Empty/incomplete .venv directory is flagged incompatible rather than missing
            inc_repo = Path(tmp) / "inc"
            (inc_repo / "backend" / ".venv").mkdir(parents=True)
            with patch("app.environment._discover_python_interpreters", return_value=[]):
                broken = detect_python_and_venv(inc_repo, os_x64)
            self.assertEqual(broken["venv"]["status"], "incompatible")
            self.assertTrue(broken["venv"]["exists"])
            self.assertIn("incomplete", broken["venv"]["recommendation"].lower())

    def test_select_recommended_python_prefers_native_standard_installs(self) -> None:
        candidates = [
            {"path": r"C:\Users\u\AppData\Roaming\uv\python\cpython-3.11.15-windows-x86_64-none\python.exe", "version": "3.11.15", "arch": "x64"},
            {"path": r"C:\Users\u\AppData\Local\Programs\Python\Python312-arm64\python.exe", "version": "3.12", "arch": "arm64"},
            {"path": r"C:\Users\u\AppData\Local\Programs\Python\Python312\python.exe", "version": "3.12", "arch": "x64"},
            {"path": r"C:\Users\u\AppData\Local\Programs\Python\Python39\python.exe", "version": "3.9", "arch": "x64"},
        ]
        chosen_x64 = select_recommended_python(candidates, "x64")
        self.assertIsNotNone(chosen_x64)
        self.assertEqual(chosen_x64["path"], r"C:\Users\u\AppData\Local\Programs\Python\Python312\python.exe")

        chosen_arm64 = select_recommended_python(candidates, "arm64")
        self.assertIsNotNone(chosen_arm64)
        self.assertEqual(chosen_arm64["arch"], "arm64")

    def test_check_recommendations_for_geniex_and_nvidia(self) -> None:
        missing = {"status": "missing", "reason": "not found"}
        python_info = {"venv": {"status": "detected"}}
        common = {"memory": {"totalBytes": 16 * 1024**3}, "python_info": python_info}

        geniex = _build_recommendations(
            os_info={"nativeArch": "arm64"},
            gpus=[],
            qualcomm={"status": "detected"},
            llama_info={"llama-cuda": missing, "llama-cpu": missing, "llama-vulkan": missing},
            **common,
        )
        self.assertEqual((geniex["defaultRuntime"], geniex["recommendedQuant"]), ("geniex", "Q4_0"))
        self.assertEqual(geniex["recommendedContext"], 8192)  # GenieX GGUF default; AI Hub stays 4096
        self.assertTrue(any("4,096" in note for note in geniex["notes"]))
        self.assertTrue(any("genie" in note for note in geniex["notes"]))

        rtx = {"vendor": "nvidia", "name": "NVIDIA GeForce RTX 4090", "totalVramBytes": 24 * 1024**3}
        nvidia = _build_recommendations(
            os_info={"nativeArch": "x64"},
            gpus=[rtx],
            qualcomm={},
            llama_info={"llama-cuda": {"status": "detected", "reason": ""}, "llama-cpu": missing, "llama-vulkan": missing},
            **common,
        )
        self.assertEqual((nvidia["defaultRuntime"], nvidia["recommendedQuant"]), ("llama-cuda", "Q4_K_M or larger"))
        self.assertEqual(nvidia["recommendedContext"], 0)  # chat and agents: the model's own, fitted by llama serve
        self.assertTrue(any("27-32B" in note for note in nvidia["notes"]))
        self.assertTrue(any("largest quant" in note for note in nvidia["notes"]))
        self.assertTrue(any(note.startswith("Chats use the model's own context") for note in nvidia["notes"]))

    def test_detect_cuda_toolkit_13_x64_and_12_bin_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp, patch("app.environment._run_probe", return_value=(1, "", "")):
            root = Path(tmp)
            tk13 = root / "CUDA" / "v13.5"
            (tk13 / "bin" / "x64").mkdir(parents=True)
            (tk13 / "bin" / "x64" / "cudart64_13.dll").write_bytes(b"")
            (tk13 / "bin" / "x64" / "cublas64_13.dll").write_bytes(b"")

            tk12 = root / "CUDA" / "v12.4"
            (tk12 / "bin").mkdir(parents=True)
            (tk12 / "bin" / "cudart64_12.dll").write_bytes(b"")

            env_patch = {
                "CUDA_PATH": str(tk13),
                "CUDA_PATH_V12_4": str(tk12),
                "CUDA_PATH_V13_5": str(tk13),
                "PATH": f"{tk13 / 'bin' / 'x64'};C:\\Windows\\System32",
            }
            with (
                patch.dict("os.environ", env_patch, clear=True),
                patch("app.environment_runtime.shutil.which", return_value=None),
            ):
                tk_res = detect_cuda_toolkit()
                self.assertEqual(tk_res["status"], "detected")
                self.assertEqual(tk_res["active"]["version"], "13.5")
                self.assertEqual(tk_res["active"]["major"], 13)
                self.assertEqual(tk_res["active"]["minor"], 5)
                self.assertTrue(tk_res["active"]["onPath"])
                self.assertEqual(tk_res["active"]["dllDirs"][0], str(tk13 / "bin" / "x64"))

                # Missing PATH entries are prepended cleanly by build_cuda_subprocess_env
                with patch.dict("os.environ", {"PATH": r"C:\Windows\System32"}, clear=True):
                    sub_env = build_cuda_subprocess_env(tk_res)
                self.assertIsNotNone(sub_env)
                assert sub_env is not None
                self.assertTrue(sub_env["PATH"].startswith(str(tk13 / "bin" / "x64")))

                # Legacy 12.4 layout with bin/cudart64_12.dll
                with patch.dict("os.environ", {"CUDA_PATH": str(tk12), "PATH": ""}, clear=True):
                    tk12_res = detect_cuda_toolkit()
                self.assertEqual(tk12_res["active"]["version"], "12.4")
                self.assertEqual(tk12_res["active"]["dllDirs"][0], str(tk12 / "bin"))
                self.assertFalse(tk12_res["active"]["onPath"])

            with (
                patch.dict("os.environ", {"PATH": "", "ProgramFiles": str(root / "NoSuchProgramFiles")}, clear=True),
                patch("app.environment_runtime.shutil.which", return_value=None),
            ):
                missing_res = detect_cuda_toolkit()
            self.assertEqual(missing_res["status"], "missing")
            self.assertIsNone(missing_res["active"])

    def test_llama_exe_prefixes_and_hf_cache_env_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llama_exe = root / "llama.exe"
            _write_synthetic_pe(llama_exe, 0x8664)

            self.assertEqual(llama_server_command_prefix(llama_exe), [str(llama_exe), "serve"])
            self.assertEqual(llama_download_command_prefix(llama_exe), [str(llama_exe), "download"])

            with patch.dict("os.environ", {"HF_HOME": str(root / "hf_home")}, clear=True):
                self.assertEqual(llama_hf_cache_dir(), root / "hf_home" / "hub")
            with patch.dict("os.environ", {"HF_HUB_CACHE": str(root / "hf_hub"), "HF_HOME": str(root / "hf_home")}, clear=True):
                self.assertEqual(llama_hf_cache_dir(), root / "hf_hub")
            with patch.dict("os.environ", {"LLAMA_CACHE": str(root / "llama_cache"), "HF_HUB_CACHE": str(root / "hf_hub")}, clear=True):
                self.assertEqual(llama_hf_cache_dir(), root / "llama_cache")
            with patch.dict("os.environ", {"USERPROFILE": str(root)}, clear=True):
                self.assertEqual(llama_hf_cache_dir(), root / ".cache" / "huggingface" / "hub")

    def test_arm64_llama_server_discovery_opencl_and_pe_validation(self) -> None:
        from app.environment import is_standalone_llama_server
        from app.environment_runtime import detect_llama_runtimes, inspect_llama_binary

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "WinGet" / "Packages" / "ggml.llamacpp_123"
            pkg.mkdir(parents=True)
            srv = pkg / "llama-server.exe"
            _write_synthetic_pe(srv, 0xAA64)
            # Combined WinGet build with Vulkan + OpenCL, without adreno-opencl-kernels.dll
            (pkg / "ggml-vulkan.dll").write_bytes(b"")
            (pkg / "ggml-opencl.dll").write_bytes(b"")

            self.assertTrue(is_standalone_llama_server(srv))
            self.assertEqual(llama_server_command_prefix(srv), [str(srv)])

            def fake_probe(cmd: list[str], **_kw: object) -> tuple[int, str, str]:
                if "--version" in cmd:
                    return 0, "version: b5000 (arm64)", ""
                if "--list-devices" in cmd:
                    return 0, "Available devices:\n  GPUOpenCL: Qualcomm(R) Adreno(TM) X1-85 GPU\n  Vulkan0: Qualcomm Adreno", ""
                return 1, "", ""

            with patch("app.environment._run_probe", side_effect=fake_probe):
                info = inspect_llama_binary(srv)
            self.assertEqual(info["arch"], "arm64")
            self.assertEqual(info["binaryKind"], "llama-server")
            self.assertEqual(info["kind"], "opencl")
            self.assertIn("opencl", info["backends"])
            self.assertTrue(info["openclDeviceVerified"])
            self.assertEqual(info["openclDevice"], "GPUOpenCL")
            self.assertEqual(info["serverArgs"], [])

            with (
                patch("app.environment_runtime._candidate_llama_paths", return_value=[srv]),
                patch("app.environment._run_probe", side_effect=fake_probe),
                patch("app.environment._probe_http_models", return_value=(False, [])),
            ):
                rt = detect_llama_runtimes(root, {"nativeArch": "arm64"}, [])
            self.assertEqual(rt["llama-opencl"]["status"], "detected")
            self.assertEqual(rt["llama-cpu"]["status"], "detected")
            self.assertEqual(rt["llama-cuda"]["status"], "incompatible")

            # Reject x64 binary on ARM64 host
            x64_srv = root / "x64" / "llama-server.exe"
            x64_srv.parent.mkdir(parents=True)
            _write_synthetic_pe(x64_srv, 0x8664)
            with (
                patch("app.environment_runtime._candidate_llama_paths", return_value=[x64_srv]),
                patch("app.environment._run_probe", return_value=(0, "CPU", "")),
                patch("app.environment._probe_http_models", return_value=(False, [])),
            ):
                rt_bad = detect_llama_runtimes(root, {"nativeArch": "arm64"}, [])
            self.assertEqual(rt_bad["llama-cpu"]["status"], "incompatible")

        install_ps1 = (Path(__file__).resolve().parents[2] / "install.ps1").read_text(encoding="utf-8")
        self.assertIn("winget install --id Qualcomm.GenieX.CLI --exact --source winget --architecture arm64 --scope user", install_ps1)
        self.assertIn("winget install --id ggml.llamacpp --exact --source winget --architecture arm64 --scope user", install_ps1)


if __name__ == "__main__":
    unittest.main()
