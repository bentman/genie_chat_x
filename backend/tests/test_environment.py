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

from app.environment import (
    build_cuda_subprocess_env,
    detect_cuda_toolkit,
    detect_environment,
    detect_os_and_arch,
    detect_python_and_venv,
    evaluate_nvidia_cuda_compatibility,
    inspect_llama_binary,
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


class PeAndArchTests(unittest.TestCase):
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
        ):
            info = detect_os_and_arch()
        self.assertEqual(info["nativeArch"], "arm64")
        self.assertEqual(info["processArch"], "x64")
        self.assertTrue(info["emulated"])
        self.assertIn("emulation", info["emulationDetail"].lower())


class NvidiaCudaCompatibilityTests(unittest.TestCase):
    def test_kepler_and_maxwell_incompatible_with_modern_cuda(self) -> None:
        kepler = {"name": "NVIDIA GeForce GTX 770", "computeCap": "3.0", "driverMaxCuda": "11.4", "driverVersion": "474.0"}
        res_k = evaluate_nvidia_cuda_compatibility(kepler, {"cudaMajor": 12, "cudaMinor": 4})
        self.assertEqual(res_k["status"], "incompatible")

        maxwell = {"name": "NVIDIA GeForce GTX 970", "computeCap": "5.2", "driverMaxCuda": "12.4", "driverVersion": "551.61"}
        res_m = evaluate_nvidia_cuda_compatibility(maxwell, {"cudaMajor": 12, "cudaMinor": 4})
        self.assertEqual(res_m["status"], "incompatible")

    def test_pascal_rejects_cuda13_accepts_cuda12_4(self) -> None:
        pascal = {"name": "NVIDIA GeForce GTX 1080", "computeCap": "6.1", "driverMaxCuda": "12.6", "driverVersion": "560.70"}
        bad = evaluate_nvidia_cuda_compatibility(pascal, {"cudaMajor": 13, "cudaMinor": 0})
        self.assertEqual(bad["status"], "incompatible")
        self.assertIn("12.4", bad["reason"])

        good = evaluate_nvidia_cuda_compatibility(pascal, {"cudaMajor": 12, "cudaMinor": 4})
        self.assertEqual(good["status"], "detected")

    def test_ampere_driver_mismatch_and_blackwell_cuda12_rejection(self) -> None:
        rtx4070 = {"name": "NVIDIA GeForce RTX 4070", "computeCap": "8.9", "driverMaxCuda": "12.2", "driverVersion": "535.98"}
        old_driver = evaluate_nvidia_cuda_compatibility(rtx4070, {"cudaMajor": 13, "cudaMinor": 0})
        self.assertEqual(old_driver["status"], "incompatible")

        rtx5080 = {"name": "NVIDIA GeForce RTX 5080", "computeCap": "12.0", "driverMaxCuda": "13.0", "driverVersion": "572.16"}
        too_old_bin = evaluate_nvidia_cuda_compatibility(rtx5080, {"cudaMajor": 12, "cudaMinor": 4})
        self.assertEqual(too_old_bin["status"], "incompatible")

        ok_bin = evaluate_nvidia_cuda_compatibility(rtx5080, {"cudaMajor": 12, "cudaMinor": 8})
        self.assertEqual(ok_bin["status"], "detected")


class VenvAndEnvironmentMatrixTests(unittest.TestCase):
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

    def test_incomplete_venv_directory_flagged_incompatible_not_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "backend" / ".venv").mkdir(parents=True)
            os_x64 = {"nativeArch": "x64", "processArch": "x64"}
            with patch("app.environment._discover_python_interpreters", return_value=[]):
                broken = detect_python_and_venv(repo, os_x64)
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

    def test_hybrid_nvidia_and_deferred_amd_intel_environment_reports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            cuda_dir = repo / "runtimes" / "llama-cuda"
            cuda_dir.mkdir(parents=True)
            _write_synthetic_pe(cuda_dir / "llama.exe", 0x8664)
            (cuda_dir / "cudart64_12.dll").write_bytes(b"")

            fake_gpus = [
                {
                    "index": 0,
                    "vendor": "nvidia",
                    "name": "NVIDIA GeForce RTX 4070 Laptop GPU",
                    "totalVramBytes": 8 * 1024**3,
                    "freeVramBytes": 7 * 1024**3,
                    "vramStatus": "detected",
                    "vramSource": "nvidia-smi",
                    "driverVersion": "560.70",
                    "computeCap": "8.9",
                    "driverMaxCuda": "12.6",
                },
                {
                    "vendor": "intel",
                    "name": "Intel(R) Iris(R) Xe Graphics",
                    "totalVramBytes": 2 * 1024**3,
                    "freeVramBytes": None,
                    "vramStatus": "detected",
                    "vramSource": "windows-registry",
                    "driverVersion": "31.0",
                    "computeCap": None,
                    "driverMaxCuda": None,
                },
            ]

            with (
                patch("app.environment.detect_os_and_arch", return_value={
                    "osName": "windows", "osLabel": "Windows 11", "osVersion": "10.0.26100",
                    "osMajor": 10, "osBuild": 26100, "nativeArch": "x64", "processArch": "x64",
                    "emulated": False, "emulationDetail": "",
                }),
                patch("app.environment.detect_cpu_info", return_value={
                    "name": "Intel Core i7", "logicalCores": 16, "physicalCores": 8, "avx2": True, "isQualcomm": False,
                }),
                patch("app.environment.get_memory_info", return_value={"totalBytes": 32 * 1024**3, "availBytes": 20 * 1024**3}),
                patch("app.environment.get_disk_info", return_value={"freeBytes": 200 * 1024**3, "totalBytes": 500 * 1024**3}),
                patch("app.environment.detect_gpus", return_value=fake_gpus),
                patch("app.environment.find_geniex_binary", return_value=None),
                patch("app.environment._probe_http_models", return_value=(False, [])),
                patch("app.environment.inspect_llama_binary", return_value={
                    "path": str(cuda_dir / "llama.exe"),
                    "arch": "x64",
                    "kind": "cuda",
                    "cudaMajor": 12,
                    "cudaMinor": 0,
                    "version": "b5000",
                    "devicesOutput": "CUDA0: RTX 4070",
                }),
                patch("app.environment._discover_python_interpreters", return_value=[]),
            ):
                rep = detect_environment(repo_root=repo)

            self.assertEqual(len(rep["gpus"]), 2)
            self.assertEqual(rep["runtimes"]["llama-cuda"]["status"], "detected")
            self.assertEqual(rep["runtimes"]["llama-vulkan"]["status"], "deferred")
            self.assertEqual(rep["recommendation"]["defaultRuntime"], "llama-cuda")
            self.assertEqual(rep["recommendation"]["recommendedContext"], 8192)

            # Non-NVIDIA AMD GPU host defaults to llama-cpu and reports Vulkan deferred.
            amd_only = [{
                "vendor": "amd",
                "name": "AMD Radeon RX 7800 XT",
                "totalVramBytes": 16 * 1024**3,
                "freeVramBytes": None,
                "vramStatus": "detected",
                "vramSource": "windows-registry",
                "driverVersion": "24.8",
                "computeCap": None,
                "driverMaxCuda": None,
            }]
            with (
                patch("app.environment.detect_os_and_arch", return_value={
                    "osName": "windows", "osLabel": "Windows 11", "osVersion": "10.0.26100",
                    "osMajor": 10, "osBuild": 26100, "nativeArch": "x64", "processArch": "x64",
                    "emulated": False, "emulationDetail": "",
                }),
                patch("app.environment.detect_cpu_info", return_value={
                    "name": "AMD Ryzen 7", "logicalCores": 16, "physicalCores": 8, "avx2": True, "isQualcomm": False,
                }),
                patch("app.environment.get_memory_info", return_value={"totalBytes": 32 * 1024**3, "availBytes": 24 * 1024**3}),
                patch("app.environment.get_disk_info", return_value={"freeBytes": 200 * 1024**3, "totalBytes": 500 * 1024**3}),
                patch("app.environment.detect_gpus", return_value=amd_only),
                patch("app.environment.find_geniex_binary", return_value=None),
                patch("app.environment._probe_http_models", return_value=(False, [])),
                patch("app.environment.inspect_llama_binary", return_value={
                    "path": str(cuda_dir / "llama.exe"),
                    "arch": "x64",
                    "kind": "cpu",
                    "cudaMajor": None,
                    "cudaMinor": None,
                    "version": "b5000",
                    "devicesOutput": "",
                }),
                patch("app.environment._discover_python_interpreters", return_value=[]),
            ):
                amd_rep = detect_environment(repo_root=repo)

            self.assertEqual(amd_rep["recommendation"]["defaultRuntime"], "llama-cpu")
            self.assertIn("deferred", amd_rep["runtimes"]["llama-vulkan"]["reason"].lower())

    def test_detect_cuda_toolkit_13_x64_and_12_bin_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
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
                patch("app.environment.shutil.which", return_value=None),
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
                patch("app.environment.shutil.which", return_value=None),
            ):
                missing_res = detect_cuda_toolkit()
            self.assertEqual(missing_res["status"], "missing")
            self.assertIsNone(missing_res["active"])

    def test_llama_exe_prefixes_hf_cache_and_cuda_device_probe(self) -> None:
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

            def fake_probe(cmd: list[str], **_kwargs: object) -> tuple[int, str, str]:
                if cmd[-1] == "--version":
                    return 0, "version: 1.1.1-dev (build 13004)\n", ""
                if cmd[-1] == "--list-devices":
                    return 0, "Available devices:\n  CUDA0: NVIDIA GeForce RTX 3060 (12287 MiB, 11255 MiB free)\n", ""
                return 1, "", ""

            with patch("app.environment._run_probe", side_effect=fake_probe):
                info = inspect_llama_binary(llama_exe)

            self.assertEqual(info["kind"], "cuda")
            self.assertEqual(info["serverArgs"], ["serve"])
            self.assertTrue(info["cudaDeviceVerified"])

            gpu = {
                "name": "NVIDIA GeForce RTX 3060",
                "computeCap": "8.6",
                "driverMaxCuda": "13.5",
                "driverVersion": "621.47",
            }
            compat = evaluate_nvidia_cuda_compatibility(gpu, info)
            self.assertEqual(compat["status"], "detected")
            self.assertIn("verified via cuda device probe", compat["reason"].lower())


if __name__ == "__main__":
    unittest.main()
