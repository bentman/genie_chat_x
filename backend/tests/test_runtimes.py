"""Portable unit and loopback mock-server tests for llama.exe adapter, HF Hub cache, and API routes."""

from __future__ import annotations

import io
import json
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock, patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.chat import ThinkTagStreamParser, compute_max_tokens, compute_prompt_char_budget
from app.api.models import ModelActionError, PullJobManager, estimate_llama_fit
from app.runtimes import (
    GenieXAdapter,
    GgufModelStore,
    LlamaCppAdapter,
    RuntimeConfigStore,
    inspect_hf_cache_entry,
    list_hf_cached_models,
    parse_llama_cache_list,
    read_gguf_metadata,
    suggest_replacement_model,
)
from app.server import create_http_server, create_services


def _build_synthetic_gguf(path: Path, arch: str = "llama", blocks: int = 32, kv_heads: int = 8, ctx: int = 8192) -> None:
    """Write a minimal valid GGUF v3 header containing architecture, block_count, head_count_kv, and context_length."""
    def _str_bytes(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    entries = [
        ("general.architecture", 8, _str_bytes(arch)),
        (f"{arch}.block_count", 4, struct.pack("<I", blocks)),
        (f"{arch}.attention.head_count_kv", 4, struct.pack("<I", kv_heads)),
        (f"{arch}.context_length", 4, struct.pack("<I", ctx)),
    ]
    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(entries)))
    for k, vtype, payload in entries:
        buf.extend(_str_bytes(k))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(payload)
    path.write_bytes(bytes(buf))


def _fake_x64_env(total_vram_gb: int = 12, free_vram_gb: int = 10) -> dict[str, object]:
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


class LlamaFitAndThinkParserTests(unittest.TestCase):
    def test_vram_kv_cache_and_partial_offload_tiers(self) -> None:
        # 4 GiB 7B Q4_K_M on 10 GiB free VRAM @ 8192 ctx -> full GPU comfortable
        comf = estimate_llama_fit(
            4_200_000_000,
            runtime_id="llama-cuda",
            avail_phys_bytes=20 * 1024**3,
            total_phys_bytes=32 * 1024**3,
            total_vram_bytes=12 * 1024**3,
            free_vram_bytes=10 * 1024**3,
            context_length=8192,
            model_name="Qwen/Qwen3-7B",
            quant="Q4_K_M",
        )
        self.assertEqual(comf["tier"], "comfortable")
        self.assertEqual(comf["offloadMode"], "full_gpu")
        self.assertEqual(comf["recommendedGpuLayers"], 99)

        # 11.5 GiB model on 8 GiB free VRAM with 20 GiB free RAM -> partial offload with clear slowdown note
        partial = estimate_llama_fit(
            11_500_000_000,
            runtime_id="llama-cuda",
            avail_phys_bytes=20 * 1024**3,
            total_phys_bytes=32 * 1024**3,
            total_vram_bytes=8 * 1024**3,
            free_vram_bytes=7 * 1024**3,
            context_length=4096,
            model_name="Qwen/Qwen3-14B",
            quant="Q5_K_M",
            layer_count=40,
        )
        self.assertEqual(partial["offloadMode"], "partial_offload")
        self.assertGreater(partial["recommendedGpuLayers"], 0)
        self.assertLess(partial["recommendedGpuLayers"], 40)
        self.assertIn("slower", str(partial["label"]).lower())

        # 35 GiB model on 8 GiB VRAM + 16 GiB RAM -> exceeds
        exceeds = estimate_llama_fit(
            35_000_000_000,
            runtime_id="llama-cuda",
            avail_phys_bytes=10 * 1024**3,
            total_phys_bytes=16 * 1024**3,
            total_vram_bytes=8 * 1024**3,
            free_vram_bytes=7 * 1024**3,
            context_length=4096,
            model_name="Meta/Llama-70B",
            quant="Q4_K_M",
        )
        self.assertEqual(exceeds["tier"], "exceeds")

        # CPU mode recommends 0 GPU layers
        cpu_fit = estimate_llama_fit(
            3_000_000_000,
            runtime_id="llama-cpu",
            avail_phys_bytes=16 * 1024**3,
            total_phys_bytes=32 * 1024**3,
            context_length=4096,
            model_name="Qwen/Qwen3-4B",
            quant="Q4_K_M",
        )
        self.assertEqual(cpu_fit["tier"], "comfortable")
        self.assertEqual(cpu_fit["recommendedGpuLayers"], 0)
        self.assertEqual(cpu_fit["offloadMode"], "cpu_only")

        # unsloth/Qwen3.5-9B-GGUF Q6_K (7.80 GiB incl. mmproj) fits 100% on 12 GiB RTX 3060 (10 GiB free, 8192 ctx)
        qwen35_fit = estimate_llama_fit(
            7_458_301_152 + 918_166_080,
            runtime_id="llama-cuda",
            avail_phys_bytes=32 * 1024**3,
            total_phys_bytes=64 * 1024**3,
            total_vram_bytes=12 * 1024**3,
            free_vram_bytes=10 * 1024**3,
            context_length=8192,
            model_name="unsloth/Qwen3.5-9B-GGUF",
            quant="Q6_K",
            architecture="qwen35",
            param_billions=8.95,
        )
        self.assertEqual(qwen35_fit["tier"], "comfortable")
        self.assertEqual(qwen35_fit["offloadMode"], "full_gpu")
        self.assertEqual(qwen35_fit["recommendedGpuLayers"], 99)
        self.assertLess(qwen35_fit["estimatedNeedBytes"], 9.1 * 1024**3)
        self.assertGreater(qwen35_fit["estimatedNeedBytes"], 8.4 * 1024**3)

        # Exact GGUF metadata + q8_0 KV quantization reduces KV estimate by ~47% vs FP16
        kv_fp16 = estimate_llama_fit(
            2_680_000_000,
            runtime_id="llama-cuda",
            avail_phys_bytes=16 * 1024**3,
            total_phys_bytes=32 * 1024**3,
            total_vram_bytes=12 * 1024**3,
            free_vram_bytes=10 * 1024**3,
            context_length=8192,
            model_name="openbmb/MiniCPM5-2B-GGUF",
            quant="Q8_0",
            layer_count=42,
            head_count_kv=2,
            head_dim_k=128,
            head_dim_v=128,
        )
        kv_q8 = estimate_llama_fit(
            2_680_000_000,
            runtime_id="llama-cuda",
            avail_phys_bytes=16 * 1024**3,
            total_phys_bytes=32 * 1024**3,
            total_vram_bytes=12 * 1024**3,
            free_vram_bytes=10 * 1024**3,
            context_length=8192,
            model_name="openbmb/MiniCPM5-2B-GGUF",
            quant="Q8_0",
            layer_count=42,
            head_count_kv=2,
            head_dim_k=128,
            head_dim_v=128,
            kv_type_k="q8_0",
            kv_type_v="q8_0",
        )
        self.assertLess(kv_q8["estimatedKvBytes"], int(kv_fp16["estimatedKvBytes"] * 0.56))

        # 4 GiB GTX 1650 SUPER: 2.50 GiB MiniCPM5-2B Q8_0 fits full GPU; 7.80 GiB Qwen3.5-9B Q6_K spills to partial
        gtx_small = estimate_llama_fit(
            2_680_000_000,
            runtime_id="llama-cuda",
            avail_phys_bytes=9 * 1024**3,
            total_phys_bytes=16 * 1024**3,
            total_vram_bytes=4 * 1024**3,
            free_vram_bytes=int(3.5 * 1024**3),
            context_length=4096,
            model_name="openbmb/MiniCPM5-2B-GGUF",
            quant="Q8_0",
            layer_count=42,
            head_count_kv=2,
            head_dim_k=128,
            head_dim_v=128,
        )
        self.assertEqual(gtx_small["offloadMode"], "full_gpu")
        gtx_large = estimate_llama_fit(
            7_458_301_152 + 918_166_080,
            runtime_id="llama-cuda",
            avail_phys_bytes=9 * 1024**3,
            total_phys_bytes=16 * 1024**3,
            total_vram_bytes=4 * 1024**3,
            free_vram_bytes=int(3.5 * 1024**3),
            context_length=4096,
            model_name="unsloth/Qwen3.5-9B-GGUF",
            quant="Q6_K",
            architecture="qwen35",
            param_billions=8.95,
        )
        self.assertEqual(gtx_large["offloadMode"], "partial_offload")

    def test_think_tag_stream_parser_handles_split_chunks(self) -> None:
        parser = ThinkTagStreamParser()
        chunks = ["<thi", "nk>step ", "1\nstep 2", "</th", "ink>\nFinal ", "answer."]
        reasons: list[str] = []
        contents: list[str] = []
        for ch in chunks:
            r, c = parser.feed(ch)
            if r:
                reasons.append(r)
            if c:
                contents.append(c)
        r_tail, c_tail = parser.flush()
        if r_tail:
            reasons.append(r_tail)
        if c_tail:
            contents.append(c_tail)

        self.assertEqual("".join(reasons), "step 1\nstep 2")
        self.assertEqual("".join(contents), "Final answer.")

    def test_algorithmic_max_tokens_and_context_headroom(self) -> None:
        short_msgs = [{"role": "user", "content": "hello"}]
        self.assertEqual(compute_max_tokens(context_tokens=4096, api_messages=short_msgs, enable_think=False), 1536)
        self.assertEqual(compute_max_tokens(context_tokens=4096, api_messages=short_msgs, enable_think=True), 2560)
        self.assertEqual(compute_max_tokens(context_tokens=8192, api_messages=short_msgs, enable_think=False), 3072)
        self.assertEqual(compute_max_tokens(context_tokens=8192, api_messages=short_msgs, enable_think=True), 4096)
        self.assertEqual(compute_max_tokens(context_tokens=16384, api_messages=short_msgs, enable_think=True), 6144)

        # Heavy prompt clamps max_tokens safely within context headroom
        heavy_msgs = [{"role": "user", "content": "x" * 24_000}]
        clamped = compute_max_tokens(context_tokens=8192, api_messages=heavy_msgs, enable_think=True)
        self.assertLess(clamped, 4096)
        self.assertGreaterEqual(clamped, 256)

        self.assertEqual(compute_prompt_char_budget(4096), 10_500)
        self.assertEqual(compute_prompt_char_budget(8192), 16_000)
        self.assertGreater(compute_prompt_char_budget(16384), 16_000)

    def test_geniex_adapter_context_vision_status_and_config(self) -> None:
        gx = GenieXAdapter(context_override=8192, keepalive_seconds=1200)
        with patch.object(
            gx,
            "list_installed_models",
            return_value=[
                {"name": "qualcomm/Qwen3-0.6B", "runtime": "qairt", "type": "llm", "precisions": ["W4A16"]},
                {"name": "unsloth/Qwen3.5-4B-GGUF", "runtime": "llama_cpp", "type": "vlm", "precisions": ["Q4_0"]},
            ],
        ):
            self.assertEqual(GenieXAdapter().effective_context_tokens(), 4096)
            self.assertEqual(gx.effective_context_tokens(model="qualcomm/Qwen3-0.6B:W4A16"), 4096)
            self.assertEqual(gx.effective_context_tokens(model="unsloth/Qwen3.5-4B-GGUF:Q4_0"), 8192)
            self.assertFalse(gx.supports_vision("qualcomm/Qwen3-0.6B:W4A16"))
            self.assertTrue(gx.supports_vision("unsloth/Qwen3.5-4B-GGUF:Q4_0"))
            req_qairt = gx.build_chat_request(
                model="qualcomm/Qwen3-0.6B:W4A16",
                api_messages=[{"role": "user", "content": "hi"}],
                enable_think=False,
                max_tokens=512,
                context_tokens=4096,
            )
            self.assertNotIn("nctx", req_qairt["payload"])
            self.assertEqual(req_qairt["payload"]["stream_options"], {"include_usage": True})
            req_gguf = gx.build_chat_request(
                model="unsloth/Qwen3.5-4B-GGUF:Q4_0",
                api_messages=[{"role": "user", "content": "hi"}],
                enable_think=False,
                max_tokens=512,
                context_tokens=8192,
            )
            self.assertEqual(req_gguf["payload"]["nctx"], 8192)

        with (
            patch.object(gx.manager, "get_status", return_value={"geniexInstalled": True, "serverRunning": True, "ownedByApp": True}),
            patch.object(
                gx.manager,
                "get_server_status",
                return_value={
                    "alive": True,
                    "keepalive_seconds": 1200,
                    "models": [{"id": "unsloth/Qwen3.5-4B-GGUF:Q4_0", "device": "HTP0", "state": "idle"}],
                },
            ),
        ):
            st = gx.get_status()
            self.assertEqual(st["loadedModel"], "unsloth/Qwen3.5-4B-GGUF:Q4_0")
            self.assertEqual(st["loadedDevice"], "HTP0")
            self.assertEqual(st["keepAliveSeconds"], 1200)

        with tempfile.TemporaryDirectory() as tmp_cfg:
            cfg_store = RuntimeConfigStore(Path(tmp_cfg) / "rt.json")
            updated = cfg_store.update({"keepAliveSeconds": 1800, "contextSize": 8192})
            self.assertEqual(updated["keepAliveSeconds"], 1800)
            self.assertEqual(updated["contextSize"], 8192)
            with self.assertRaises(ValueError):
                cfg_store.update({"keepAliveSeconds": 10})


class GgufStoreAndDownloadTests(unittest.TestCase):
    def test_hf_hub_cache_list_inspect_vision_and_variant_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "hf_cache"
            rev = "a" * 40
            vlm_repo = cache_dir / "models--unsloth--Qwen3.5-4B-GGUF"
            vlm_snap = vlm_repo / "snapshots" / rev
            vlm_snap.mkdir(parents=True)
            (vlm_repo / "refs").mkdir(parents=True)
            (vlm_repo / "refs" / "main").write_text(rev, encoding="utf-8")
            q8_file = vlm_snap / "Qwen3.5-4B-Q8_0.gguf"
            q4_file = vlm_snap / "Qwen3.5-4B-Q4_K_M.gguf"
            mmproj_file = vlm_snap / "mmproj-F16.gguf"
            _build_synthetic_gguf(q8_file, blocks=32, kv_heads=8, ctx=8192)
            _build_synthetic_gguf(q4_file, blocks=32, kv_heads=8, ctx=8192)
            mmproj_file.write_bytes(b"MMPROJ_DATA")

            txt_repo = cache_dir / "models--bartowski--Llama-3.2-3B-GGUF"
            txt_snap = txt_repo / "snapshots" / ("b" * 40)
            txt_snap.mkdir(parents=True)
            _build_synthetic_gguf(txt_snap / "Llama-3.2-3B-Q4_K_M.gguf")

            parsed = parse_llama_cache_list(
                "number of models in cache: 2\n  1. unsloth/Qwen3.5-4B-GGUF:Q8_0\n  2. unsloth/Qwen3.5-4B-GGUF:Q4_K_M\n"
            )
            self.assertEqual(parsed, ["unsloth/Qwen3.5-4B-GGUF:Q8_0", "unsloth/Qwen3.5-4B-GGUF:Q4_K_M"])

            listed = list_hf_cached_models(None, cache_dir=cache_dir)
            by_name = {m["name"]: m for m in listed}
            self.assertEqual(by_name["unsloth/Qwen3.5-4B-GGUF"]["type"], "vlm")
            self.assertEqual(by_name["bartowski/Llama-3.2-3B-GGUF"]["type"], "llm")
            self.assertEqual(
                set(by_name["unsloth/Qwen3.5-4B-GGUF"]["precisions"]),
                {"Q8_0", "Q4_K_M"},
            )

            entry = inspect_hf_cache_entry("unsloth/Qwen3.5-4B-GGUF:Q8_0", cache_dir=cache_dir)
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertEqual(entry["source"], "hf_cache")
            self.assertTrue(entry["mmprojPath"])

            store = GgufModelStore(catalog_path=root / "catalog.json")
            adapter = LlamaCppAdapter(mode="cuda", gguf_store=store, hf_cache_dir=cache_dir)
            adapter._supports_reasoning_flag = True
            adapter._supports_reasoning_budget = True
            looked_up = adapter._lookup_entry("unsloth/Qwen3.5-4B-GGUF:Q8_0")
            self.assertIsNotNone(looked_up)
            assert looked_up is not None
            self.assertEqual(looked_up["source"], "hf_cache")
            self.assertTrue(adapter.supports_vision("unsloth/Qwen3.5-4B-GGUF:Q8_0"))
            self.assertFalse(adapter.supports_vision("bartowski/Llama-3.2-3B-GGUF:Q4_K_M"))

            cmd_hf = adapter._build_launch_command(
                binary=r"C:\Apps\llama.exe",
                entry=entry,
                host="127.0.0.1",
                port=18182,
                ctx_len=8192,
                gpu_layers=99,
                threads=8,
                model="unsloth/Qwen3.5-4B-GGUF:Q8_0",
            )
            self.assertEqual(cmd_hf[:5], [r"C:\Apps\llama.exe", "serve", "-hf", "unsloth/Qwen3.5-4B-GGUF:Q8_0", "--offline"])
            self.assertIn("--reasoning-budget", cmd_hf)
            self.assertEqual(cmd_hf[cmd_hf.index("--reasoning-budget") + 1], "2048")

            # Removing bare name must fail without allow_whole_model
            with self.assertRaises(ModelActionError):
                adapter.remove_model("unsloth/Qwen3.5-4B-GGUF")

            # Removing one variant keeps sibling quant and projector intact
            res1 = adapter.remove_model("unsloth/Qwen3.5-4B-GGUF:Q8_0")
            self.assertTrue(res1["deletedFiles"])
            self.assertFalse(q8_file.exists())
            self.assertTrue(q4_file.is_file())
            self.assertTrue(mmproj_file.is_file())

            # Removing the final quant removes the whole repo directory from HF cache
            res2 = adapter.remove_model("unsloth/Qwen3.5-4B-GGUF:Q4_K_M")
            self.assertTrue(res2["deletedFiles"])
            self.assertFalse(vlm_repo.exists())

    def test_link_in_place_never_deletes_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            user_dir = root / "user_models"
            user_dir.mkdir()
            shard1 = user_dir / "demo-Q4_K_M-00001-of-00002.gguf"
            shard2 = user_dir / "demo-Q4_K_M-00002-of-00002.gguf"
            _build_synthetic_gguf(shard1, blocks=36, kv_heads=8, ctx=8192)
            shard2.write_bytes(b"GGUF_SHARD_2")

            meta = read_gguf_metadata(shard1)
            self.assertEqual(meta["architecture"], "llama")
            self.assertEqual(meta["blockCount"], 36)

            store = GgufModelStore(catalog_path=root / "catalog.json")
            adapter = LlamaCppAdapter(mode="cpu", gguf_store=store, hf_cache_dir=root / "empty_hf")
            linked = store.register_local(name="my-demo", local_path=str(shard1))
            self.assertFalse(linked["managed"])
            self.assertEqual(len(linked["files"]), 2)
            self.assertEqual(linked["id"], "local/my-demo:Q4_K_M")

            # Unlinking a linked model MUST preserve user files on disk
            res_unlink = adapter.remove_model("local/my-demo:Q4_K_M")
            self.assertFalse(res_unlink["deletedFiles"])
            self.assertTrue(shard1.is_file())
            self.assertTrue(shard2.is_file())

    def test_llama_download_hf_pull_job_success_and_gated_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "hf_cache"
            fake_bin = root / "llama.exe"
            fake_bin.write_bytes(b"")
            pulls = PullJobManager()

            class FakeProc:
                def __init__(self, output: bytes, rc: int) -> None:
                    self.stdout = io.BytesIO(output)
                    self._rc = rc

                def wait(self) -> int:
                    return self._rc

            captured_cmds: list[list[str]] = []
            captured_envs: list[dict[str, str] | None] = []

            def fake_popen(cmd: list[str], **kwargs: object) -> FakeProc:
                captured_cmds.append(cmd)
                captured_envs.append(kwargs.get("env"))  # type: ignore[arg-type]
                return FakeProc(b"downloading model 45%\ndownloading mmproj 100%\n", 0)

            cached_models = [
                {
                    "name": "unsloth/Qwen3.5-4B-GGUF",
                    "sizeBytes": 1234,
                    "runtime": "llama.cpp",
                    "type": "vlm",
                    "precisions": ["Q8_0"],
                    "variants": {"Q8_0": {"id": "unsloth/Qwen3.5-4B-GGUF:Q8_0"}},
                }
            ]

            with (
                patch.dict("os.environ", {"HF_TOKEN": "hf_test_secret"}, clear=False),
                patch("app.api.models.subprocess.Popen", side_effect=fake_popen),
                patch("app.runtimes.llamacpp_adapter.list_hf_cached_models", return_value=cached_models),
            ):
                job = pulls.start_llama_pull(
                    model="unsloth/Qwen3.5-4B-GGUF",
                    precision="Q8_0",
                    binary=str(fake_bin),
                    cache_dir=cache_dir,
                    use_cache_env=True,
                )
                for _ in range(40):
                    st = pulls.get_job(str(job["id"]))
                    if st and st["status"] != "running":
                        break
                    time.sleep(0.05)

            assert st is not None
            self.assertEqual(st["status"], "completed")
            self.assertEqual(captured_cmds[0], [str(fake_bin), "download", "-hf", "unsloth/Qwen3.5-4B-GGUF:Q8_0"])
            assert captured_envs[0] is not None
            self.assertEqual(captured_envs[0]["LLAMA_CACHE"], str(cache_dir.resolve()))
            self.assertEqual(captured_envs[0]["HF_TOKEN"], "hf_test_secret")

            def fake_gated_popen(cmd: list[str], **_kwargs: object) -> FakeProc:
                return FakeProc(b"HTTP 403 Forbidden gated model\n", 1)

            with patch("app.api.models.subprocess.Popen", side_effect=fake_gated_popen):
                bad_job = pulls.start_llama_pull(
                    model="meta-llama/Llama-3.2-3B-GGUF",
                    precision="Q4_K_M",
                    binary=str(fake_bin),
                )
                for _ in range(40):
                    st2 = pulls.get_job(str(bad_job["id"]))
                    if st2 and st2["status"] != "running":
                        break
                    time.sleep(0.05)

            assert st2 is not None
            self.assertEqual(st2["status"], "failed")
            self.assertIn("hf auth login", str(st2["error"]).lower())

    def test_read_gguf_metadata_skips_large_arrays_and_preserves_partial_fields(self) -> None:
        def _s(text: str) -> bytes:
            b = text.encode("utf-8")
            return struct.pack("<Q", len(b)) + b

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gguf_path = root / "with_arrays.gguf"
            float_arr = struct.pack("<IQ", 6, 3000) + (struct.pack("<f", 0.5) * 3000)
            str_elem = _s("tok")
            str_arr = struct.pack("<IQ", 8, 3000) + (str_elem * 3000)
            huge_template = _s("x" * 70_000)
            kv_items = [
                ("general.architecture", 8, _s("qwen35")),
                ("tokenizer.ggml.scores", 9, float_arr),
                ("tokenizer.ggml.tokens", 9, str_arr),
                ("tokenizer.chat_template", 8, huge_template),
                ("qwen35.block_count", 4, struct.pack("<I", 24)),
                ("qwen35.attention.head_count_kv", 4, struct.pack("<I", 4)),
                ("qwen35.context_length", 4, struct.pack("<I", 262144)),
            ]
            buf = bytearray(b"GGUF")
            buf.extend(struct.pack("<IQQ", 3, 0, len(kv_items)))
            for k, vtype, payload in kv_items:
                buf.extend(_s(k))
                buf.extend(struct.pack("<I", vtype))
                buf.extend(payload)
            gguf_path.write_bytes(bytes(buf))

            meta = read_gguf_metadata(gguf_path)
            self.assertEqual(meta["architecture"], "qwen35")
            self.assertEqual(meta["blockCount"], 24)
            self.assertEqual(meta["headCountKv"], 4)
            self.assertEqual(meta["contextLength"], 262144)

            partial_path = root / "partial.gguf"
            p_buf = bytearray(b"GGUF")
            p_buf.extend(struct.pack("<IQQ", 3, 0, 3))
            p_buf.extend(_s("general.architecture") + struct.pack("<I", 8) + _s("minicpm"))
            p_buf.extend(_s("minicpm.block_count") + struct.pack("<I", 4) + struct.pack("<I", 40))
            p_buf.extend(_s("truncated.key") + struct.pack("<I", 99))
            partial_path.write_bytes(bytes(p_buf))

            partial_meta = read_gguf_metadata(partial_path)
            self.assertEqual(partial_meta, {"architecture": "minicpm", "blockCount": 40})


class LlamaServerProxyAndSecurityTests(unittest.TestCase):
    def test_streaming_fallback_cancel_external_lifecycle_and_security(self) -> None:
        state = {
            "requests": [],
            "aborted": False,
        }

        class MockLlamaHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "external-qwen3-4b"}]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/props":
                    body = json.dumps({"default_generation_settings": {"n_ctx": 8192}}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                state["requests"].append(body)

                # Simulate an older external llama.exe server rejecting chat_template_kwargs on first attempt.
                if "chat_template_kwargs" in body:
                    err = json.dumps({"error": "Unsupported field chat_template_kwargs"}).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                prompt_text = body["messages"][-1]["content"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                if "SLOW_STREAM" in prompt_text:
                    try:
                        for idx in range(50):
                            chunk = {"choices": [{"delta": {"content": f"tok{idx} "}}]}
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        state["aborted"] = True
                    return

                if "ERROR_STREAM" in prompt_text:
                    err_ev = {"error": {"message": "Context limit exceeded", "code": 400}}
                    self.wfile.write(f"data: {json.dumps(err_ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    return

                events = [
                    {"choices": [{"delta": {"content": "<thi"}}]},
                    {"choices": [{"delta": {"content": "nk>plan</think>\nHello "}}]},
                    {"choices": [{"delta": {"content": "NVIDIA"}, "finish_reason": "stop"}]},
                    {
                        "choices": [],
                        "usage": {"completion_tokens": 12, "prompt_tokens": 20, "prompt_tokens_details": {"cached_tokens": 8}},
                        "timings": {"predicted_per_second": 55.4, "prompt_per_second": 420.0},
                    },
                ]
                for ev in events:
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        llama_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockLlamaHandler)
        threading.Thread(target=llama_srv.serve_forever, daemon=True).start()
        llama_url = f"http://127.0.0.1:{llama_srv.server_port}"

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            svc = create_services(
                port=0,
                conversations_path=root / "conv.json",
                search_config_path=root / "search.json",
                runtime_config_path=root / "rt.json",
                gguf_catalog_path=root / "gguf.json",
                model_profiles_path=root / "profiles.json",
                hf_cache_dir=root / "hf_cache",
                llama_base_url=llama_url,
                env_report=_fake_x64_env(),
                session_token="tok-rt-test",
            )
            server, svc = create_http_server(port=0, services=svc)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            app_url = f"http://127.0.0.1:{server.server_port}"
            headers = {"X-Session-Token": "tok-rt-test", "Content-Type": "application/json"}

            try:
                # 1. Verify status + external server surfaced without taking ownership
                req_st = urllib.request.Request(f"{app_url}/api/status", headers={"X-Session-Token": "tok-rt-test"})
                with urllib.request.urlopen(req_st) as resp:
                    st = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(st["activeRuntime"], "llama-cuda")
                self.assertTrue(st["externalServer"])
                self.assertTrue(st["showRuntimeSelector"])
                self.assertEqual(st["loadedModel"], "external-qwen3-4b")

                # 2. Verify AI Hub is blocked cleanly on non-GenieX runtime
                req_aihub = urllib.request.Request(f"{app_url}/api/models/aihub", headers={"X-Session-Token": "tok-rt-test"})
                with self.assertRaises(urllib.error.HTTPError) as ctx_ah:
                    urllib.request.urlopen(req_aihub)
                self.assertEqual(ctx_ah.exception.code, 400)

                # 3. Verify security enforcement on new endpoints
                with self.assertRaises(urllib.error.HTTPError) as ctx_unauth:
                    urllib.request.urlopen(f"{app_url}/api/environment")
                self.assertEqual(ctx_unauth.exception.code, 401)

                bad_origin = urllib.request.Request(
                    f"{app_url}/api/runtime/select",
                    data=json.dumps({"runtime": "llama-cpu"}).encode("utf-8"),
                    method="POST",
                    headers={**headers, "Origin": "https://attacker.example"},
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx_orig:
                    urllib.request.urlopen(bad_origin)
                self.assertEqual(ctx_orig.exception.code, 403)

                # 4. Verify chat SSE fallback retry + inline <think> parsing
                chat_req = urllib.request.Request(
                    f"{app_url}/api/chat",
                    data=json.dumps({"model": "external-qwen3-4b", "prompt": "hi", "enableThink": True}).encode("utf-8"),
                    method="POST",
                    headers=headers,
                )
                with urllib.request.urlopen(chat_req) as resp:
                    sse_body = resp.read().decode("utf-8")
                self.assertIn('"reasoning": "plan"', sse_body)
                self.assertIn('"content": "Hello "', sse_body)
                self.assertIn('"content": "NVIDIA"', sse_body)
                self.assertIn("event: stats", sse_body)
                self.assertIn('"decodeTokPerSec": 55.4', sse_body)
                self.assertIn("event: done", sse_body)
                self.assertEqual(len(state["requests"]), 2)
                self.assertIn("chat_template_kwargs", state["requests"][0])
                self.assertNotIn("chat_template_kwargs", state["requests"][1])
                self.assertEqual(state["requests"][0]["max_tokens"], 4096)
                self.assertEqual(svc.runtimes.get_active().effective_context_tokens(svc.environment), 8192)

                # 4b. Verify mid-stream error JSON event forwards as event: error without event: done
                err_req = urllib.request.Request(
                    f"{app_url}/api/chat",
                    data=json.dumps({"model": "external-qwen3-4b", "prompt": "ERROR_STREAM"}).encode("utf-8"),
                    method="POST",
                    headers=headers,
                )
                with urllib.request.urlopen(err_req) as resp:
                    err_sse = resp.read().decode("utf-8")
                self.assertIn("event: error", err_sse)
                self.assertIn("Context limit exceeded", err_sse)
                self.assertNotIn("event: done", err_sse)

                # 5. Verify Stop / client disconnect closes upstream stream promptly
                slow_req = urllib.request.Request(
                    f"{app_url}/api/chat",
                    data=json.dumps({"model": "external-qwen3-4b", "prompt": "SLOW_STREAM"}).encode("utf-8"),
                    method="POST",
                    headers=headers,
                )
                resp_slow = urllib.request.urlopen(slow_req)
                resp_slow.readline()
                resp_slow.close()
                time.sleep(0.25)
                self.assertTrue(state["aborted"])

                # 6. Verify external server is NOT killed on stop_owned / shutdown
                stop_req = urllib.request.Request(f"{app_url}/api/server/stop", data=b"{}", method="POST", headers=headers)
                with urllib.request.urlopen(stop_req) as resp:
                    self.assertEqual(resp.status, 200)
                with urllib.request.urlopen(f"{llama_url}/health") as resp:
                    self.assertEqual(resp.status, 200)

                # 7. Cross-runtime conversation continuity
                conv = svc.conversations.create_conversation(
                    title="Qualcomm Chat",
                    model="qualcomm/Qwen3-4B:W4A16",
                    runtime="geniex",
                )
                svc.conversations.save_messages(conv["id"], [{"role": "user", "content": "hello"}])
                conv_req = urllib.request.Request(
                    f"{app_url}/api/conversations/{conv['id']}",
                    headers={"X-Session-Token": "tok-rt-test"},
                )
                with urllib.request.urlopen(conv_req) as resp:
                    loaded_conv = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(loaded_conv["modelAvailableOnRuntime"])
                self.assertEqual(loaded_conv["suggestedReplacement"], "external-qwen3-4b")
                self.assertEqual(
                    suggest_replacement_model("qualcomm/Qwen3-4B:W4A16", ["Llama-3.2:Q4_K_M", "Qwen/Qwen3-4B-GGUF:Q4_K_M"]),
                    "Qwen/Qwen3-4B-GGUF:Q4_K_M",
                )

                # 8. Owned subprocess cleanup verification (mock sleeping child)
                adapter = LlamaCppAdapter(mode="cpu", gguf_store=svc.runtimes.gguf_store)
                dummy_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
                adapter._process = dummy_proc
                adapter.stop_owned()
                self.assertIsNotNone(dummy_proc.poll())

                # 9. Linked local GGUF launch command uses llama.exe serve -m
                adapter._supports_reasoning_flag = True
                cmd_unified = adapter._build_launch_command(
                    binary=r"C:\Apps\llama.exe",
                    entry={"entryPath": r"C:\Models\qwen.gguf", "mmprojPath": None},
                    host="127.0.0.1",
                    port=18182,
                    ctx_len=8192,
                    gpu_layers=99,
                    threads=8,
                    model="Qwen/Qwen3-4B:Q4_K_M",
                )
                self.assertEqual(cmd_unified[:3], [r"C:\Apps\llama.exe", "serve", "-m"])
                self.assertIn("--reasoning-format", cmd_unified)
            finally:
                server.shutdown()
                server.server_close()
                llama_srv.shutdown()
                llama_srv.server_close()

    def test_chat_rejects_image_on_text_only_model_before_prepare_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            svc = create_services(
                port=0,
                conversations_path=root / "conv.json",
                search_config_path=root / "search.json",
                runtime_config_path=root / "rt.json",
                gguf_catalog_path=root / "gguf.json",
                model_profiles_path=root / "profiles.json",
                hf_cache_dir=root / "hf_cache",
                env_report=_fake_x64_env(),
                session_token="tok-rt-test",
            )
            server, svc = create_http_server(port=0, services=svc)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            app_url = f"http://127.0.0.1:{server.server_port}"
            headers = {"X-Session-Token": "tok-rt-test", "Content-Type": "application/json"}
            active = svc.runtimes.get_active()
            try:
                with (
                    patch.object(active, "supports_vision", return_value=False),
                    patch.object(
                        active,
                        "prepare_model",
                        MagicMock(side_effect=AssertionError("prepare_model should not be called")),
                    ) as prep_mock,
                ):
                    req = urllib.request.Request(
                        f"{app_url}/api/chat",
                        data=json.dumps({
                            "model": "local/text-only:Q8_0",
                            "prompt": "Describe this image",
                            "attachments": [
                                {
                                    "kind": "image",
                                    "filename": "red.png",
                                    "dataUrl": "data:image/png;base64,AAAA",
                                }
                            ],
                        }).encode("utf-8"),
                        headers=headers,
                        method="POST",
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req)
                    self.assertEqual(ctx.exception.code, 400)
                    payload = json.loads(ctx.exception.read().decode("utf-8"))
                    self.assertIn("text-only", payload["error"].lower())
                    self.assertEqual(prep_mock.call_count, 0)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
