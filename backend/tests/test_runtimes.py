"""Portable unit and loopback mock-server tests for llama.exe adapter, HF Hub cache, and API routes."""

from __future__ import annotations

import hashlib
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

from app.api import chat, drafters
from app.api.geniex import GenieXManager
from app.api.model_jobs import PullJobManager
from app.api.chat import (
    _AGENTIC_SEARCH_SUFFIX,
    WEB_SEARCH_TOOL,
    ThinkTagStreamParser,
    ToolCallTextFilter,
    _compute_tool_search_char_budget,
    _format_tool_search_results,
    compute_max_tokens,
    compute_prompt_char_budget,
)
from app.api.model_catalog import _for_server_slots, largest_fitting_context, model_shape_from_config
from app.api.web_page import (
    PageFetchError,
    _GuardedRedirectHandler,
    _guarded_create_connection,
    check_url_allowed,
    extract_page_text,
)
from app.api.models import ModelActionError, estimate_llama_fit
from app.runtimes import (
    GenieXAdapter,
    GgufModelStore,
    LlamaCppAdapter,
    RuntimeConfigStore,
    RuntimeRegistry,
    inspect_hf_cache_entry,
    list_hf_cached_models,
    parse_llama_cache_list,
    read_gguf_metadata,
    remove_hf_cached_model,
    suggest_replacement_model,
)
from app.runtimes.geniex_adapter import GENIEX_SUPPORTED_SAMPLERS
from app.runtimes.llamacpp_store import is_drafter_file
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

        # 20 GiB MoE model on 12 GiB VRAM + 48 GiB free RAM -> MoE CPU-expert offload keeps context on GPU
        moe = estimate_llama_fit(
            20 * 1024**3,
            runtime_id="llama-cuda",
            avail_phys_bytes=48 * 1024**3,
            total_phys_bytes=64 * 1024**3,
            total_vram_bytes=12 * 1024**3,
            free_vram_bytes=11 * 1024**3,
            context_length=32768,
            model_name="unsloth/Qwen3.6-35B-A3B-GGUF",
            quant="UD-Q4_K_M",
            architecture="qwen35",
            is_moe=True,
        )
        self.assertEqual(moe["offloadMode"], "partial_offload")
        self.assertEqual(moe["recommendedContext"], 32768)
        self.assertIn("MoE experts", str(moe["label"]))

        # Layers that spill take their share of the conversation along, so a long one leaves layers on the GPU;
        # kept in system RAM instead, the conversation leaves the whole model on the GPU.
        def long_chat(**kw):  # noqa: ANN003, ANN202
            return estimate_llama_fit(
                5 * 1024**3, runtime_id="llama-cuda", avail_phys_bytes=40 * 1024**3, total_phys_bytes=64 * 1024**3,
                total_vram_bytes=12 * 1024**3, free_vram_bytes=11 * 1024**3, context_length=131072, layer_count=40,
                model_shape={"kvPerToken": 163840, "fixedKvBytes": 0, "vocabSize": 100352, "embeddingParams": 0, "isMoe": 0}, **kw)
        self.assertEqual(long_chat()["offloadMode"], "partial_offload")
        self.assertGreater(long_chat()["recommendedGpuLayers"], 10)
        in_ram = long_chat(kv_in_ram=True)
        self.assertEqual((in_ram["tier"], in_ram["offloadMode"]), ("comfortable", "full_gpu"))
        self.assertEqual(in_ram["memoryBreakdown"]["ramBytes"], in_ram["estimatedKvBytes"])
        # A close fit still says where the conversation is, and counts only what the GPU holds.
        close = long_chat(kv_in_ram=True, extra_vram_bytes=5 * 1024**3)
        self.assertEqual(close["tier"], "tight")
        self.assertIn("Close fit on GPU (~10.2 GiB), with 128K context in system RAM", close["label"])

        # Extra drafter VRAM + q8_0 KV scaling with model_shape
        shape = {"kvPerToken": 16384, "fixedKvBytes": 0, "vocabSize": 131072, "embeddingParams": 0, "isMoe": 0}
        f16_kv = estimate_llama_fit(
            6 * 1024**3,
            runtime_id="llama-cuda",
            avail_phys_bytes=20 * 1024**3,
            total_phys_bytes=32 * 1024**3,
            total_vram_bytes=12 * 1024**3,
            free_vram_bytes=11 * 1024**3,
            context_length=16384,
            model_shape=shape,
        )
        q8_with_draft = estimate_llama_fit(
            6 * 1024**3,
            runtime_id="llama-cuda",
            avail_phys_bytes=20 * 1024**3,
            total_phys_bytes=32 * 1024**3,
            total_vram_bytes=12 * 1024**3,
            free_vram_bytes=11 * 1024**3,
            context_length=16384,
            model_shape=shape,
            kv_type_k="q8_0",
            kv_type_v="q8_0",
            extra_vram_bytes=1024**3,
        )
        self.assertLess(int(q8_with_draft["estimatedKvBytes"]), int(f16_kv["estimatedKvBytes"]))
        self.assertGreater(int(q8_with_draft["estimatedNeedBytes"]), int(f16_kv["estimatedNeedBytes"]))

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
        # The gauge adds these shares up: each must be counted once, on every runtime and however well the model fits.
        for runtime, free_gpu, size in (
            ("llama-cpu", None, 5), ("geniex", None, 5), ("llama-opencl", None, 3), ("llama-opencl", None, 9),
            ("llama-cuda", 0, 5), ("llama-cuda", 10, 5), ("llama-cuda", 3, 5), ("llama-cuda", 3, 60),
        ):
            with self.subTest(runtime=runtime, free_gpu=free_gpu, size=size):
                fit = estimate_llama_fit(
                    size * 1024**3, runtime_id="llama-cpu" if runtime == "geniex" else runtime,
                    geniex_compute="npu" if runtime == "geniex" else None,
                    avail_phys_bytes=9 * 1024**3, total_phys_bytes=16 * 1024**3,
                    free_vram_bytes=free_gpu and free_gpu * 1024**3, context_length=32768,
                    model_name="Qwen/Qwen3-4B", extra_vram_bytes=256 * 1024**2,
                )
                shares = fit["memoryBreakdown"]
                self.assertEqual(
                    sum(shares[k] for k in ("modelVramBytes", "drafterVramBytes", "kvVramBytes", "ramBytes")),
                    fit["estimatedNeedBytes"],
                )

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
        self.assertGreater(qwen35_fit["estimatedNeedBytes"], 8.3 * 1024**3)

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

    def test_tool_call_text_filter_hides_raw_tool_calls(self) -> None:
        def run(chunks: list[str]) -> tuple[str, bool]:
            text_filter = ToolCallTextFilter()
            shown = "".join(text_filter.feed(c) for c in chunks) + text_filter.flush()
            return shown, text_filter.removed

        tagged = ["Answer [1].", " <tool", "_call>\n<function=web_search>q</function>\n</tool", "_call> Done."]
        self.assertEqual(run(tagged), ("Answer [1].  Done.", True))
        self.assertEqual(run(['{"name": "web_search", ', '"arguments": {"query": "x"}}']), ("", True))
        self.assertEqual(run(["<tool_call>\n{\"name\": \"open_url\""]), ("", True))
        self.assertEqual(run(["[1] says 42", "."]), ("[1] says 42.", False))
        self.assertEqual(run(['{"a": 1} is JSON, <b>ok</b>']), ('{"a": 1} is JSON, <b>ok</b>', False))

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
        # The reply may use all the room the prompt leaves; only a profile setting caps it.
        prompt_tokens = int((24 + 5) / 3.5)
        for ctx in (4096, 8192, 131072):
            self.assertEqual(compute_max_tokens(context_tokens=ctx, api_messages=short_msgs, enable_think=True), ctx - prompt_tokens - 128)
        self.assertEqual(compute_max_tokens(context_tokens=131072, api_messages=short_msgs, enable_think=False, max_tokens_override=2048), 2048)

        # Heavy prompt clamps max_tokens safely within context headroom
        heavy_msgs = [{"role": "user", "content": "x" * 24_000}]
        clamped = compute_max_tokens(context_tokens=8192, api_messages=heavy_msgs, enable_think=True)
        self.assertLess(clamped, 8192 - 6000)
        self.assertGreaterEqual(clamped, 256)

        # The prompt budget grows with the loaded context (about 3 characters a token, a quarter kept for the reply).
        self.assertEqual(compute_prompt_char_budget(4096), 10_500)
        self.assertEqual(compute_prompt_char_budget(8192), 16_000)
        self.assertEqual(compute_prompt_char_budget(98304), (98304 - 24576) * 3)
        self.assertEqual(compute_prompt_char_budget(262144), (262144 - 32768) * 3)

    def test_geniex_adapter_context_vision_status_and_config(self) -> None:
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        gx = GenieXAdapter(context_override=8192, keepalive_seconds=1200, hf_cache_dir=Path(cache.name))
        gx._supported_samplers_cache = GENIEX_SUPPORTED_SAMPLERS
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
                enable_think=True,
                max_tokens=512,
                context_tokens=4096,
                tools=[WEB_SEARCH_TOOL],
            )
            self.assertNotIn("nctx", req_qairt["payload"])
            self.assertTrue(req_qairt["payload"]["enable_think"])
            self.assertEqual(req_qairt["payload"]["tools"], [WEB_SEARCH_TOOL])
            self.assertEqual(req_qairt["fallbackPayload"]["tools"], [WEB_SEARCH_TOOL])
            self.assertEqual(req_qairt["payload"]["stream_options"], {"include_usage": True})
            req_gguf = gx.build_chat_request(
                model="unsloth/Qwen3.5-4B-GGUF:Q4_0",
                api_messages=[{"role": "user", "content": "hi"}],
                enable_think=False,
                max_tokens=512,
                context_tokens=8192,
                tools=[WEB_SEARCH_TOOL],
            )
            self.assertEqual(req_gguf["payload"]["nctx"], 8192)
            self.assertEqual(req_gguf["payload"]["tools"], [WEB_SEARCH_TOOL])
            self.assertFalse({"compute", "power_mode", "spec_type"} & set(req_gguf["payload"]))  # nothing chosen, nothing sent

            def request(profile: dict[str, object], *, model: str = "unsloth/Qwen3.5-4B-GGUF:Q4_0", content: object = "hi") -> dict[str, object]:
                messages = [{"role": "user", "content": content}]
                return gx.build_chat_request(model=model, api_messages=messages, enable_think=False, max_tokens=512, profile=profile)

            # Where to run and NPU power go with each request; AI Hub models only run on the NPU.
            chosen = {"geniex": {"compute": "gpu", "powerMode": "balanced"}}
            sent = request(chosen)
            for payload in (sent["payload"], sent["fallbackPayloads"][-1][0]):
                self.assertEqual((payload["compute"], payload["power_mode"]), ("gpu", "balanced"))
            aihub = "qualcomm/Qwen3-0.6B:W4A16"
            self.assertNotIn("compute", request(chosen, model=aihub)["payload"])
            self.assertIn("NPU only", " ".join(gx.prepare_model(aihub, profile=chosen)["disclosures"]))

            # A downloaded drafter is used only when chosen, sent by its path, and the retry leaves it out.
            repo, file = "magnitudedev/Qwen3.5-4B-DFlash-GGUF", "Qwen3.5-4B-DFlash-Q8_0.gguf"
            path = gx.hf_cache_dir / f"models--{repo.replace('/', '--')}" / "snapshots" / "a" / file
            path.parent.mkdir(parents=True)
            path.write_bytes(b"GGUF_DRAFT")
            self.assertNotIn("spec_type", request({})["payload"])
            with_drafter = {"llama": {"drafter": f"{repo}/{file}"}}
            sent = request(with_drafter)
            self.assertEqual(sent["payload"]["spec_type"], "draft-dflash")
            self.assertEqual((sent["payload"]["spec_draft_model"], sent["payload"]["spec_n_max"]), (str(path), 15))
            for payload, _ in sent["fallbackPayloads"]:
                self.assertNotIn("spec_type", payload)
            self.assertIn("without it", sent["fallbackPayloads"][0][1])
            for primary, retried in ((sent["payload"], True), (sent["fallbackPayloads"][0][0], False)):
                refusal = urllib.error.HTTPError("http://x", 500, "bad drafter", {}, io.BytesIO(b"{}"))  # type: ignore[arg-type]
                notes: list[str] = []
                with patch("app.api.chat._open_chat_upstream", side_effect=[refusal, "stream"]):
                    if retried:
                        self.assertEqual(chat._open_with_fallbacks("http://x", primary, sent["fallbackPayloads"], notes), "stream")
                        self.assertIn("drafter could not be used", notes[0])
                    else:
                        with self.assertRaises(chat.ChatProxyError):
                            chat._open_with_fallbacks("http://x", primary, sent["fallbackPayloads"], notes)
            self.assertEqual(request({"llama": {"drafter": "off"}})["payload"]["spec_type"], "")
            repeat = request({"llama": {"drafter": "ngram-simple"}})["payload"]
            self.assertEqual((repeat["spec_type"], "spec_draft_model" in repeat), ("ngram-simple", False))
            # GenieX refuses pictures while drafting.
            picture = request(with_drafter, content=[{"type": "image_url", "image_url": {"url": "data:"}}])
            self.assertEqual(picture["payload"]["spec_type"], "")
            self.assertIn("picture", " ".join(picture["disclosures"]))
            self.assertNotIn("spec_type", request({"llama": {"drafter": "ngram-simple"}}, model=aihub)["payload"])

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

        # Suggestions use the memory free before a model loaded: a new model replaces it.
        idle, loaded = {"totalBytes": 16, "availBytes": 9}, {"totalBytes": 16, "availBytes": 2}
        running = {"geniexInstalled": True, "serverRunning": True, "ownedByApp": True}
        with (
            patch.object(gx.manager, "get_status", side_effect=lambda: dict(running)),
            patch.object(gx.manager, "get_server_status") as server,
            patch("app.runtimes.geniex_adapter.get_memory_info") as memory,
        ):
            for models, free in (([], idle), ([{"id": "m:Q4_0"}], loaded)):
                server.return_value, memory.return_value = {"models": models}, free
                self.assertEqual(gx.memory_without_model(), idle)
            server.return_value = None  # busy, so not known to be idle
            self.assertEqual(gx.memory_without_model(), idle)
        cpu = LlamaCppAdapter(mode="cpu", gguf_store=MagicMock())
        with patch("app.runtimes.llamacpp_adapter.get_memory_info", return_value=loaded):
            for owned, expected in ((True, idle), (False, loaded)):
                with patch.object(cpu, "is_owned_running", return_value=owned):
                    self.assertEqual(cpu.memory_without_model({"memory": idle}), expected)

        with tempfile.TemporaryDirectory() as tmp_cfg:
            cfg_store = RuntimeConfigStore(Path(tmp_cfg) / "rt.json")
            updated = cfg_store.update({"keepAliveSeconds": 1800, "contextSize": 8192})
            self.assertEqual(updated["keepAliveSeconds"], 1800)
            self.assertEqual(cfg_store.update({"geniexOptions": "--load-mode mmap\n--no-repack"})["contextSize"], 8192)
            for refused in ("--host 0.0.0.0", "--origins *", "--https", "load-mode mmap"):
                with self.assertRaises(ValueError, msg=refused):
                    cfg_store.update({"geniexOptions": refused})
            manager = GenieXManager()
            started = {"geniexInstalled": True}
            with (
                patch("app.api.geniex.find_geniex_binary", return_value="geniex.exe"),
                patch.object(manager, "health_check", side_effect=[(False, None), (True, None)]),
                patch.object(manager, "get_status", return_value=started),
                patch("app.api.geniex.subprocess.Popen") as popen,
            ):
                manager.ensure_started(extra_options=cfg_store.get()["geniexOptions"])
            self.assertEqual(popen.call_args.args[0][-2:], ["--load-mode=mmap", "--no-repack=true"])
            self.assertEqual(updated["contextSize"], 8192)
            with self.assertRaises(ValueError):
                cfg_store.update({"keepAliveSeconds": 10})

    def test_runtime_registry_stop_all_owned_reports_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            registry = RuntimeRegistry(
                env_report={},
                config_store=RuntimeConfigStore(Path(tmp) / "runtime.json"),
            )
            bad = MagicMock()
            bad.runtime_id = "bad-runtime"
            bad.stop_owned.side_effect = OSError("stop failed")
            good = MagicMock()
            good.runtime_id = "good-runtime"
            good.stop_owned.return_value = {"stopped": True}
            registry.adapters = {"bad": bad, "good": good}

            failures = registry.stop_all_owned()

            self.assertEqual(failures, ["bad-runtime: stop failed"])
            bad.stop_owned.assert_called_once_with()
            good.stop_owned.assert_called_once_with()

    def test_arm64_opencl_adapter_command_memory_and_registry(self) -> None:
        from app.api.model_catalog import estimate_llama_fit, recommended_precision
        from app.api.model_jobs import PullJobManager

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            srv = root / "llama-server.exe"
            srv.write_bytes(b"MZ")
            gguf = root / "model.gguf"
            gguf.write_bytes(b"GGUF")

            store = GgufModelStore(catalog_path=root / "gguf.json")
            adapter = LlamaCppAdapter(mode="opencl", gguf_store=store, binary_path=str(srv))
            entry = {"name": "test-model", "precision": "Q4_0", "entryPath": str(gguf), "sizeBytes": 4 * 1024**3}

            # 16 GB shared memory fit: breaks out shared GPU model/KV without double counting (ramBytes == 0, unifiedMemory == True)
            fit_16g = estimate_llama_fit(
                4 * 1024**3,
                runtime_id="llama-opencl",
                avail_phys_bytes=12 * 1024**3,
                total_phys_bytes=16 * 1024**3,
                total_vram_bytes=8 * 1024**3,
                context_length=8192,
            )
            self.assertEqual(fit_16g["tier"], "comfortable")
            self.assertEqual(fit_16g["offloadMode"], "full_gpu")
            self.assertTrue(fit_16g["memoryBreakdown"]["unifiedMemory"])
            self.assertGreater(fit_16g["memoryBreakdown"]["modelVramBytes"], 0)
            self.assertGreater(fit_16g["memoryBreakdown"]["kvVramBytes"], 0)
            self.assertEqual(fit_16g["memoryBreakdown"]["ramBytes"], 0)
            self.assertEqual(
                fit_16g["memoryBreakdown"]["vramBytes"] + fit_16g["memoryBreakdown"]["ramBytes"],
                fit_16g["estimatedNeedBytes"],
            )

            # The Adreno may use half of system RAM less 1 GiB, however much is free. Measured on a 15.6 GiB Snapdragon X:
            # Granite 4.2 3B (2030 MiB, 80 KiB per token) fails at 64K, Ministral 3 3B (2360 MiB, 104 KiB) loads at 32K.
            def on_adreno(size_mib: int, kv_kib: int, layers: int, profile: dict) -> tuple:
                model = dict(entry, sizeBytes=size_mib * 1024**2, ggufMeta={
                    "architecture": "llama", "blockCount": layers, "contextLength": 131072,
                    "headCountKv": kv_kib * 1024 // (layers * 4 * 64), "headDimK": 64})
                env = {"memory": {"availBytes": int(9.8 * 1024**3), "totalBytes": int(15.6 * 1024**3)}, "gpus": []}
                return adapter._compute_launch_params(model, env, profile=profile)[:2]
            self.assertEqual(on_adreno(2030, 80, 40, {}), (49152, "all"))
            self.assertEqual(on_adreno(2360, 104, 26, {}), (32768, "all"))
            self.assertEqual(on_adreno(4822, 160, 40, {}), (8192, "all"))
            # The drafter's memory comes out of the same half.
            with_drafter = adapter._compute_launch_params(
                dict(entry, sizeBytes=2030 * 1024**2, ggufMeta={"architecture": "llama", "blockCount": 40, "contextLength": 131072,
                                                                "headCountKv": 8, "headDimK": 64}),
                {"memory": {"availBytes": int(9.8 * 1024**3), "totalBytes": int(15.6 * 1024**3)}, "gpus": []}, drafter_bytes=1536 * 1024**2)
            self.assertLess(with_drafter[0], 49152)
            # A longer context the user asked for moves layers to the CPU instead of failing to load.
            context, layers = on_adreno(2030, 80, 40, {"contextSize": 65536})
            self.assertEqual(context, 65536)
            self.assertIn(layers, range(20, 40))

            # Prefer Q4_0 for Adreno OpenCL performance, then Q4_K_M
            variants = [
                {"precision": "Q4_K_M", "modelBytes": 4_500_000_000, "memoryFit": {"tier": "comfortable"}},
                {"precision": "Q4_0", "modelBytes": 4_000_000_000, "memoryFit": {"tier": "comfortable"}},
            ]
            self.assertEqual(recommended_precision(variants, runtime_id="llama-opencl", gpu_total_bytes=None), "Q4_0")

            # Command construction: standalone llama-server.exe uses --device GPUOpenCL --n-gpu-layers all, never 'serve'
            with patch.object(adapter, "_probe_cli_flags"):
                cmd, _, _ = adapter._build_launch_command(
                    binary=str(srv),
                    entry=entry,
                    host="127.0.0.1",
                    port=18182,
                    ctx_len=8192,
                    gpu_layers="all",
                    threads=8,
                    model="test-model:Q4_0",
                    opencl_device="GPUOpenCL",
                )
            self.assertEqual(cmd[0], str(srv))
            self.assertNotIn("serve", cmd)
            self.assertIn("--device", cmd)
            self.assertEqual(cmd[cmd.index("--device") + 1], "GPUOpenCL")
            self.assertEqual(cmd[cmd.index("--n-gpu-layers") + 1], "all")

            # CPU fallback when shared memory is insufficient
            env_low = {"memory": {"availBytes": 1 * 1024**3, "totalBytes": 16 * 1024**3}, "gpus": []}
            _, ngl_low, _, disc_low = adapter._compute_launch_params(entry, env_low, profile={})
            self.assertEqual(ngl_low, 0)
            self.assertTrue(any("falling back to CPU" in d for d in disc_low))

            # Startup log verification
            adapter._stderr_tail.extend(["ggml_opencl: selected platform: Qualcomm", "llm_load_tensors: offloaded 29/29 layers to GPU"])
            adapter._verify_startup_logs(requested_opencl=True)
            self.assertEqual(adapter._loaded_device_detail, "OpenCL (29/29 layers)")

            # Registry parallel switching on ARM64 stops previous owned server
            arm_env = {
                "os": {"nativeArch": "arm64"},
                "runtimes": {
                    "geniex": {"status": "detected", "reason": "ok", "runtimeKind": "geniex", "backend": "npu"},
                    "llama-opencl": {"status": "detected", "reason": "ok", "runtimeKind": "llama-server", "backend": "opencl"},
                    "llama-cpu": {"status": "detected", "reason": "ok", "runtimeKind": "llama-server", "backend": "cpu"},
                    "llama-cuda": {"status": "incompatible", "reason": "arm64"},
                },
                "recommendation": {"defaultRuntime": "geniex"},
            }
            reg = RuntimeRegistry(env_report=arm_env, config_store=RuntimeConfigStore(root / "rt.json"), gguf_store=store)
            self.assertEqual(reg.get_active().runtime_id, "geniex")
            avail_ids = [r["id"] for r in reg.available_runtimes()]
            self.assertEqual(avail_ids, ["geniex", "llama-opencl", "llama-cpu"])
            with patch.object(reg.adapters["geniex"], "stop_owned") as stop_gx:
                reg.select("llama-opencl")
            stop_gx.assert_called_once_with()
            self.assertEqual(reg.get_active().runtime_id, "llama-opencl")

            # Python HF downloader (no llama download subprocess)
            pulls = PullJobManager()
            with patch("app.api.model_jobs.threading.Thread") as th:
                job = pulls.start_hf_download(model="unsloth/Qwen3.5-2B-GGUF", precision="Q4_0", cache_dir=root / "hf")
            self.assertEqual(job["status"], "running")
            th.assert_called_once()

    def test_filters_non_chat_models_by_type_and_architecture(self) -> None:
        from app.runtimes.llamacpp_store import is_chat_compatible_gguf_meta

        self.assertTrue(is_chat_compatible_gguf_meta({"architecture": "qwen35"}))
        self.assertTrue(is_chat_compatible_gguf_meta({"architecture": "llama", "generalType": "model"}))
        self.assertFalse(is_chat_compatible_gguf_meta({"architecture": "bert", "poolingType": 1}))
        self.assertFalse(is_chat_compatible_gguf_meta({"architecture": "qwen2", "poolingType": 2}))
        self.assertFalse(is_chat_compatible_gguf_meta({"architecture": "whisper"}))
        self.assertFalse(is_chat_compatible_gguf_meta({"architecture": "llama", "generalType": "embedding"}))

        gx = GenieXAdapter()
        sample = [
            {"name": "unsloth/Qwen3.5-2B-GGUF", "type": "llm", "precisions": ["Q4_K_M"]},
            {"name": "qualcomm/Qwen2-VL", "type": "vlm", "precisions": ["W4A16"]},
            {"name": "qualcomm/Whisper-Base", "type": "asr", "precisions": ["W8A16"]},
            {"name": "qualcomm/Kokoro-TTS", "type": "tts", "precisions": ["FP16"]},
            {"name": "unsloth/bge-small-en-v1.5-GGUF", "type": "embedding", "precisions": ["F16"]},
        ]
        with (
            patch("app.runtimes.geniex_adapter.find_geniex_binary", return_value="geniex.exe"),
            patch("app.runtimes.geniex_adapter.geniex_list_installed_models", return_value=sample),
        ):
            filtered = gx.list_installed_models()
        self.assertEqual([m["name"] for m in filtered], ["unsloth/Qwen3.5-2B-GGUF", "qualcomm/Qwen2-VL"])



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
            # MTP draft heads sit beside the weights but are not chat models or extra shards.
            (vlm_snap / "MTP").mkdir()
            _build_synthetic_gguf(vlm_snap / "MTP" / "mtp-Qwen3.5-4B-Q8_0.gguf")
            _build_synthetic_gguf(vlm_snap / "mtp-Qwen3.5-4B.gguf")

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
            self.assertEqual(entry["entryPath"], str(q8_file))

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

            cmd_hf, preset_hf, _ = adapter._build_launch_command(
                binary=r"C:\Apps\llama.exe",
                entry=entry,
                host="127.0.0.1",
                port=18182,
                ctx_len=8192,
                gpu_layers=99,
                threads=8,
                model="unsloth/Qwen3.5-4B-GGUF:Q8_0",
            )
            self.assertEqual(cmd_hf[:2], [r"C:\Apps\llama.exe", "serve"])
            self.assertIn("--models-preset", cmd_hf)
            self.assertIn("--offline", cmd_hf)
            self.assertIn("[genie-chat-x]\nhf-repo = unsloth/Qwen3.5-4B-GGUF:Q8_0\nctx-size = 8192\n", preset_hf)

            moe = {"sizeBytes": 20 * 1024**3, "ggufMeta": {"expertCount": 256}}
            gpu = {"gpus": [{"vendor": "nvidia", "totalVramBytes": 12 * 1024**3}]}
            adapter._supports_moe_cache_fit = True
            self.assertTrue(adapter._needs_moe_cache_fit("llama.exe", moe, gpu, None))
            self.assertFalse(adapter._needs_moe_cache_fit("llama.exe", moe, gpu, None, moe_mode="gpu"))
            self.assertFalse(adapter._needs_moe_cache_fit("llama.exe", moe, gpu, None, moe_mode="cpu_experts"))
            self.assertFalse(adapter._needs_moe_cache_fit("llama.exe", moe, gpu, 20))
            self.assertFalse(adapter._needs_moe_cache_fit("llama.exe", {**moe, "sizeBytes": 4 * 1024**3}, gpu, None))

            # Explicit cpu_experts mode emits cpu-moe and computed moe-cache-mib without moe-cache-fit.
            _, preset_moe, _ = adapter._build_launch_command(
                binary=r"C:\Apps\llama.exe", entry=entry, host="127.0.0.1", port=18182, ctx_len=8192,
                gpu_layers=None, threads=8, model="unsloth/Qwen3.5-4B-GGUF:Q8_0",
                profile={"llama": {"moeMode": "cpu_experts"}},
                moe_cache_mib=1536,
            )
            self.assertIn("\ncpu-moe = true\n", preset_moe)
            self.assertIn("\nmoe-cache-mib = 1536\n", preset_moe)
            self.assertNotIn("moe-cache-fit", preset_moe)

            # Explicit nCpuMoe keeps cpu-moe and moe-cache-fit out of the preset.
            _, preset_ncpu, _ = adapter._build_launch_command(
                binary=r"C:\Apps\llama.exe", entry=entry, host="127.0.0.1", port=18182, ctx_len=8192,
                gpu_layers=None, threads=8, model="unsloth/Qwen3.5-4B-GGUF:Q8_0",
                profile={"llama": {"moeMode": "cpu_experts", "nCpuMoe": 12}},
                moe_cache_mib=1024,
            )
            self.assertIn("\nn-cpu-moe = 12\n", preset_ncpu)
            self.assertIn("\nmoe-cache-mib = 1024\n", preset_ncpu)
            self.assertNotIn("cpu-moe = true", preset_ncpu)
            self.assertNotIn("moe-cache-fit", preset_ncpu)

            # A checked third-party drafter is available only by explicit choice.
            checked_repo = "magnitudedev/Qwen3.5-4B-DFlash-GGUF"
            checked_dir = cache_dir / f"models--{checked_repo.replace('/', '--')}"
            (checked_dir / "snapshots" / "a").mkdir(parents=True)
            (checked_dir / "snapshots" / "a" / "Qwen3.5-4B-DFlash-Q8_0.gguf").write_bytes(b"GGUF_DRAFT")
            checked_id = f"{checked_repo}/Qwen3.5-4B-DFlash-Q8_0.gguf"
            own, _ = drafters.selected(entry, cache_dir, None)
            self.assertEqual(own["source"], "model")
            self.assertEqual([d["source"] for d in drafters.known(entry, cache_dir)], ["model", "reviewed"])
            self.assertFalse(next(d for d in drafters.known(entry, cache_dir) if d["id"] == checked_id)["automatic"])
            self.assertFalse(drafters.known({"name": "other/Qwen3.5-4B-GGUF"}, cache_dir))
            drafter, note = drafters.selected(entry, cache_dir, checked_id)
            self.assertEqual((drafter["source"], note), ("reviewed", None))
            self.assertEqual(drafters.selected(entry, cache_dir, "off"), (None, None))
            # A downloaded file with a matching name alone is neither offered nor loaded.
            named_dir = cache_dir / "models--org--MiniCPM5-2B-DSpark-GGUF" / "snapshots" / "a"
            named_dir.mkdir(parents=True)
            _build_synthetic_gguf(named_dir / "minicpm5-2b-dspark-Q4_0.gguf", arch="dspark")
            for name in ("openbmb/MiniCPM5-2B-GGUF", "openbmb/MiniCPM5-2B-Base-GGUF", "openbmb/MiniCPM5-GGUF"):
                self.assertFalse(drafters.known({"name": name}, cache_dir))
                self.assertEqual(drafters.selected({"name": name}, cache_dir, None), (None, None))
            self.assertIn("not downloaded", drafters.selected(entry, cache_dir, "org/x/x-mtp-Q8_0.gguf")[1])

            def fake_hf(url: str, timeout: float = 10.0) -> object:
                if "filter=" in url:
                    return [{"id": "org/Qwen3.5-4B-MTP-GGUF", "tags": ["base_model:drafter:Qwen/Qwen3.5-4B"]},
                            {"id": "org/other-MTP-GGUF", "tags": ["base_model:drafter:Qwen/Qwen3.5-4B-Base"]}]
                if "MTP" in url:
                    return {"siblings": [{"rfilename": "mtp-Qwen3.5-4B-Q8_0.gguf", "size": 5}]}
                return {"siblings": [], "cardData": {"base_model": "Qwen/Qwen3.5-4B"}}

            with patch("app.api.drafters._hf_get_json", side_effect=fake_hf):
                found = drafters.search(entry, cache_dir)
                self.assertFalse(drafters.search(dict(entry, name="org/Qwen3.5-4B-Finetune-GGUF"), cache_dir))
                self.assertFalse(drafters._published_for("Qwen/Qwen3.5-4B-GGUF", {}))
                self.assertFalse(drafters._published_for("org/Qwen3.5-4B-GGUF", {"cardData": {
                    "base_model": "Qwen/Qwen3.5-4B", "base_model_relation": "finetune",
                }}))
            self.assertFalse(any(d["automatic"] for d in found if d["source"] != "model"))
            self.assertEqual([(d["source"], d["installed"]) for d in found], [("model", True), ("reviewed", True), ("declared", False)])

            _, preset_draft, _ = adapter._build_launch_command(
                binary=r"C:\Apps\llama.exe", entry=entry, host="127.0.0.1", port=18182, ctx_len=0,
                gpu_layers=None, threads=8, model="unsloth/Qwen3.5-4B-GGUF:Q8_0",
                moe_cache_fit=True, drafter=drafter, gpu_total_bytes=12 * 1024**3,
            )
            for line in ("spec-type = draft-dflash", "spec-draft-n-max = 15", "fit-ctx = 8192", "cpu-moe = true", "moe-cache-mib = 3071"):
                self.assertIn(f"\n{line}\n", preset_draft)
            self.assertNotIn("moe-cache-fit", preset_draft)

            # On a card under 8 GB llama is told to keep an eighth free instead of its default 1 GiB.
            for total, line in ((4, "fit-target = 512"), (12, None)):
                _, preset_small, _ = adapter._build_launch_command(
                    binary=r"C:\Apps\llama.exe", entry=entry, host="127.0.0.1", port=18182, ctx_len=0,
                    gpu_layers=None, threads=8, model="unsloth/Qwen3.5-4B-GGUF:Q8_0", gpu_total_bytes=total * 1024**3,
                )
                self.assertEqual("fit-target" in preset_small, bool(line))
                self.assertIn(line or "threads = 8", preset_small)

            # Drafter memory is set aside only for a llama.cpp that does not count it itself.
            for version, reserved in (("version: 1.2.0-dev (build 13608, commit abc)", False), ("version: 1.2.0-dev (build 13607, commit abc)", True), ("", True)):
                adapter._fits_drafter = None
                with patch(
                    "app.runtimes.llamacpp_adapter.subprocess.run",
                    return_value=subprocess.CompletedProcess([], 0, stdout=version, stderr=""),
                ):
                    _, preset_fit, _ = adapter._build_launch_command(
                        binary=r"C:\Apps\llama.exe", entry=entry, host="127.0.0.1", port=18182, ctx_len=0,
                        gpu_layers=None, threads=8, model="unsloth/Qwen3.5-4B-GGUF:Q8_0", drafter=drafter,
                    )
                self.assertEqual("\nfit-target = " in preset_fit, reserved, version)
                # The same builds size a big mixture-of-experts model beside its drafter themselves.
                _, preset_moe_fit, _ = adapter._build_launch_command(
                    binary=r"C:\Apps\llama.exe", entry=entry, host="127.0.0.1", port=18182, ctx_len=0,
                    gpu_layers=None, threads=8, model="unsloth/Qwen3.5-4B-GGUF:Q8_0", moe_cache_fit=True,
                    drafter=drafter, gpu_total_bytes=12 * 1024**3,
                )
                self.assertEqual("moe-cache-fit = true" in preset_moe_fit, not reserved, version)
                self.assertEqual("cpu-moe = true" in preset_moe_fit, reserved, version)
                # llama only sizes the expert cache around a context that can fit, so it is given one.
                self.assertEqual("\nctx-size = 8192\n" in preset_moe_fit, not reserved, version)

            # A split mixture-of-experts model gets the context llama picks for it, up to 128K.
            weights = Path(tmp) / "moe.gguf"
            weights.write_bytes(b"x")
            split_entry = {**entry, "entryPath": str(weights), "ggufMeta": {"contextLength": 262_144}}
            for printed, expected in (("-c 262144 -ngl -1", 131_072), ("-c 96256 -ngl -1", 96_256), ("", 32_768)):
                with patch("app.runtimes.llamacpp_adapter.subprocess.run",
                           return_value=subprocess.CompletedProcess([], 0, stdout=printed, stderr="")) as run:
                    picked = adapter._moe_split_context(r"C:\Apps\llama.exe", split_entry, {"kvCacheTypeK": "q8_0"}, 1024, None)
                self.assertEqual(picked, expected)
                self.assertIn("--cache-type-k", run.call_args.args[0])

            _, preset_draft_measured, _ = adapter._build_launch_command(
                binary=r"C:\Apps\llama.exe", entry=entry, host="127.0.0.1", port=18182, ctx_len=0,
                gpu_layers=None, threads=8, model="unsloth/Qwen3.5-4B-GGUF:Q8_0",
                moe_cache_fit=True, drafter=drafter, gpu_total_bytes=12 * 1024**3, moe_cache_mib=1792,
            )
            self.assertIn("\ncpu-moe = true\n", preset_draft_measured)
            self.assertIn("\nmoe-cache-mib = 1792\n", preset_draft_measured)
            self.assertNotIn("moe-cache-fit", preset_draft_measured)

            with patch.object(adapter, "_fitted_gpu_bytes", return_value=(4 * 1024**3, 12 * 1024**3)):
                sized = adapter._resolve_moe_cache_mib(
                    r"C:\Apps\llama.exe", entry, None,
                    ctx_len=8192, gpu_total_bytes=12 * 1024**3, drafter=drafter, explicit_moe=True,
                )
            self.assertGreater(sized or 0, 1024)
            self.assertLess(sized or 0, 4096)

            # Tight VRAM + drafter lowers fit-ctx instead of forcing 32K layer offload.
            tight_env = {
                "memory": {"availBytes": 32 * 1024**3, "totalBytes": 64 * 1024**3},
                "gpus": [{"vendor": "nvidia", "totalVramBytes": 8 * 1024**3, "freeVramBytes": 7 * 1024**3}],
            }
            tight_entry = {**entry, "sizeBytes": int(5.2 * 1024**3), "ggufMeta": {"contextLength": 65536, "blockCount": 32, "architecture": "qwen35", "headCountKv": 4, "headDimK": 256, "headDimV": 256}}
            fitted = adapter._drafter_fit_ctx(tight_entry, tight_env, None, drafter)
            self.assertLess(fitted, 32768)

            # Free memory is read again before a load, once the model that just stopped has released its own.
            gib = 1024**3
            readings = [([{"index": 0, "freeVramBytes": free * gib}], None) for free in (2, 8, 11, 11)]
            live_env = {"memory": {"availBytes": gib, "totalBytes": 64 * gib}, "gpus": [{"index": 0, "vendor": "nvidia", "freeVramBytes": gib}]}
            with (
                patch("app.runtimes.llamacpp_adapter._probe_nvidia_smi", side_effect=readings),
                patch("app.runtimes.llamacpp_adapter.get_memory_info", return_value={"availBytes": 40 * gib, "totalBytes": 64 * gib}),
                patch("app.runtimes.llamacpp_adapter.time.sleep"),
            ):
                adapter.refresh_free_memory(live_env, settle=True)
            self.assertEqual((live_env["memory"]["availBytes"], live_env["gpus"][0]["freeVramBytes"]), (40 * gib, 11 * gib))

            # On CPU the context is sized to that new reading, not to the one from when the app started.
            cpu_adapter = LlamaCppAdapter(mode="cpu", gguf_store=store, hf_cache_dir=cache_dir, binary_path=str(q8_file))
            cpu_env = {"memory": {"availBytes": gib // 8, "totalBytes": 64 * gib}, "gpus": []}
            with (
                patch("app.runtimes.llamacpp_adapter.get_memory_info", return_value={"availBytes": 40 * gib, "totalBytes": 64 * gib}),
                patch.object(cpu_adapter, "_probe_health", return_value=(False, False, [])),
                patch.object(cpu_adapter, "_probe_cli_flags"),
                patch.object(cpu_adapter, "_launch", return_value=8192) as cpu_launch,
            ):
                cpu_adapter.prepare_model("unsloth/Qwen3.5-4B-GGUF:Q8_0", env_report=cpu_env, profile={"llama": {"drafter": "off"}})
            self.assertEqual(cpu_launch.call_args.kwargs["ctx_len"], 8192)

            # A drafter that fails to load is dropped and the model is loaded without it.
            adapter.binary_path = str(q8_file)
            adapter._help_text = "draft-mtp,draft-dflash"
            with (
                patch.object(adapter, "_probe_health", return_value=(False, False, [])),
                patch.object(adapter, "_probe_cli_flags"),
                patch.object(adapter, "_launch", side_effect=[RuntimeError("bad drafter"), 4096]) as launch,
            ):
                loaded = adapter.prepare_model("unsloth/Qwen3.5-4B-GGUF:Q8_0")
            self.assertEqual([bool(c.kwargs["drafter"]) for c in launch.call_args_list], [True, False])
            self.assertIsNone(loaded["drafter"])
            self.assertIn("could not be loaded", loaded["disclosures"][-1])
            # So is one that leaves too little context; the next load skips it straight away.
            with (
                patch.object(adapter, "_probe_health", return_value=(False, False, [])),
                patch.object(adapter, "_probe_cli_flags"),
                patch.object(adapter, "_launch", side_effect=[4096, 8192, 8192]) as launch,
            ):
                loaded = adapter.prepare_model("unsloth/Qwen3.5-4B-GGUF:Q8_0")
                adapter.prepare_model("unsloth/Qwen3.5-4B-GGUF:Q8_0")
            self.assertEqual([bool(c.kwargs["drafter"]) for c in launch.call_args_list], [True, False, False])
            self.assertIn("too little room", loaded["disclosures"][-1])
            adapter._crowded_by_drafter.clear()
            # A drafter the user chose goes the same way, unless they set the context too.
            chosen = launch.call_args_list[0].kwargs["drafter"]["id"]
            for own, contexts, tried in (({}, [4096, 8192], [True, False]), ({"contextSize": 4096}, [4096], [True])):
                with (
                    patch.object(adapter, "_probe_health", return_value=(False, False, [])),
                    patch.object(adapter, "_probe_cli_flags"),
                    patch.object(adapter, "_launch", side_effect=contexts) as launch,
                ):
                    adapter.prepare_model("unsloth/Qwen3.5-4B-GGUF:Q8_0", profile={"llama": {"drafter": chosen}, **own})
                self.assertEqual([bool(c.kwargs["drafter"]) for c in launch.call_args_list], tried)
            adapter._crowded_by_drafter.clear()
            # Where the app sizes the context, it is sized again without the drafter, and remembered as what is loaded.
            with (
                patch.object(adapter, "mode", "opencl"),
                patch.object(adapter, "_probe_health", return_value=(False, False, [])),
                patch.object(adapter, "_resolve_binary", return_value="llama.exe"),
                patch.object(adapter, "_probe_cli_flags"),
                patch.object(adapter, "refresh_free_memory"),
                patch.object(adapter, "_compute_launch_params", side_effect=[(4096, "all", 8, []), (8192, "all", 8, [])]),
                patch.object(adapter, "_launch", side_effect=[4096, 8192]) as launch,
            ):
                adapter.prepare_model("unsloth/Qwen3.5-4B-GGUF:Q8_0")
            self.assertEqual([c.kwargs["ctx_len"] for c in launch.call_args_list], [4096, 8192])
            self.assertEqual(adapter._loaded_launch_signature[1], 8192)
            adapter._crowded_by_drafter.clear()
            # Running out of time says nothing about the drafter: no second load without it.
            with (
                patch.object(adapter, "_probe_health", return_value=(False, False, [])),
                patch.object(adapter, "_resolve_binary", return_value="llama.exe"),
                patch.object(adapter, "_launch", side_effect=TimeoutError("slow")) as launch,
                self.assertRaises(TimeoutError),
            ):
                adapter.prepare_model("unsloth/Qwen3.5-4B-GGUF:Q8_0")
            self.assertEqual(launch.call_count, 1)
            adapter.stop_owned()

            # Downloading a drafter from a newer revision must not take the model's revision away.
            ref = vlm_repo / "refs" / "main"
            before = ref.read_text(encoding="utf-8")

            def fake_pull(*_args: object, **_kwargs: object) -> None:
                newer = vlm_repo / "snapshots" / "newer"
                newer.mkdir()
                (newer / "x-mtp-Q8_0.gguf").write_bytes(b"GGUF_DRAFT")
                ref.write_text("newer", encoding="utf-8")

            jobs = PullJobManager()
            with patch.object(jobs, "_stream_pull_process", side_effect=fake_pull):
                jobs._jobs["j"] = {"id": "j", "status": "running"}
                jobs._run_llama_job("j", [], "unsloth/Qwen3.5-4B-GGUF", "drafter", "llama.exe", cache_dir, False, 0, "x-mtp-Q8_0.gguf")
            self.assertEqual(jobs.get_job("j")["status"], "completed")
            self.assertEqual(ref.read_text(encoding="utf-8"), before)

            drafters.remove(cache_dir, checked_id)
            self.assertFalse(checked_dir.exists())

            # Without llama.cpp the app downloads the drafter itself, and keeps only a complete file.
            data = b"GGUF_DRAFT_2"
            listing = {"sha": "abc1234", "siblings": [
                {"rfilename": "Qwen3.5-4B-DFlash-Q8_0.gguf", "size": len(data), "lfs": {"sha256": hashlib.sha256(data).hexdigest()}},
            ]}
            for received, status in ((data[:-1] + b"X", "failed"), (data, "completed")):
                jobs._jobs["d"] = {"id": "d", "status": "running"}
                with (
                    patch("app.api.model_catalog._hf_get_json", return_value=listing),
                    patch("app.api.model_jobs.urllib.request.urlopen", return_value=io.BytesIO(received)),
                    patch("app.api.model_jobs._LOGGER"),  # the damaged file is deliberate; keep its warning quiet
                ):
                    jobs._run_drafter_download("d", checked_repo, "Qwen3.5-4B-DFlash-Q8_0.gguf", cache_dir)
                self.assertEqual(jobs.get_job("d")["status"], status)
                kept = [p.name for p in checked_dir.rglob("*") if p.is_file()]
                self.assertEqual(kept, ["Qwen3.5-4B-DFlash-Q8_0.gguf"] if status == "completed" else [])
            drafters.remove(cache_dir, checked_id)
            with self.assertRaises(ModelActionError):
                drafters.remove(cache_dir, "unsloth/Qwen3.5-4B-GGUF/Qwen3.5-4B-Q4_K_M.gguf")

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

            # Hybrid (e.g. Nemotron-H): KV heads listed per layer, 0 where a layer has no attention.
            per_layer = [8 if i in (12, 17, 24, 32) else 0 for i in range(42)]
            hybrid_path = root / "hybrid.gguf"
            h_items = [
                ("general.architecture", 8, _s("nemotron_h")),
                ("nemotron_h.block_count", 4, struct.pack("<I", 42)),
                ("nemotron_h.attention.head_count_kv", 9, struct.pack("<IQ", 4, 42) + struct.pack("<42I", *per_layer)),
                ("nemotron_h.attention.key_length", 4, struct.pack("<I", 128)),
                ("nemotron_h.attention.value_length", 4, struct.pack("<I", 128)),
                ("nemotron_h.context_length", 4, struct.pack("<I", 1048576)),
            ]
            h_buf = bytearray(b"GGUF")
            h_buf.extend(struct.pack("<IQQ", 3, 0, len(h_items)))
            for k, vtype, payload in h_items:
                h_buf.extend(_s(k) + struct.pack("<I", vtype) + payload)
            hybrid_path.write_bytes(bytes(h_buf))

            hybrid = read_gguf_metadata(hybrid_path)

            # Drafters are told apart by name or header and are not chat models; built-in MTP stays one.
            def _gguf(name: str, arch: str, *extra: tuple[str, int, bytes]) -> Path:
                items = [("general.architecture", 8, _s(arch)), *extra]
                body = b"".join(_s(k) + struct.pack("<I", vt) + data for k, vt, data in items)
                path = root / name
                path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(items)) + body)
                return path

            # Without a head size, it is the model's width shared between its heads (Granite 4.2 3B: 2560 / 40).
            u32 = lambda value: struct.pack("<I", value)
            granite = _gguf("granite.gguf", "granite", ("granite.embedding_length", 4, u32(2560)), ("granite.attention.head_count", 4, u32(40)))
            self.assertEqual(read_gguf_metadata(granite)["headDimK"], 64)

            size_9b = ("general.size_label", 8, _s("9B"))
            mtp_layers = ("qwen35.nextn_predict_layers", 4, struct.pack("<I", 1))
            for drafter in (
                _gguf("m-dflash2-Q4_K_M.gguf", "qwen35"),
                _gguf("by-arch.gguf", "gemma4-assistant"),
                _gguf("by-size.gguf", "qwen35", size_9b),
            ):
                self.assertTrue(is_drafter_file(drafter), drafter.name)
            built_in = _gguf("Model-MTP-Q4_K_M.gguf", "qwen35", mtp_layers)
            self.assertFalse(is_drafter_file(built_in))
            self.assertEqual(read_gguf_metadata(built_in)["draftLayers"], 1)
            self.assertFalse(is_drafter_file(_gguf("big-00001-of-00004.gguf", "qwen35", size_9b)))
            self.assertEqual((hybrid["headCountKv"], hybrid["attentionLayers"], hybrid["blockCount"]), (8, 4, 42))
            fit_args = dict(
                runtime_id="llama-cuda",
                avail_phys_bytes=32 * 1024**3,
                total_phys_bytes=64 * 1024**3,
                total_vram_bytes=12 * 1024**3,
                free_vram_bytes=10 * 1024**3,
                context_length=131072,
                layer_count=42,
                architecture="nemotron_h",
                head_count_kv=8,
                head_dim_k=128,
                head_dim_v=128,
            )
            dense_kv = estimate_llama_fit(4 * 1024**3, **fit_args)["estimatedKvBytes"]
            hybrid_kv = estimate_llama_fit(4 * 1024**3, attention_layers=4, **fit_args)["estimatedKvBytes"]
            self.assertEqual(hybrid_kv * 42, dense_kv * 4)  # only the 4 attention layers hold a KV cache
            self.assertEqual(hybrid_kv, 2 * 1024**3)  # 4 layers x 8 heads x 128 x (K+V) x f16 x 131072

            # Gemma 4 lists fewer KV heads on its full-context layers.
            gemma_heads = struct.pack("<IQ30i", 5, 30, *([8, 8, 8, 8, 8, 2] * 5))
            gemma = read_gguf_metadata(_gguf("gemma.gguf", "gemma4", ("gemma4.attention.head_count_kv", 9, gemma_heads)))
            self.assertEqual((gemma["headCountKv"], gemma["globalHeadCountKv"]), (8, 2))
            # Gemma 4 26B-A4B at 8K: llama serve reports 160 + 900 MiB for its 4 slots; GenieX serves one.
            for slots, mib in ((4, 1060), (1, 460)):
                gemma_kv = estimate_llama_fit(
                    17 * 1024**3, **{**fit_args, "context_length": 8192, "layer_count": 30, "architecture": "gemma4",
                                     "head_dim_k": 512, "head_dim_v": 512},
                    global_head_count_kv=2, slots=slots,
                )["estimatedKvBytes"]
                self.assertEqual(gemma_kv, mib * 1024**2)
            # fit-params measures one slot; llama serve runs four.
            served = _for_server_slots(lambda context: 0, "org/M-GGUF", {**gemma, "blockCount": 30, "headDimK": 512, "headDimV": 512})
            self.assertEqual(served(8192), 600 * 1024**2)

            # Exact shapes from published config.json values, sized by llama.cpp's rules.
            dense = model_shape_from_config({"num_hidden_layers": 40, "hidden_size": 4096, "vocab_size": 100352,
                                             "num_attention_heads": 32, "num_key_value_heads": 8})
            self.assertEqual((dense["kvPerToken"], dense["fixedKvBytes"]), (40 * 8 * 128 * 2 * 2, 0))
            self.assertEqual(dense["embeddingParams"], 100352 * 4096)  # untied: stays in system RAM
            swa = model_shape_from_config({"text_config": {
                "num_hidden_layers": 48, "hidden_size": 3840, "vocab_size": 262144, "num_attention_heads": 16,
                "num_key_value_heads": 8, "head_dim": 256, "sliding_window": 1024, "tie_word_embeddings": True,
                "num_global_key_value_heads": 1, "global_head_dim": 512,
                "layer_types": ["sliding_attention"] * 40 + ["full_attention"] * 8}})
            self.assertEqual(swa["kvPerToken"], 8 * 512 * 2 * 2)  # full-attention layers' own KV head count and size
            self.assertEqual(swa["fixedKvBytes"], 40 * 8 * 256 * 2 * 2 * 4608)  # window x 4 slots + 512 cells
            self.assertEqual(swa["embeddingParams"], 0)

            # Largest fitting context, in 256-token steps.
            def fits_below(limit: int):  # noqa: ANN202
                return lambda c: {"tier": "comfortable" if c <= limit else "tight"}
            self.assertEqual(largest_fitting_context(131072, fits_below(50_000)), 49_920)
            self.assertEqual(largest_fitting_context(131072, fits_below(200_000)), 131072)
            self.assertIsNone(largest_fitting_context(131072, fits_below(2048)))


class LlamaServerProxyAndSecurityTests(unittest.TestCase):
    def test_midstream_error_cancel_owned_cleanup_and_replacement_suggestion(self) -> None:
        state = {"aborted": False}

        class MockLlamaHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = b'{"status":"ok"}'
                elif self.path == "/v1/models":
                    body = b'{"data":[{"id":"external-qwen3-4b"}]}'
                elif self.path == "/props":
                    body = b'{"default_generation_settings":{"n_ctx":8192}}'
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt_text = body["messages"][-1]["content"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if "SLOW_STREAM" in prompt_text:
                    try:
                        for idx in range(50):
                            self.wfile.write(f'data: {json.dumps({"choices": [{"delta": {"content": f"tok{idx} "}}]})}\n\n'.encode("utf-8"))
                            self.wfile.flush()
                            time.sleep(0.05)
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        state["aborted"] = True
                    return
                self.wfile.write(f'data: {json.dumps({"error": {"message": "Context limit exceeded", "code": 400}})}\n\n'.encode("utf-8"))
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
                # 1. Mid-stream JSON error forwards as event: error without event: done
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

                with urllib.request.urlopen(urllib.request.Request(f"{app_url}/api/drafters", headers=headers)) as resp:
                    self.assertEqual(json.loads(resp.read()), {"supported": True, "drafters": []})
                with urllib.request.urlopen(urllib.request.Request(f"{app_url}/api/server/log", headers=headers)) as resp:
                    self.assertEqual(json.loads(resp.read()), {"lines": []})

                # The installed list sizes the conversation as it is served: every layer, f16 unless the profile says otherwise.
                meta = {"architecture": "llama", "blockCount": 40, "headCountKv": 8, "headDimK": 128, "headDimV": 128, "contextLength": 8192}
                listed = {
                    "name": "org/Sample-8B-GGUF", "type": "llm", "runtime": "llama.cpp", "precisions": ["Q4_K_M"], "sizeBytes": 2 * 1024**3,
                    "variants": {"Q4_K_M": {"id": "org/Sample-8B-GGUF:Q4_K_M", "sizeBytes": 2 * 1024**3, "ggufMeta": meta}},
                }
                with patch.object(svc.runtimes.get_active(), "list_installed_models", return_value=[listed]):
                    with urllib.request.urlopen(urllib.request.Request(f"{app_url}/api/models/installed", headers=headers)) as resp:
                        fit = json.loads(resp.read())["models"][0]["variants"]["Q4_K_M"]["memoryFit"]
                self.assertEqual(fit["estimatedKvBytes"], 40 * 8 * (128 + 128) * 2 * fit["recommendedContext"])
                # Gemma keeps a window per slot, so its size follows the profile's "Replies at once".
                meta.update(architecture="gemma4", blockCount=30, headDimK=512, headDimV=512, globalHeadCountKv=2)
                for parallel, mib in ((None, 1060), (1, 460)):
                    svc.profiles.upsert_profile("org/Sample-8B-GGUF:Q4_K_M", {"contextSize": 8192, "llama": {"parallel": parallel}})
                    with (
                        patch.object(svc.runtimes.get_active(), "list_installed_models", return_value=[listed]),
                        urllib.request.urlopen(urllib.request.Request(f"{app_url}/api/models/installed", headers=headers)) as resp,
                    ):
                        fit = json.loads(resp.read())["models"][0]["variants"]["Q4_K_M"]["memoryFit"]
                    self.assertEqual(fit["estimatedKvBytes"], mib * 1024**2)

                # 2. Client disconnect cancels upstream streaming cleanly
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

                # 3. Cross-runtime model replacement suggestion + conversation check
                conv = svc.conversations.create_conversation(
                    title="Qualcomm Chat",
                    model="qualcomm/Qwen3-4B:W4A16",
                    runtime="geniex",
                )
                svc.conversations.save_messages(conv["id"], [{"role": "user", "content": "hello"}])
                conv_req = urllib.request.Request(f"{app_url}/api/conversations/{conv['id']}", headers={"X-Session-Token": "tok-rt-test"})
                with urllib.request.urlopen(conv_req) as resp:
                    loaded_conv = json.loads(resp.read().decode("utf-8"))
                self.assertFalse(loaded_conv["modelAvailableOnRuntime"])
                self.assertEqual(loaded_conv["suggestedReplacement"], "external-qwen3-4b")
                self.assertEqual(
                    suggest_replacement_model("qualcomm/Qwen3-4B:W4A16", ["Llama-3.2:Q4_K_M", "Qwen/Qwen3-4B-GGUF:Q4_K_M"]),
                    "Qwen/Qwen3-4B-GGUF:Q4_K_M",
                )

                # 4. Owned subprocess cleanup and local GGUF serve -m command shape
                adapter = LlamaCppAdapter(mode="cpu", gguf_store=svc.runtimes.gguf_store)
                dummy_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
                adapter._process = dummy_proc
                adapter.stop_owned()
                self.assertIsNotNone(dummy_proc.poll())

                adapter._supports_reasoning_flag = True
                cmd_unified, preset_unified, folder = adapter._build_launch_command(
                    binary=r"C:\Apps\llama.exe",
                    entry={"entryPath": r"C:\Models\qwen.gguf", "mmprojPath": None},
                    host="127.0.0.1",
                    port=18182,
                    ctx_len=8192,
                    gpu_layers=99,
                    threads=8,
                    model="Qwen/Qwen3-4B:Q4_K_M",
                )
                self.assertNotIn("-m", cmd_unified)
                self.assertIn("\nmodel = C:/Models/qwen.gguf\n", preset_unified)
                self.assertIn("\nreasoning-format = auto\n", preset_unified)
                self.assertIsNone(folder)
                _, preset_hash, folder = adapter._build_launch_command(
                    binary=r"C:\Apps\llama.exe",
                    entry={"entryPath": r"C:\My #1\qwen.gguf"},
                    host="127.0.0.1",
                    port=18182,
                    ctx_len=0,
                    gpu_layers=None,
                    threads=8,
                    model="local/qwen:Q4_K_M",
                )
                self.assertIn("\nmodel = qwen.gguf\n", preset_hash)
                self.assertEqual(folder, r"C:\My #1")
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


def _parse_sse_events(body_text: str) -> list[tuple[str, dict[str, object]]]:
    """Parse raw text/event-stream body into ordered (event_name, json_payload) pairs."""
    events: list[tuple[str, dict[str, object]]] = []
    cur_event = "message"
    for raw_line in body_text.splitlines():
        line = raw_line.strip()
        if not line:
            cur_event = "message"
            continue
        if line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            events.append((cur_event, json.loads(line[5:].strip())))
    return events


class TestAgenticWebSearch(unittest.TestCase):
    """End-to-end loopback tests for Think -> web_search -> Think -> Answer ordering and fallbacks."""

    _tmp: tempfile.TemporaryDirectory[str]
    _llama_srv: ThreadingHTTPServer
    _server: ThreadingHTTPServer
    _app_url: str
    _captured: list[dict[str, object]]
    _responder: object

    @classmethod
    def setUpClass(cls) -> None:
        cls._captured = []
        cls._responder = lambda idx, payload: (200, [{"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}])
        cls._page_patch = patch(
            "app.api.chat.fetch_page_text",
            side_effect=PageFetchError("Pages are not fetched in tests."),
        )
        cls._page_patch.start()

        class _SharedUpstream(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                body = b'{"status":"ok"}' if self.path == "/health" else b'{"data":[{"id":"external-qwen3.5-9b"}]}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                cls._captured.append(payload)
                status, body_or_chunks = cls._responder(len(cls._captured), payload)  # type: ignore[operator]
                if status != 200:
                    err_bytes = json.dumps(body_or_chunks).encode("utf-8")
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_bytes)))
                    self.end_headers()
                    self.wfile.write(err_bytes)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for c in body_or_chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")

        cls._llama_srv = ThreadingHTTPServer(("127.0.0.1", 0), _SharedUpstream)
        threading.Thread(target=cls._llama_srv.serve_forever, daemon=True).start()
        llama_url = f"http://127.0.0.1:{cls._llama_srv.server_port}"

        cls._tmp = tempfile.TemporaryDirectory()
        root = Path(cls._tmp.name)
        RuntimeConfigStore(root / "rt.json").update({"activeRuntime": "llama-cuda"})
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
            session_token="tok-agentic",
        )
        cls._server, _ = create_http_server(port=0, services=svc)
        threading.Thread(target=cls._server.serve_forever, daemon=True).start()
        cls._app_url = f"http://127.0.0.1:{cls._server.server_port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls._page_patch.stop()
        cls._server.shutdown()
        cls._server.server_close()
        cls._llama_srv.shutdown()
        cls._llama_srv.server_close()
        cls._tmp.cleanup()

    def _run_scenario(
        self,
        responder: object,
        chat_body: dict[str, object],
        search_mock: MagicMock,
    ) -> tuple[list[tuple[str, dict[str, object]]], list[dict[str, object]]]:
        type(self)._captured.clear()
        type(self)._responder = responder
        headers = {"X-Session-Token": "tok-agentic", "Content-Type": "application/json"}
        with patch("app.server.run_search", search_mock):
            req = urllib.request.Request(
                f"{self._app_url}/api/chat",
                data=json.dumps(chat_body).encode("utf-8"),
                method="POST",
                headers=headers,
            )
            with urllib.request.urlopen(req) as resp:
                sse_text = resp.read().decode("utf-8")
        return _parse_sse_events(sse_text), list(self._captured)

    def test_think_search_think_answer_order_and_single_round(self) -> None:
        def respond(req_idx: int, _payload: dict[str, object]) -> tuple[int, object]:
            if req_idx == 1:
                return 200, [
                    {"choices": [{"delta": {"reasoning_content": "Need exact release date."}, "finish_reason": None}]},
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_r1", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "rtx 3060 release year"}'}}]}}]},
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}], "usage": {"completion_tokens": 12}},
                ]
            return 200, [
                {"choices": [{"delta": {"reasoning_content": "Result confirms 2021."}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "The RTX 3060 launched in February 2021 [1]."}, "finish_reason": "stop"}]},
                {"choices": [{"delta": {}}], "usage": {"completion_tokens": 18, "prompt_tokens": 200}},
            ]

        search_mock = MagicMock(
            return_value={
                "query": "rtx 3060 release year",
                "provider": "ddgs_auto",
                "results": [{"title": "NVIDIA RTX 3060 Specs", "url": "https://example.com/3060", "snippet": "Released Feb 25, 2021."}],
                "warnings": [],
            }
        )
        events, payloads = self._run_scenario(
            respond,
            {"model": "external-qwen3.5-9b", "prompt": "When did the RTX 3060 release?", "enableThink": True, "webSearch": True},
            search_mock,
        )
        names = [e[0] for e in events]
        i_r0 = next(i for i, (n, p) in enumerate(events) if n == "delta" and p.get("reasoning") and p.get("stepIndex") == 0)
        i_ts = names.index("tool_start")
        i_tr = names.index("tool_result")
        i_r1 = next(i for i, (n, p) in enumerate(events) if n == "delta" and p.get("reasoning") and p.get("stepIndex") == 1)
        i_ans = next(i for i, (n, p) in enumerate(events) if n == "delta" and p.get("content"))
        self.assertLess(i_r0, i_ts)
        self.assertLess(i_ts, i_tr)
        self.assertLess(i_tr, i_r1)
        self.assertLess(i_r1, i_ans)

        self.assertEqual(events[-1][0], "done")
        self.assertTrue(events[-1][1]["usedWebSearch"])
        stats_ev = next(p for n, p in events if n == "stats")
        self.assertEqual(stats_ev["completionTokens"], 30)
        search_mock.assert_called_once_with(
            "rtx 3060 release year",
            config_store=unittest.mock.ANY,
            provider_override=None,
            distill=False,
        )
        self.assertEqual(len(payloads), 2)
        self.assertIn("tools", payloads[0])
        self.assertEqual(payloads[1]["messages"][-2]["role"], "assistant")
        self.assertEqual(payloads[1]["messages"][-1]["role"], "tool")

    def test_multi_round_chained_search_forces_final_no_tools(self) -> None:
        def respond(idx: int, _payload: dict[str, object]) -> tuple[int, object]:
            if idx <= 3:
                return 200, [
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": f"c{idx}", "type": "function", "function": {"name": "web_search", "arguments": json.dumps({"query": f"hop {idx}"})}}]}}]},
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                ]
            return 200, [{"choices": [{"delta": {"content": "Combined facts [1][2]."}, "finish_reason": "stop"}]}]

        search_mock = MagicMock(
            side_effect=[
                {"query": "hop 1", "provider": "auto", "results": [{"title": "Hit One", "url": "https://ex.com/1", "snippet": "A"}], "warnings": []},
                {"query": "hop 2", "provider": "auto", "results": [{"title": "Hit One", "url": "https://ex.com/1", "snippet": "A"}, {"title": "Hit Two", "url": "https://ex.com/2", "snippet": "B"}], "warnings": []},
                {"query": "hop 3", "provider": "auto", "results": [{"title": "Hit 3", "url": "https://ex.com/3", "snippet": "C"}], "warnings": []},
            ]
        )
        events, payloads = self._run_scenario(
            respond,
            {"model": "external-qwen3.5-9b", "prompt": "Compare updates", "enableThink": True, "webSearch": True},
            search_mock,
        )
        self.assertEqual(len(payloads), 4)
        self.assertTrue(all("tools" in p for p in payloads[:3]))
        self.assertNotIn("tools", payloads[3])
        tr_events = [p for n, p in events if n == "tool_result"]
        self.assertEqual(len(tr_events), 3)
        self.assertEqual(tr_events[0]["results"][0]["citationIndex"], 1)  # type: ignore[index]
        self.assertEqual(len(tr_events[1]["results"]), 1)  # type: ignore[arg-type]
        self.assertEqual(tr_events[1]["results"][0]["citationIndex"], 2)  # type: ignore[index]
        self.assertTrue(events[-1][1]["usedWebSearch"])

    def test_direct_answer_skips_search_and_reports_unused(self) -> None:
        search_mock = MagicMock(side_effect=AssertionError("run_search should not be called"))
        events, payloads = self._run_scenario(
            lambda _idx, _p: (
                200,
                [
                    {"choices": [{"delta": {"reasoning_content": "Simple math."}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "4"}, "finish_reason": "stop"}]},
                ],
            ),
            {"model": "external-qwen3.5-9b", "prompt": "What is 2+2?", "enableThink": True, "webSearch": True},
            search_mock,
        )
        self.assertEqual(search_mock.call_count, 0)
        self.assertEqual(len(payloads), 1)
        self.assertEqual(events[-1][0], "done")
        self.assertFalse(events[-1][1]["usedWebSearch"])

    def test_400_tools_rejected_falls_back_to_direct_presearch(self) -> None:
        def respond(_idx: int, payload: dict[str, object]) -> tuple[int, object]:
            if "tools" in payload:
                return 400, {"error": "tools field not supported"}
            return 200, [{"choices": [{"delta": {"content": "Fallback ok [1]."}, "finish_reason": "stop"}]}]

        search_mock = MagicMock(
            return_value={
                "query": "weather today",
                "provider": "auto",
                "results": [{"title": "Weather", "url": "https://ex.com/w", "snippet": "Sunny"}],
                "warnings": [],
            }
        )
        events, payloads = self._run_scenario(
            respond,
            {"model": "external-qwen3.5-9b", "prompt": "weather today", "enableThink": False, "webSearch": True},
            search_mock,
        )
        self.assertEqual(search_mock.call_count, 1)
        self.assertIn("tools", payloads[0])
        self.assertNotIn("tools", payloads[-1])
        budget_ev = next(p for n, p in events if n == "budget")
        self.assertTrue(any("did not support tool calling" in d for d in budget_ev["disclosures"]))  # type: ignore[iterable-check]
        self.assertTrue(events[-1][1]["usedWebSearch"])

    def test_malformed_tool_query_does_not_fallback_to_user_prompt(self) -> None:
        def respond(_idx: int, _payload: dict[str, object]) -> tuple[int, object]:
            return 200, [
                {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "bad", "type": "function", "function": {"name": "web_search", "arguments": '{"query": ""}'}}]}}]},
                {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            ]

        search_mock = MagicMock(side_effect=AssertionError("malformed query must not execute search"))
        events, _payloads = self._run_scenario(
            respond,
            {"model": "external-qwen3.5-9b", "prompt": "private details should not be sent", "enableThink": False, "webSearch": True},
            search_mock,
        )
        tool_error = next(p for n, p in events if n == "tool_result")
        self.assertIn("did not include a usable query", tool_error["error"])
        self.assertEqual(search_mock.call_count, 0)

    def test_force_search_and_tool_error_handling(self) -> None:
        def respond(idx: int, payload: dict[str, object]) -> tuple[int, object]:
            if "tools" in payload and idx == 1:
                return 200, [
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "cerr", "type": "function", "function": {"name": "web_search", "arguments": '{"query": "flaky"}'}}]}}]},
                    {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
                ]
            return 200, [{"choices": [{"delta": {"content": "Answered gracefully."}, "finish_reason": "stop"}]}]

        force_mock = MagicMock(
            return_value={
                "query": "explicit lookup",
                "provider": "auto",
                "results": [{"title": "Doc", "url": "https://ex.com/doc", "snippet": "Details"}],
                "warnings": [],
            }
        )
        f_events, f_payloads = self._run_scenario(
            respond,
            {"model": "external-qwen3.5-9b", "prompt": "explicit lookup", "webSearch": True, "forceSearch": True},
            force_mock,
        )
        self.assertEqual(len(f_payloads), 1)
        self.assertNotIn("tools", f_payloads[0])
        self.assertEqual(f_events[0][0], "tool_start")
        self.assertTrue(f_events[-1][1]["usedWebSearch"])

        err_mock = MagicMock(side_effect=RuntimeError("Search timeout"))
        e_events, e_payloads = self._run_scenario(
            respond,
            {"model": "external-qwen3.5-9b", "prompt": "flaky", "webSearch": True},
            err_mock,
        )
        self.assertEqual(len(e_payloads), 2)
        tr_ev = next(p for n, p in e_events if n == "tool_result")
        self.assertEqual(tr_ev["error"], "Search timeout")
        self.assertIn("Search timeout", e_payloads[1]["messages"][-1]["content"])
        self.assertEqual(e_events[-1][0], "done")

        raw_call_text = '<tool_call>\n<function=web_search>\n<parameter=query>x</parameter>\n</function>\n</tool_call>'
        u_events, u_payloads = self._run_scenario(
            lambda idx, payload: (200, [{"choices": [{"delta": {"content": raw_call_text}, "finish_reason": "stop"}]}]),
            {"model": "external-qwen3.5-9b", "prompt": "unreadable call", "webSearch": True},
            MagicMock(),
        )
        self.assertEqual(len(u_payloads), 1)
        shown = "".join(p.get("content", "") for n, p in u_events if n == "delta")
        self.assertEqual(shown, "The model's search request couldn't be read.")

    def test_format_tool_search_results_scales_to_10_and_syncs_tagged_results(self) -> None:
        self.assertIn("web_search", _AGENTIC_SEARCH_SUFFIX)
        self.assertIn("[1], [2]", _AGENTIC_SEARCH_SUFFIX)

        hits = [
            {
                "title": f"Result {i}",
                "url": f"https://example.com/item-{i}",
                "snippet": f"Details for entry {i} " + ("x" * 340),
            }
            for i in range(1, 11)
        ]
        budget = _compute_tool_search_char_budget(len(hits), 8192)
        self.assertEqual(budget, 4096)
        self.assertEqual(_compute_tool_search_char_budget(10, 4096), 2400)
        long_msgs = [{"role": "user", "content": "x" * 12_500}]
        self.assertEqual(_compute_tool_search_char_budget(10, 4096, long_msgs), 800)

        text, tagged, next_idx = _format_tool_search_results(
            "texas crash report law",
            hits,
            seen_urls=set(),
            next_index=1,
            max_chars=budget,
        )
        self.assertEqual(len(tagged), 10)
        self.assertEqual(next_idx, 11)
        for i, entry in enumerate(tagged, start=1):
            self.assertEqual(entry["citationIndex"], i)
            self.assertIn(f"[{i}] Result {i} ", text)

        # Under a tight budget, omitted hits are excluded from both text and tagged_results
        tight_seen: set[str] = set()
        tight_text, tight_tagged, tight_next = _format_tool_search_results(
            "texas crash report law",
            hits,
            seen_urls=tight_seen,
            next_index=1,
            max_chars=900,
        )
        self.assertLess(len(tight_tagged), 10)
        self.assertEqual(tight_next, len(tight_tagged) + 1)
        self.assertEqual(len(tight_seen), len(tight_tagged))
        self.assertEqual(len(tight_text.splitlines()) - 1, len(tight_tagged))


class OpenUrlGuardAndTextTests(unittest.TestCase):
    def test_refuses_local_private_and_non_web_urls(self) -> None:
        for url in (
            "http://localhost:8080/",
            "http://app.localhost/",
            "http://127.0.0.1/",
            "http://10.1.2.3/",
            "http://192.168.1.1/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/",
            "http://[fe80::1]/",
            "http://[::ffff:127.0.0.1]/",
            "file:///C:/Windows/win.ini",
            "ftp://example.com/",
            "not a url",
        ):
            with self.subTest(url=url), self.assertRaises(PageFetchError):
                check_url_allowed(url)

    def test_hostname_is_checked_by_resolved_address(self) -> None:
        private = [(2, 1, 6, "", ("10.0.0.5", 80))]
        public = [(2, 1, 6, "", ("93.184.216.34", 80))]
        with patch("app.api.web_page.socket.getaddrinfo", return_value=private):
            with self.assertRaises(PageFetchError):
                check_url_allowed("http://intranet.example/")
        with patch("app.api.web_page.socket.getaddrinfo", return_value=public):
            self.assertEqual(check_url_allowed("https://example.com/a"), "https://example.com/a")
        self.assertEqual(check_url_allowed("http://8.8.8.8/"), "http://8.8.8.8/")

    def test_redirect_and_connection_to_local_address_are_refused(self) -> None:
        req = urllib.request.Request("https://8.8.8.8/")
        with self.assertRaises(PageFetchError):
            _GuardedRedirectHandler().redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1/secret")
        srv = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
        try:
            with self.assertRaises(PageFetchError):
                _guarded_create_connection(("127.0.0.1", srv.server_port), 5)
        finally:
            srv.server_close()

    def test_extracts_readable_text_without_page_chrome(self) -> None:
        html = (
            "<html><head><title>Fact &amp; Page</title><style>p{color:red}</style>"
            "<script>var hidden = 1;</script></head><body>"
            "<header>Site header</header><nav><a href='/'>Home</a></nav>"
            "<main><h1>Heading</h1><p>The answer is <b>42</b>.</p><p>Second   line</p></main>"
            "<footer>Copyright</footer></body></html>"
        )
        title, text = extract_page_text(html, "text/html")
        self.assertEqual(title, "Fact & Page")
        self.assertEqual(text, "Heading\n\nThe answer is 42.\n\nSecond line")
        for dropped in ("hidden", "color", "Site header", "Home", "Copyright"):
            self.assertNotIn(dropped, text)
        self.assertEqual(extract_page_text("  plain\n\n\n\ntext  ", "text/plain"), ("", "plain\n\ntext"))

    def test_searxng_reader_with_ssrf_guard_and_404_fallback(self) -> None:
        from app.api import web_page

        web_page._READER_UNSUPPORTED.clear()
        with self.assertRaises(PageFetchError):
            web_page.fetch_page_text("http://127.0.0.1/secret", searxng_url="http://192.168.0.89:8080")

        reader_resp = MagicMock()
        reader_resp.headers.get_content_type.return_value = "text/markdown"
        reader_resp.headers.get_content_charset.return_value = "utf-8"
        reader_resp.read.side_effect = [b"# Reader Title\n\nClean markdown body.", b""]
        with (
            patch("app.api.web_page.check_url_allowed", return_value="https://example.com/a"),
            patch("app.api.web_page.urllib.request.urlopen", return_value=reader_resp) as mock_open,
        ):
            page = web_page.fetch_page_text("https://example.com/a", searxng_url="http://192.168.0.89:8080/")
        self.assertEqual(page["title"], "Reader Title")
        self.assertIn("Clean markdown body.", page["text"])
        self.assertIn("/read?url=https%3A%2F%2Fexample.com%2Fa", mock_open.call_args.args[0].full_url)

        err_404 = urllib.error.HTTPError("http://no-reader/read", 404, "Not Found", {}, None)  # type: ignore[arg-type]
        direct_resp = MagicMock()
        direct_resp.headers.get_content_type.return_value = "text/plain"
        direct_resp.headers.get_content_charset.return_value = "utf-8"
        direct_resp.geturl.return_value = "https://example.com/b"
        direct_resp.read.side_effect = [b"Direct body", b"", b"Direct body", b""]
        opener = MagicMock()
        opener.open.return_value = direct_resp
        with (
            patch("app.api.web_page.check_url_allowed", return_value="https://example.com/b"),
            patch("app.api.web_page.urllib.request.urlopen", side_effect=err_404) as mock_open_404,
            patch("app.api.web_page._build_opener", return_value=opener),
        ):
            fallback1 = web_page.fetch_page_text("https://example.com/b", searxng_url="http://no-reader:8080")
            fallback2 = web_page.fetch_page_text("https://example.com/b", searxng_url="http://no-reader:8080")
        self.assertEqual((fallback1["text"], fallback2["text"]), ("Direct body", "Direct body"))
        self.assertEqual(mock_open_404.call_count, 1)


if __name__ == "__main__":
    unittest.main()
