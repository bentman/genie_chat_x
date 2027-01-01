"""Unit and HTTP integration tests for optional per-model configuration profiles."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.runtimes import (
    GenieXAdapter,
    GgufModelStore,
    LlamaCppAdapter,
    ModelProfileStore,
    load_builtin_presets,
    match_builtin_preset,
)
from app.api.model_catalog import estimate_llama_fit
from app.runtimes.geniex_adapter import GENIEX_SUPPORTED_SAMPLERS, _parse_swagger_yaml_samplers, geniex_load_bytes
from app.server import create_http_server, create_services


def _fake_x64_env() -> dict[str, object]:
    return {
        "os": {"osName": "windows", "osLabel": "Windows 11", "osVersion": "10.0.26100", "nativeArch": "x64", "processArch": "x64", "emulated": False},
        "cpu": {"name": "Intel Core i9", "logicalCores": 16, "physicalCores": 8, "avx2": True, "isQualcomm": False},
        "memory": {"totalBytes": 32 * 1024**3, "availBytes": 20 * 1024**3},
        "gpus": [
            {
                "index": 0,
                "vendor": "nvidia",
                "name": "NVIDIA GeForce RTX 3060",
                "totalVramBytes": 12 * 1024**3,
                "freeVramBytes": 10 * 1024**3,
                "vramStatus": "detected",
                "driverVersion": "621.47",
                "computeCap": "8.6",
                "driverMaxCuda": "13.5",
            }
        ],
        "python": {"venv": {"status": "detected"}},
        "runtimes": {
            "geniex": {"id": "geniex", "status": "incompatible", "reason": "x64 host"},
            "llama-cuda": {"id": "llama-cuda", "status": "detected", "reason": "CUDA ready", "binary": {"path": "C:\\llama\\llama.exe", "version": "b13004", "arch": "x64", "kind": "cuda"}},
            "llama-cpu": {"id": "llama-cpu", "status": "detected", "reason": "CPU ready", "binary": {"path": "C:\\llama\\llama.exe", "version": "b13004", "arch": "x64", "kind": "cpu"}},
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


class ProfileStoreAndMatchingTests(unittest.TestCase):
    def test_builtin_presets_align_with_model_examples(self) -> None:
        expected = {
            "LiquidAI/LFM3-1.7B-GGUF:Q8_0": "lfm3",
            "LiquidAI/LFM3-VL-2B-GGUF:Q8_0": "lfm3-vl",
            "LiquidAI/LFM2.5-2.6B-GGUF:Q4_0": "lfm2.5",
            "unsloth/Qwen3.5-4B-GGUF:Q4_K_M": "qwen3.5",
            "turintech/Qwen3.5-4B-Artemis-GGUF:Q8_0": "qwen3.5",
            "unsloth/Ministral-3-8B-Reasoning-2512-GGUF:Q6_K": "ministral-3-reasoning",
            "openbmb/MiniCPM5-2B-GGUF:Q8_0": "minicpm5",
            "openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M": "minicpm5",
            "ibm-granite/granite-4.2-8b-GGUF:Q6_K": "granite-4.2",
            "google/gemma-4-12B-it-qat-q4_0-gguf:Q4_0": "gemma-4",
        }
        for model_id, pid in expected.items():
            matched = match_builtin_preset(model_id)
            self.assertIsNotNone(matched, f"Expected preset for {model_id}")
            assert matched is not None
            self.assertEqual(matched["id"], pid)
            self.assertTrue(matched["sourceUrl"].startswith("https://"))

        # Deterministic tie-breaking on equal pattern specificity
        tie_presets = {
            "z-preset": {"name": "Z", "match": ["*demo-*"], "sampling": {"temperature": 0.9}},
            "a-preset": {"name": "A", "match": ["*demo-*"], "sampling": {"temperature": 0.2}},
        }
        winner = match_builtin_preset("org/demo-1b", tie_presets)
        assert winner is not None
        self.assertEqual(winner["id"], "a-preset")

    def test_resolution_deep_merge_precedence_and_separate_resets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ModelProfileStore(Path(tmp) / "model_profiles.json")
            store.upsert_profile(
                "openbmb/MiniCPM5-2B-GGUF",
                {
                    "contextSize": 8192,
                    "sampling": {"repeat_penalty": 1.05},
                    "llama": {"flashAttn": "on", "kvCacheTypeK": "q8_0"},
                },
            )
            store.upsert_profile(
                "openbmb/MiniCPM5-2B-GGUF:Q8_0",
                {
                    "sampling": {"temperature": 0.2},
                    "llama": {"kvCacheTypeV": "q8_0"},
                },
            )
            store.upsert_profile(
                "openbmb/MiniCPM5-2B-GGUF:Q4_K_M",
                {"contextSize": 4096},
            )

            res = store.resolve("openbmb/MiniCPM5-2B-GGUF:Q8_0")
            eff = res["effective"]
            self.assertEqual(eff["contextSize"], 8192)
            # Deep merge preserves preset top_p/min_p alongside base repeat_penalty and variant temperature.
            self.assertEqual(eff["sampling"]["temperature"], 0.2)
            self.assertEqual(eff["sampling"]["repeat_penalty"], 1.05)
            self.assertEqual(eff["sampling"]["top_p"], 0.95)
            self.assertEqual(eff["sampling"]["min_p"], 0.0)
            self.assertEqual(eff["llama"]["kvCacheTypeK"], "q8_0")
            self.assertEqual(eff["llama"]["kvCacheTypeV"], "q8_0")
            self.assertEqual([s["kind"] for s in res["sources"]], ["preset", "base", "variant"])

            # Variant reset keeps base and sibling variant intact
            store.reset_variant("openbmb/MiniCPM5-2B-GGUF:Q8_0")
            res_after_var = store.resolve("openbmb/MiniCPM5-2B-GGUF:Q8_0")
            self.assertFalse(res_after_var["hasVariantCustom"])
            self.assertTrue(res_after_var["hasBaseCustom"])
            self.assertEqual(res_after_var["effective"]["sampling"]["temperature"], 1.0)
            self.assertEqual(store.resolve("openbmb/MiniCPM5-2B-GGUF:Q4_K_M")["effective"]["contextSize"], 4096)

            # Disabling presets suppresses built-in layer while preserving user overrides
            store.set_use_builtin_presets(False)
            no_preset = store.resolve("openbmb/MiniCPM5-2B-GGUF:Q8_0")
            self.assertIsNone(no_preset["preset"])
            self.assertEqual(no_preset["effective"]["contextSize"], 8192)
            self.assertEqual(no_preset["effective"]["sampling"], {"repeat_penalty": 1.05})

            # Whole-model reset clears base repo + remaining variants
            res_model_reset = store.reset_model("openbmb/MiniCPM5-2B-GGUF:Q8_0")
            self.assertTrue(res_model_reset["removed"])
            self.assertEqual(store.get_all()["userProfiles"], {})

    def test_validation_rejects_invalid_sampling_and_kv_flash_combo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ModelProfileStore(Path(tmp) / "model_profiles.json")

            invalid_cases = [
                ("openbmb/MiniCPM5-2B-GGUF", {"sampling": {"temperature": 3.5}}),
                ("openbmb/MiniCPM5-2B-GGUF", {"think": {"reasoningEffort": "extreme"}}),
                ("openbmb/MiniCPM5-2B-GGUF", {"llama": {"flashAttn": "off", "kvCacheTypeV": "q8_0"}}),
                ("openbmb/MiniCPM5-2B-GGUF", {"llama": {"kvCacheTypeK": "q4_0"}}),
                ("openbmb/MiniCPM5-2B-GGUF", {"llama": {"noKvOffload": "yes"}}),
                ("openbmb/MiniCPM5-2B-GGUF", {"llama": {"drafter": "org/repo/../../secret.gguf"}}),
                ("openbmb/MiniCPM5-2B-GGUF", {"geniex": {"compute": "tpu"}}),
                ("openbmb/MiniCPM5-2B-GGUF", {"geniex": {"layers": 3}}),
            ]
            for key, patch_obj in invalid_cases:
                with self.assertRaises(ValueError, msg=f"Expected ValueError for {key}: {patch_obj}"):
                    store.upsert_profile(key, patch_obj)

            saved = store.upsert_profile("org/server", {"llama": {
                "parallel": 2, "cacheRam": 0, "cpuShare": 0.5, "idleSleep": 60, "extraOptions": "--threads-batch 8\n--no-warmup", "noKvOffload": True}})
            self.assertIs(saved["effective"]["llama"]["noKvOffload"], True)
            self.assertEqual((saved["effective"]["llama"]["parallel"], saved["effective"]["llama"]["cacheRam"]), (2, 0))
            saved_moe = store.upsert_profile("org/moe", {"llama": {"moeMode": "cpu_experts", "moeCacheMib": 2048, "nCpuMoe": 16}})
            self.assertEqual(saved_moe["effective"]["llama"], {"moeMode": "cpu_experts", "moeCacheMib": 2048, "nCpuMoe": 16})
            auto_moe = store.upsert_profile("org/moe", {"llama": {"moeMode": "auto"}})
            self.assertNotIn("moeMode", auto_moe["effective"]["llama"])
            with self.assertRaises(ValueError):
                store.upsert_profile("org/moe", {"llama": {"moeMode": "invalid"}})
            with self.assertRaises(ValueError):
                store.upsert_profile("org/moe", {"llama": {"nCpuMoe": 999}})
            with self.assertRaises(ValueError):
                store.upsert_profile("org/moe", {"llama": {"moeCacheMib": -1}})
            for refused in ("--port 1", "--hf-repo a/b", "-m x.gguf", "--no-offline", "--cors-origins *", "threads 8"):
                with self.assertRaises(ValueError, msg=refused):
                    store.upsert_profile("org/server", {"llama": {"extraOptions": refused}})

            chosen = "org/repo-DFlash-GGUF/repo-dflash-Q8_0.gguf"
            for value in ("off", "ngram-simple", chosen):
                saved = store.upsert_profile("org/model", {"llama": {"drafter": value}})
                self.assertEqual(saved["effective"]["llama"]["drafter"], value)
            cleared = store.upsert_profile("org/model", {"llama": {"drafter": None}})
            self.assertFalse((cleared["effective"].get("llama") or {}).get("drafter"))
            saved = store.upsert_profile("org/model", {"geniex": {"compute": "gpu", "powerMode": "balanced"}})
            self.assertEqual(saved["effective"]["geniex"], {"compute": "gpu", "powerMode": "balanced"})
            saved = store.upsert_profile("org/model", {"geniex": {"compute": None, "powerMode": "balanced"}})
            self.assertEqual(saved["effective"]["geniex"], {"powerMode": "balanced"})

            # Split incompatible combo across base + variant is also rejected
            store.upsert_profile("openbmb/MiniCPM5-2B-GGUF", {"llama": {"flashAttn": "off"}})
            with self.assertRaises(ValueError):
                store.upsert_profile("openbmb/MiniCPM5-2B-GGUF:Q8_0", {"llama": {"kvCacheTypeV": "q8_0"}})


class AdapterAndProxyProfileTests(unittest.TestCase):
    def test_llamacpp_launch_flags_auto_fa_disclosures_and_external_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = LlamaCppAdapter(
                mode="cuda",
                gguf_store=GgufModelStore(catalog_path=root / "gguf.json"),
                hf_cache_dir=root / "hf",
            )
            adapter._supports_reasoning_flag = True
            adapter._supports_reasoning_budget = True
            adapter._supports_flash_attn = True
            adapter._supports_kv_type_k = True
            adapter._supports_kv_type_v = True
            adapter._help_text = "--reasoning-effort LEVEL"

            # kvCacheTypeV='q8_0' with unset flashAttn auto-enables -fa on
            _, preset, _ = adapter._build_launch_command(
                binary=r"C:\Apps\llama.exe",
                entry={"entryPath": str(root / "m.gguf"), "mmprojPath": None},
                host="127.0.0.1",
                port=18182,
                ctx_len=8192,
                gpu_layers=99,
                threads=8,
                model="openbmb/MiniCPM5-2B-GGUF:Q8_0",
                profile={
                    "think": {"reasoningBudget": 1024, "reasoningEffort": "low"},
                    "llama": {"kvCacheTypeK": "q8_0", "kvCacheTypeV": "q8_0"},
                },
            )
            for line in ("flash-attn = on", "cache-type-k = q8_0", "cache-type-v = q8_0", "reasoning-budget = 1024", "reasoning-effort = low",
                         "ctx-size = 8192", "gpu-layers = 99"):
                self.assertIn(f"\n{line}\n", preset)
            cmd_server, preset_server, _ = adapter._build_launch_command(
                binary=r"C:\Apps\llama.exe", entry={"entryPath": str(root / "m.gguf")}, host="127.0.0.1", port=18182,
                ctx_len=8192, gpu_layers=None, threads=8, model="org/m:Q8_0",
                profile={"llama": {"parallel": 2, "idleSleep": 60, "extraOptions": "--threads 4\n--no-warmup"}},
            )
            for line in ("parallel = 2", "kv-unified = true", "sleep-idle-seconds = 60", "threads = 4", "no-warmup = true"):
                self.assertIn(f"\n{line}\n", preset_server)
            self.assertEqual(cmd_server[cmd_server.index("--cors-origins") + 1], "localhost")

            # Left unset, llama serve picks the context (model's own) and places GPU layers itself (--fit).
            _, auto_preset, _ = adapter._build_launch_command(
                binary=r"C:\Apps\llama.exe",
                entry={"entryPath": str(root / "m.gguf"), "mmprojPath": None},
                host="127.0.0.1",
                port=18182,
                ctx_len=0,
                gpu_layers=None,
                threads=8,
                model="openbmb/MiniCPM5-2B-GGUF:Q8_0",
            )
            self.assertNotIn("ctx-size", auto_preset)
            self.assertNotIn("gpu-layers", auto_preset)

            # Chat on NVIDIA: llama serve fits the model's own context and places the layers.
            gib = 1024**3
            env = {
                "memory": {"availBytes": 32 * gib, "totalBytes": 64 * gib},
                "gpus": [{"vendor": "nvidia", "totalVramBytes": 12 * gib, "freeVramBytes": 10.5 * gib}],
                "cpu": {"physicalCores": 8},
            }

            def chat_launch(size_gib: float, meta: dict, profile: dict | None = None):  # noqa: ANN202
                entry = {"name": "org/M-GGUF", "precision": "Q4_K_M", "sizeBytes": int(size_gib * gib), "ggufMeta": meta}
                return adapter._compute_launch_params(entry, env, profile=profile)

            small = {"architecture": "llama", "blockCount": 28, "headCountKv": 2, "headDimK": 128, "contextLength": 131072}
            self.assertEqual(chat_launch(2.5, small)[:2], (0, None))
            # A saved size still wins, clamped to the model's maximum.
            self.assertEqual(chat_launch(2.5, small, {"contextSize": 8192, "llama": {"gpuLayers": 20}})[:2], (8192, 20))
            self.assertEqual(chat_launch(2.5, small, {"contextSize": 500_000})[0], 131072)
            # Too big for the GPU at any context: a useful one, not llama's 4K minimum.
            self.assertEqual(chat_launch(14, small)[:2], (16384, None))
            # Kept in system RAM, the conversation is sized to what fits there.
            self.assertEqual(chat_launch(2.5, small, {"llama": {"noKvOffload": True}})[0], 131072)
            # Chat on CPU: llama serve does not shrink the context, so the app picks the most of the model's own that fits RAM.
            adapter.mode, adapter.runtime_id = "cpu", "llama-cpu"
            self.assertEqual(chat_launch(2.5, small)[0], 131072)
            env["memory"] = {"availBytes": 6 * gib, "totalBytes": 8 * gib}
            self.assertEqual(chat_launch(2.5, small)[0], 49152)
            adapter.mode, adapter.runtime_id = "cuda", "llama-cuda"

            # Think unsupported (LFM3-VL) disables think and discloses if requested
            req = adapter.build_chat_request(
                model="LiquidAI/LFM3-VL-2B-GGUF:Q8_0",
                api_messages=[{"role": "user", "content": "hi"}],
                enable_think=True,
                max_tokens=512,
                profile={
                    "sampling": {"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1},
                    "think": {"supported": False},
                },
            )
            self.assertNotIn("chat_template_kwargs", req["payload"])
            self.assertEqual(req["fallbackPayload"]["temperature"], 0.1)
            self.assertEqual(req["fallbackPayload"]["top_k"], 50)
            self.assertTrue(any("unsupported" in d.lower() for d in req["disclosures"]))

            # External server is never restarted and discloses unapplied launch settings
            with patch.object(adapter, "_probe_health", return_value=(True, True, ["ext-model"])):
                prep = adapter.prepare_model(
                    "ext-model",
                    profile={"contextSize": 16384, "llama": {"kvCacheTypeV": "q8_0"}},
                )
            self.assertTrue(prep["externalServer"])
            self.assertFalse(prep["switched"])
            self.assertTrue(any("external" in d.lower() and "contextSize" in d for d in prep["disclosures"]))

    def test_geniex_sampler_verification_and_disclosures(self) -> None:
        full_yaml = (
            "components:\n"
            "  schemas:\n"
            "    OtherSchema:\n"
            "      properties:\n"
            "        id:\n"
            "          type: string\n"
            "    ChatCompletionRequest:\n"
            "      properties:\n"
            "        model:\n"
            "          type: string\n"
            "        temperature:\n"
            "          type: number\n"
            "        top_p:\n"
            "          type: number\n"
            "        top_k:\n"
            "          type: integer\n"
            "        min_p:\n"
            "          type: number\n"
            "        repetition_penalty:\n"
            "          type: number\n"
            "        presence_penalty:\n"
            "          type: number\n"
        )
        restricted_yaml = (
            "components:\n"
            "  schemas:\n"
            "    ChatCompletionRequest:\n"
            "      properties:\n"
            "        temperature:\n"
            "          type: number\n"
            "        top_p:\n"
            "          type: number\n"
            "        top_k:\n"
            "          type: integer\n"
        )
        self.assertEqual(_parse_swagger_yaml_samplers(full_yaml), GENIEX_SUPPORTED_SAMPLERS)
        restricted_samplers = _parse_swagger_yaml_samplers(restricted_yaml)
        self.assertEqual(restricted_samplers, ("temperature", "top_p", "top_k"))

        # GenieX GGUF chat uses the most of the model's own context that fits free memory, once per model.
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"GENIEX_DATADIR": tmp}):
            folder = Path(tmp) / "models" / "org" / "M-GGUF"
            folder.mkdir(parents=True)
            own_output = b"\x0d\0\0\0\0\0\0\0output.weight"
            (folder / "M-Q4_0.gguf").write_bytes(own_output.ljust(1024, b"0"))
            gx_fit = GenieXAdapter(hf_cache_dir=Path(tmp) / "hf")
            meta = {"architecture": "llama", "blockCount": 28, "headCountKv": 2, "headDimK": 128, "contextLength": 131072}
            with (
                patch.object(gx_fit, "_find_cached_model", return_value={"name": "org/M-GGUF", "runtime": "llama_cpp"}),
                patch("app.runtimes.geniex_adapter.read_gguf_metadata", return_value=meta),
                patch("app.runtimes.geniex_adapter.get_memory_info", return_value={"availBytes": 32 * 1024**3, "totalBytes": 64 * 1024**3}),
            ):
                gx_fit.prepare_model("org/M-GGUF:Q4_0")
                self.assertEqual(gx_fit.effective_context_tokens(model="org/M-GGUF:Q4_0"), 131072)
                # A vision model's projector is loaded with it and counts toward the memory used.
                (folder / "M-F16-mmproj.gguf").write_bytes(b"0" * 2048)
                with patch("app.runtimes.geniex_adapter.estimate_llama_fit", wraps=estimate_llama_fit) as fit:
                    gx_fit._fit_context("org/M-GGUF:Q4_0")
                self.assertEqual(fit.call_args.args[0], 1024 + 2048)
                # GenieX leaves the projector out for a model it runs as text only.
                self.assertEqual(geniex_load_bytes(folder / "M-Q4_0.gguf", "org/M-GGUF", "llm"), 1024)
                # A model without an output layer of its own takes more than its file on the NPU.
                (folder / "M-Q8_0.gguf").write_bytes(b"0" * 1024)
                self.assertEqual(geniex_load_bytes(folder / "M-Q8_0.gguf", "org/M-GGUF", "llm"), 1024 + 512 * 1024**2)
                # Running on the GPU or CPU instead needs more working space.
                need = {
                    unit: estimate_llama_fit(1024, runtime_id="llama-cpu", avail_phys_bytes=1, total_phys_bytes=1,
                                             context_length=16384, geniex_compute=unit)["estimatedNeedBytes"]
                    for unit in ("npu", "gpu", "cpu")
                }
                self.assertGreater(need["gpu"], need["npu"])
                # The graphics chip cannot hold a KV cache over about 2 GB, so the automatic context stays below that.
                granite = {"architecture": "granite", "blockCount": 40, "headCountKv": 8, "headDimK": 64, "contextLength": 131072}
                with patch("app.runtimes.geniex_adapter.read_gguf_metadata", return_value=granite):
                    self.assertEqual(gx_fit._fit_context("org/M-GGUF:Q4_0", {"geniex": {"compute": "gpu"}}), 24576)
                    self.assertEqual(gx_fit._fit_context("org/M-GGUF:Q4_0"), 131072)
                self.assertGreater(need["cpu"], need["npu"])
                # So does a drafter: its file plus working space.
                drafter = Path(tmp) / "hf" / "models--org--M-MTP-GGUF" / "snapshots" / "a" / "M-MTP-Q8_0.gguf"
                drafter.parent.mkdir(parents=True)
                drafter.write_bytes(b"0" * 512)
                chosen = {"llama": {"drafter": "org/M-MTP-GGUF/M-MTP-Q8_0.gguf"}}
                with patch("app.runtimes.geniex_adapter.estimate_llama_fit", wraps=estimate_llama_fit) as fit:
                    gx_fit._fit_context("org/M-GGUF:Q4_0", chosen)
                self.assertEqual(fit.call_args.args[0], 1024 + 2048 + 512 + 256 * 1024**2)
                self.assertEqual(gx_fit.effective_context_tokens(model="org/M-GGUF:Q4_0", profile={"contextSize": 16384}), 16384)
                # Switching models: the one still loaded makes room, so the next is sized by the memory free without it.
                gx_fit._fitted_ctx.clear()
                idle = {"availBytes": 32 * 1024**3, "totalBytes": 64 * 1024**3}
                with (
                    patch.object(gx_fit, "get_status", side_effect=lambda: setattr(gx_fit, "_idle_memory", idle)),
                    patch("app.runtimes.geniex_adapter.get_memory_info", return_value=dict(idle, availBytes=8 * 1024**3)),
                ):
                    gx_fit.prepare_model("org/M-GGUF:Q4_0")
                self.assertEqual(gx_fit.effective_context_tokens(model="org/M-GGUF:Q4_0"), 131072)
            # Each installed quant reports its own file size (the Models panel shows one row per quant).
            listed = [{"name": "org/M-GGUF", "type": "vlm", "precisions": ["Q4_0"], "sizeBytes": 3072}]
            with (
                patch("app.runtimes.geniex_adapter.find_geniex_binary", return_value="geniex.exe"),
                patch("app.runtimes.geniex_adapter.geniex_list_installed_models", return_value=listed),
            ):
                variants = gx_fit.list_installed_models()[0]["variants"]
            self.assertEqual(variants["Q4_0"], {"id": "org/M-GGUF:Q4_0", "sizeBytes": 1024, "loadBytes": 1024 + 2048, "ggufMeta": {}})

        no_drafters = tempfile.TemporaryDirectory()
        self.addCleanup(no_drafters.cleanup)
        gx = GenieXAdapter(hf_cache_dir=Path(no_drafters.name))
        gx._supported_samplers_cache = GENIEX_SUPPORTED_SAMPLERS
        req = gx.build_chat_request(
            model="unsloth/Qwen3.5-4B-GGUF:Q4_0",
            api_messages=[{"role": "user", "content": "hi"}],
            enable_think=False,
            max_tokens=512,
            profile={
                "sampling": {
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 20,
                    "min_p": 0.0,
                    "presence_penalty": 1.5,
                    "repeat_penalty": 1.1,
                },
            },
        )
        self.assertEqual(req["payload"]["repetition_penalty"], 1.1)
        self.assertNotIn("repeat_penalty", req["payload"])
        self.assertEqual(req["disclosures"], [])
        self.assertEqual(req["fallbackPayload"]["temperature"], 0.7)
        self.assertEqual(req["fallbackPayload"]["top_p"], 0.8)
        self.assertEqual(req["fallbackPayload"]["presence_penalty"], 1.5)
        self.assertNotIn("top_k", req["fallbackPayload"])

        gx_restricted = GenieXAdapter()
        gx_restricted._supported_samplers_cache = restricted_samplers
        req_r = gx_restricted.build_chat_request(
            model="qualcomm/Qwen3-0.6B:W4A16",
            api_messages=[{"role": "user", "content": "hi"}],
            enable_think=False,
            max_tokens=512,
            profile={"sampling": {"temperature": 0.7, "top_p": 0.8, "min_p": 0.0, "repeat_penalty": 1.0}},
        )
        self.assertNotIn("min_p", req_r["payload"])
        self.assertNotIn("repetition_penalty", req_r["payload"])
        self.assertTrue(any("min_p" in d and "repeat_penalty" in d for d in req_r["disclosures"]))

        prep = gx.prepare_model(
            "qualcomm/Qwen3-0.6B:W4A16",
            profile={"contextSize": 8192, "llama": {"gpuLayers": 99}, "think": {"reasoningBudget": 1024}},
        )
        self.assertGreaterEqual(len(prep["disclosures"]), 3)

    def test_http_profiles_api_and_forced_400_422_fallback_preserving_sampling(self) -> None:
        upstream_state = {"mode": 400, "requests": []}

        class MockUpstream(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                pass

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                elif self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "openbmb/MiniCPM5-2B-GGUF:Q8_0"}]}).encode("utf-8")
                elif self.path == "/props":
                    body = json.dumps({"default_generation_settings": {"n_ctx": 8192}}).encode("utf-8")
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
                upstream_state["requests"].append(body)

                if "chat_template_kwargs" in body or "top_k" in body:
                    err = json.dumps({"error": "Unsupported field"}).encode("utf-8")
                    self.send_response(upstream_state["mode"])
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"choices":[{"delta":{"content":"def ok(): pass"},"finish_reason":"stop"}]}\n\n')
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        up_srv = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
        threading.Thread(target=up_srv.serve_forever, daemon=True).start()
        llama_url = f"http://127.0.0.1:{up_srv.server_port}"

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
                session_token="tok-prof-test",
            )
            server, svc = create_http_server(port=0, services=svc)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            app_url = f"http://127.0.0.1:{server.server_port}"
            headers = {"X-Session-Token": "tok-prof-test", "Content-Type": "application/json"}

            try:
                # Save base + variant profiles via HTTP API
                for key, prof in (
                    ("openbmb/MiniCPM5-2B-GGUF", {"systemPrompt": "Use type hints.", "sampling": {"top_k": 20}}),
                    ("openbmb/MiniCPM5-2B-GGUF:Q8_0", {"sampling": {"temperature": 0.25}}),
                ):
                    req = urllib.request.Request(
                        f"{app_url}/api/profiles",
                        data=json.dumps({"key": key, "profile": prof}).encode("utf-8"),
                        method="POST",
                        headers=headers,
                    )
                    with urllib.request.urlopen(req) as resp:
                        self.assertEqual(resp.status, 200)

                # Test forced 400 and 422 fallback chains preserve temperature & top_p and disclose dropped top_k
                for status_code in (400, 422):
                    upstream_state["mode"] = status_code
                    upstream_state["requests"].clear()
                    chat_req = urllib.request.Request(
                        f"{app_url}/api/chat",
                        data=json.dumps({"model": "openbmb/MiniCPM5-2B-GGUF:Q8_0", "prompt": "Write fn"}).encode("utf-8"),
                        method="POST",
                        headers=headers,
                    )
                    with urllib.request.urlopen(chat_req) as resp:
                        sse_body = resp.read().decode("utf-8")
                    self.assertIn("event: budget", sse_body)
                    self.assertIn("top_k", sse_body)
                    self.assertIn("def ok(): pass", sse_body)
                    final_req = upstream_state["requests"][-1]
                    self.assertEqual(final_req["temperature"], 0.25)
                    self.assertEqual(final_req["top_p"], 0.95)
                    self.assertIn("Use type hints.", final_req["messages"][0]["content"])

                # Delete variant via REST DELETE
                del_req = urllib.request.Request(
                    f"{app_url}/api/profiles/{urllib.parse.quote('openbmb/MiniCPM5-2B-GGUF:Q8_0', safe='')}",
                    method="DELETE",
                    headers={"X-Session-Token": "tok-prof-test"},
                )
                with urllib.request.urlopen(del_req) as resp:
                    del_res = json.loads(resp.read().decode("utf-8"))
                self.assertTrue(del_res["removed"])
                self.assertEqual(del_res["scope"], "variant")
                self.assertEqual(del_res["resolved"]["effective"]["systemPrompt"], "Use type hints.")
            finally:
                server.shutdown()
                server.server_close()
                up_srv.shutdown()
                up_srv.server_close()


if __name__ == "__main__":
    unittest.main()
