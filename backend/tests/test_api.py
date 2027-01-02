"""Comprehensive unit and HTTP integration tests for genie_chat_x."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from tests.support import IsolatedTestCase, start_app

from app.api.chat import (
    ConversationStore,
    ConversationStoreError,
    budget_context,
    compute_max_tokens,
)
from app.api.files import FileExtractionError, extract_file_text
from app.api.model_catalog import (
    _classify_gguf_compatibility,
    _classify_llama_gguf_compatibility,
    _detect_quant_tag,
    recommend_hf_model,
    recommended_drafter,
    recommended_precision,
    search_hf_gguf,
)
from app.api.models import (
    ModelActionError,
    PullJobManager,
    analyze_hf_siblings,
    estimate_memory_fit,
    list_aihub_models,
    parse_aihub_table,
    parse_geniex_list_json,
    remove_model_variant,
)
from app.api.search import (
    NoSearchResultsError,
    SearchConfigStore,
    SearchError,
    distill_search_query,
    extract_keywords,
    run_search,
    sanitize_search_query,
    search_tavily,
)


def _build_docx(paragraphs: list[str]) -> bytes:
    p_xml = "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in paragraphs)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{p_xml}</w:body></w:document>"
    ).encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def _build_pdf(text: str | None) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET\n".encode("ascii") if text else b""
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n"
        ),
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
            + stream
            + b"endstream endobj\n"
        ),
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


class FileExtractorTests(IsolatedTestCase):
    def test_extracts_text_docx_and_selectable_pdf(self) -> None:
        self.assertEqual(extract_file_text("a.txt", b"hello\r\nworld")["text"], "hello\nworld")
        self.assertEqual(extract_file_text("a.docx", _build_docx(["Clause 1"]))["text"], "Clause 1")
        pdf = _build_pdf("Qualcomm GenieX PDF")
        self.assertIn("Qualcomm GenieX PDF", str(extract_file_text("a.pdf", pdf)["text"]))

    def test_rejects_empty_scanned_pdf(self) -> None:
        empty_pdf = _build_pdf(None)
        with self.assertRaises(FileExtractionError) as ctx:
            extract_file_text("scan.pdf", empty_pdf)
        self.assertIn("scanned", str(ctx.exception).lower())

    def test_rejects_unsupported_and_empty_text(self) -> None:
        with self.assertRaises(FileExtractionError):
            extract_file_text("bad.exe", b"MZ")
        with self.assertRaises(FileExtractionError):
            extract_file_text("empty.txt", b"   \n  ")

    def test_extracts_valid_image_and_rejects_corrupt_image(self) -> None:
        png_bytes = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 32)
        res = extract_file_text("photo.png", png_bytes)
        self.assertEqual(res["kind"], "image")
        self.assertTrue(str(res["dataUrl"]).startswith("data:image/png;base64,"))
        with self.assertRaises(FileExtractionError):
            extract_file_text("bad.png", b"not-a-png")


class SearchTests(IsolatedTestCase):
    def test_sanitizes_sensitive_values_and_fails_closed(self) -> None:
        query = (
            "Find docs for api_key=sk-12345678901234567890 "
            "Authorization: Bearer supersecretvalue https://person:pass@example.com "
            "alice@example.com +1 (206) 555-0199 203.0.113.8 2001:db8::1 "
            r"C:\Users\alice\Documents\private.txt Qwen 4B"
        )
        sanitized = sanitize_search_query(query)
        self.assertNotIn("sk-12345678901234567890", sanitized)
        self.assertNotIn("supersecretvalue", sanitized)
        self.assertNotIn("person:pass", sanitized)
        self.assertNotIn("alice@example.com", sanitized)
        self.assertNotIn("555-0199", sanitized)
        self.assertNotIn("203.0.113.8", sanitized)
        self.assertNotIn("2001:db8::1", sanitized)
        self.assertNotIn(r"C:\Users\alice", sanitized)
        self.assertIn("Qwen 4B", sanitized)

        with self.assertRaises(SearchError):
            sanitize_search_query("alice@example.com")

    def test_distills_query_and_validates_config_store(self) -> None:
        self.assertEqual(
            distill_search_query("search for a ai chat app that uses qualcomm geniex"),
            "ai chat app qualcomm geniex",
        )
        self.assertEqual(
            distill_search_query('search to answer "meaning of life>'),
            "meaning life",
        )
        self.assertEqual(extract_keywords("What is Snapdragon X NPU?"), ["snapdragon", "npu"])

        with tempfile.TemporaryDirectory() as tmp:
            store = SearchConfigStore(Path(tmp) / "search.json")
            pub = store.update({
                "defaultProvider": "searxng",
                "searxngUrl": "http://127.0.0.1:8080/",
                "tavilyApiKey": "tvly-secret-123",
                "maxResults": 4,
            })
            self.assertEqual(pub["defaultProvider"], "searxng")
            self.assertEqual(pub["searxngUrl"], "http://127.0.0.1:8080")
            self.assertTrue(pub["hasTavilyApiKey"])
            self.assertNotIn("tvly-secret-123", json.dumps(pub))
            raw_config = (Path(tmp) / "search.json").read_text(encoding="utf-8")
            self.assertNotIn("tvly-secret-123", raw_config)

            with self.assertRaises(SearchError):
                store.update({"searxngUrl": "file:///etc/passwd"})

        with tempfile.TemporaryDirectory() as tmp:
            legacy_path = Path(tmp) / "search.json"
            legacy_path.write_text('{"defaultProvider":"auto"}', encoding="utf-8")
            legacy_store = SearchConfigStore(legacy_path)
            self.assertEqual(legacy_store.get_public()["defaultProvider"], "ddgs")
            self.assertFalse(legacy_store.get_raw()["includeWikipedia"])

    def test_search_provider_selection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SearchConfigStore(Path(tmp) / "search.json")
            self.assertEqual(store.get_raw()["defaultProvider"], "ddgs")
            self.assertFalse(store.get_raw()["includeWikipedia"])
            wiki_hits = [
                {
                    "title": "Qualcomm Snapdragon — Wikipedia",
                    "url": "https://en.wikipedia.org/wiki/Qualcomm_Snapdragon",
                    "snippet": "Mobile and PC SoCs.",
                    "source": "wikipedia",
                }
            ]
            ddgs_hits = [
                {
                    "title": "GenieX Chat Android",
                    "url": "https://aihub.qualcomm.com/apps/geniex_chat_android",
                    "snippet": "Official GenieX chat app.",
                    "source": "google",
                }
            ]

            with (
                patch("app.api.search.search_ddgs_backend", return_value=ddgs_hits) as mock_ddgs,
                patch("app.api.search.search_wikipedia", return_value=[]),
            ):
                ddgs_res = run_search("qualcomm geniex", config_store=store, provider_override="ddgs")
            self.assertEqual(ddgs_res["provider"], "ddgs")
            self.assertEqual(mock_ddgs.call_args.kwargs.get("backend"), "auto")

            store.update({"includeWikipedia": True})
            with (
                patch("app.api.search.search_ddgs_backend", return_value=ddgs_hits) as mock_ddgs,
                patch("app.api.search.search_wikipedia", return_value=wiki_hits),
            ):
                res = run_search("search for qualcomm geniex", config_store=store, provider_override="auto")
            self.assertEqual(res["provider"], "ddgs")
            self.assertEqual(len(res["results"]), 2)
            self.assertEqual(mock_ddgs.call_count, 1)

            with patch("app.api.search.search_ddgs_backend", side_effect=SearchError("upstream down")) as mock_ddgs:
                with self.assertRaises(SearchError):
                    run_search("qualcomm", config_store=store, provider_override="auto")
            self.assertEqual(mock_ddgs.call_count, 1)

            question = "what is the newest geniex chat release for snapdragon laptops this year"
            with (
                patch(
                    "app.api.search.search_ddgs_backend",
                    side_effect=[SearchError("google failed: No results found."), [], ddgs_hits],
                ) as mock_ddgs,
                patch("app.api.search.search_wikipedia", return_value=[]),
            ):
                fb = run_search(question, config_store=store, provider_override="google_free")
            self.assertEqual([c.kwargs.get("backend") for c in mock_ddgs.call_args_list], ["google", "google", "auto"])
            self.assertLessEqual(len(mock_ddgs.call_args_list[1].args[0].split()), 5)
            self.assertEqual((fb["provider"], fb["fallbackFrom"]), ("ddgs", "google_free"))
            self.assertTrue(any("DDGS (auto-meta) instead" in w for w in fb["warnings"]))

            with (
                patch("app.api.search.search_ddgs_backend", side_effect=SearchError("No results found.")),
                patch("app.api.search.search_wikipedia", return_value=[]),
            ):
                with self.assertRaises(NoSearchResultsError):
                    run_search(question, config_store=store, provider_override="google_free")

            with (
                patch("app.api.search.search_searxng", return_value=[]) as mock_searx,
                patch("app.api.search.search_ddgs_backend") as mock_ddgs,
            ):
                with self.assertRaises(NoSearchResultsError):
                    run_search(question, config_store=store, provider_override="searxng")
            self.assertEqual(mock_searx.call_count, 2)
            mock_ddgs.assert_not_called()

            store.update({"includeWikipedia": False})
            with patch("app.api.search.search_ddgs_backend", side_effect=SearchError("upstream down")):
                with self.assertRaises(SearchError):
                    run_search("qualcomm", config_store=store, provider_override="ddgs")
            store.update({"includeWikipedia": True})

            with patch(
                "app.api.search.search_searxng",
                return_value=[{"title": "SearX", "url": "https://s.example/1", "snippet": "ok", "source": "searxng"}],
            ):
                sx = run_search("snapdragon", config_store=store, provider_override="searxng")
            self.assertEqual(sx["results"][0]["source"], "searxng")

            raw_q = '"Snapdragon X" site:qualcomm.com'
            with patch(
                "app.api.search.search_searxng",
                return_value=[{"title": "Qualcomm", "url": "https://www.qualcomm.com/x", "snippet": "ok", "source": "searxng"}],
            ) as mock_sx:
                sx_raw = run_search(raw_q, config_store=store, provider_override="searxng", distill=False)
            self.assertEqual(mock_sx.call_args.args[0], raw_q)
            self.assertEqual(sx_raw["query"], raw_q)

    def test_tavily_provider(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SearchConfigStore(Path(tmp) / "search.json")
            # Cloud api.tavily.com requires an API key; local/custom proxies may omit it.
            with patch.dict("os.environ", {"TAVILY_API_KEY": ""}):
                with self.assertRaisesRegex(SearchError, "requires an API key"):
                    search_tavily(
                        "snapdragon",
                        endpoint_url="https://api.tavily.com/search",
                        api_key="",
                    )
                with patch("app.api.search.urllib.request.urlopen") as mock_urlopen:
                    mock_urlopen.return_value.__enter__.return_value.read.return_value = json.dumps(
                        {"results": [{"title": "Tav", "url": "https://t.example/1", "content": "ok"}]}
                    ).encode("utf-8")
                    keyless_results = search_tavily(
                        "snapdragon",
                        endpoint_url="http://127.0.0.1:9090/search",
                        api_key="",
                    )
            keyless_request = mock_urlopen.call_args.args[0]
            self.assertNotIn("api_key", json.loads(keyless_request.data))
            self.assertNotIn("Authorization", keyless_request.headers)
            self.assertEqual(keyless_results[0]["source"], "tavily")

            store.update({"tavilyUrl": "http://127.0.0.1:9090/search"})
            with patch(
                "app.api.search.search_tavily",
                return_value=[{"title": "Tav", "url": "https://t.example/1", "snippet": "ok", "source": "tavily"}],
            ):
                tv = run_search("snapdragon", config_store=store, provider_override="tavily")
            self.assertEqual(tv["results"][0]["source"], "tavily")


class ModelAdvisorTests(IsolatedTestCase):
    def test_parses_geniex_list_json_and_aihub_table(self) -> None:
        raw_json = json.dumps(
            [{"name": "qualcomm/Qwen3-0.6B", "size": 758855363, "runtime": "qairt", "type": "llm", "precisions": ["W4A16"]}]
        )
        parsed = parse_geniex_list_json(raw_json)
        self.assertEqual(parsed[0]["runtime"], "qairt")
        self.assertEqual(parsed[0]["precisions"], ["W4A16"])

        table = "\x1b[34m┌──────────────────────┬──────┐\x1b[0m\n│ qualcomm/Qwen3-4B    │ llm  │\n| qualcomm/Qwen3-0.6B  | llm  |\n└──────────────────────┴──────┘"
        self.assertEqual(
            parse_aihub_table(table),
            [
                {"name": "qualcomm/Qwen3-4B", "type": "llm"},
                {"name": "qualcomm/Qwen3-0.6B", "type": "llm"},
            ],
        )

        mock_proc = unittest.mock.Mock(returncode=0, stdout=table, stderr="")
        with (
            patch("app.api.model_catalog.subprocess.run", return_value=mock_proc) as mock_run,
            patch("app.api.model_catalog.get_memory_info", return_value={"availBytes": 8_000_000_000, "totalBytes": 16_000_000_000}),
        ):
            res = list_aihub_models(binary="geniex.exe")
        self.assertEqual(len(res["models"]), 2)
        self.assertEqual(mock_run.call_args.kwargs.get("encoding"), "utf-8")

    def test_hf_split_shards_projector_and_conservative_fit(self) -> None:
        siblings = [
            {"rfilename": "Q4_0/model-00001-of-00002.gguf", "size": 1_200_000_000},
            {"rfilename": "Q4_0/model-00002-of-00002.gguf", "size": 1_000_000_000},
            {"rfilename": "model-Q8_0.gguf", "size": 9_500_000_000},
            {"rfilename": "mmproj-model-f16.gguf", "size": 500_000_000},
            {"rfilename": "MTP/mtp-model-Q8_0.gguf", "size": 440_000_000},
            {"rfilename": "model-imatrix.gguf", "size": 6_000_000},
            {"rfilename": "mtp-model.gguf", "size": 440_000_000},
            {"rfilename": "model-Uncensored-LoRA.gguf", "size": 107_000_000},
            {"rfilename": "model-Repair-LoRA.gguf", "size": 4_000_000},
            {"rfilename": "recompute-20261205/gguf/model-Q8_0.gguf", "size": 9_500_000_000},
        ]
        res = analyze_hf_siblings(
            siblings,
            avail_bytes=9_000_000_000,
            total_bytes=16_000_000_000,
        )
        variants = {v["precision"]: v for v in res["variants"]}
        q4 = variants["Q4_0"]
        q8 = variants["Q8_0"]

        self.assertTrue(q4["isSplit"])
        self.assertEqual(q4["splitCount"], 2)
        self.assertEqual(q4["totalBytes"], 2_700_000_000)
        self.assertEqual(q4["compatibility"]["status"], "npu_recommended")
        self.assertEqual(q4["memoryFit"]["tier"], "comfortable")
        self.assertIn("context", q4["memoryFit"]["label"])  # GenieX rows show the context chat will use

        # GenieX runs Q8_0 on the Hexagon NPU too, ranked after Q4_0.
        self.assertEqual(q8["compatibility"]["status"], "npu_native")
        self.assertGreater(q8["compatibility"]["rank"], q4["compatibility"]["rank"])
        # GenieX loads the vision projector with the weights, so it counts toward the memory needed.
        text_only = analyze_hf_siblings(
            [x for x in siblings if "mmproj" not in x["rfilename"]], avail_bytes=9_000_000_000, total_bytes=16_000_000_000
        )
        q4_text = next(v for v in text_only["variants"] if v["precision"] == "Q4_0")
        self.assertGreaterEqual(q4["memoryFit"]["estimatedNeedBytes"] - q4_text["memoryFit"]["estimatedNeedBytes"], 500_000_000)
        self.assertEqual(q8["memoryFit"]["tier"], "exceeds")
        # MTP draft heads are neither variants nor extra shards.
        self.assertEqual(set(variants), {"Q4_0", "Q8_0"})  # no draft heads or imatrix data
        self.assertEqual(q8["splitCount"], 1)

        tight = estimate_memory_fit(6_200_000_000, 9_000_000_000, 16_000_000_000)
        self.assertEqual(tight["tier"], "tight")

        # On NVIDIA the Models tab rates against the whole GPU, not what a loaded model leaves free right now.
        gpu = {"vendor": "nvidia", "totalVramBytes": 8 * 1024**3, "freeVramBytes": 1 * 1024**3}
        cuda = analyze_hf_siblings(
            siblings,
            avail_bytes=9_000_000_000,
            total_bytes=16_000_000_000,
            runtime_id="llama-cuda",
            env_report={"gpus": [gpu]},
            model_context_length=8192,
        )
        cuda_q4 = next(v for v in cuda["variants"] if v["precision"] == "Q4_0")
        self.assertEqual(cuda_q4["memoryFit"]["tier"], "comfortable")
        self.assertIn("8K context", cuda_q4["memoryFit"]["label"])
        self.assertEqual(cuda_q4["codingFit"]["tier"], "exceeds")
        cuda_long = analyze_hf_siblings(
            siblings,
            avail_bytes=9_000_000_000,
            total_bytes=16_000_000_000,
            runtime_id="llama-cuda",
            env_report={"gpus": [gpu]},
            model_context_length=65_536,
        )
        self.assertEqual(next(v for v in cuda_long["variants"] if v["precision"] == "Q4_0")["codingFit"]["tier"], "comfortable")
        # A drafter takes its memory from the conversation: the fit beside it says so, and the one without it stays as it was.
        drafted = analyze_hf_siblings(
            siblings, avail_bytes=9_000_000_000, total_bytes=16_000_000_000, runtime_id="llama-cuda", env_report={"gpus": [gpu]},
            model_context_length=262_144, drafters=[{"id": "d", "memoryBytes": 1024**3}],
        )
        alone = next(v for v in drafted["variants"] if v["precision"] == "Q4_0")
        beside = alone["withDrafter"]["d"]["memoryFit"]
        self.assertEqual(beside["memoryBreakdown"]["drafterVramBytes"], 1024**3)
        self.assertEqual(beside["tier"], "comfortable")
        self.assertLess(beside["recommendedContext"], alone["memoryFit"]["recommendedContext"])
        # llama serve sets the vision projector's memory aside first, so a bigger one leaves less context.
        def cuda_fit(files: list[dict]) -> dict:
            res = analyze_hf_siblings(files, avail_bytes=9_000_000_000, total_bytes=16_000_000_000,
                                      runtime_id="llama-cuda", env_report={"gpus": [gpu]})
            return next(v for v in res["variants"] if v["precision"] == "Q4_0")["memoryFit"]
        big_projector = [dict(s, size=3_000_000_000) if "mmproj" in s["rfilename"] else s for s in siblings]
        self.assertLess(cuda_fit(big_projector)["recommendedContext"], cuda_fit(siblings)["recommendedContext"])
        # A mixture-of-experts model too big for the GPU is rated at the context the app loads it with.
        split = analyze_hf_siblings([{"rfilename": "M-Q4_K_M.gguf", "size": 17 * 1024**3}], avail_bytes=40 * 1024**3,
                                    total_bytes=64 * 1024**3, runtime_id="llama-cuda", repo_name="org/M-26B-A4B-GGUF", architecture="gemma4",
                                    env_report={"gpus": [{"vendor": "nvidia", "totalVramBytes": 12 * 1024**3}]})
        self.assertEqual(split["variants"][0]["memoryFit"]["recommendedContext"], 131_072)
        # So is an ordinary model that has to run partly from system RAM.
        dense = analyze_hf_siblings([{"rfilename": "M-Q4_K_M.gguf", "size": 14 * 1024**3}], avail_bytes=40 * 1024**3,
                                    total_bytes=64 * 1024**3, runtime_id="llama-cuda", repo_name="org/M-24B-GGUF",
                                    env_report={"gpus": [{"vendor": "nvidia", "totalVramBytes": 12 * 1024**3}]})
        dense_fit = dense["variants"][0]["memoryFit"]
        self.assertEqual((dense_fit["offloadMode"], dense_fit["recommendedContext"]), ("partial_offload", 16384))

        # On the CPU a model is rated at the context it loads with, not a fixed small one.
        on_cpu = analyze_hf_siblings([{"rfilename": "M-Q4_K_M.gguf", "size": 2 * 1024**3}], avail_bytes=40 * 1024**3,
                                     total_bytes=64 * 1024**3, runtime_id="llama-cpu", model_context_length=32768)
        self.assertEqual(on_cpu["variants"][0]["memoryFit"]["recommendedContext"], 32768)

        # A model whose longest context is a tight fit can still have plenty of room at 16K; a bigger one does not.
        shared = analyze_hf_siblings(
            [{"rfilename": "M-Q4_0.gguf", "size": 2 * 1024**3}, {"rfilename": "M-Q8_0.gguf", "size": 5 * 1024**3}],
            avail_bytes=8 * 1024**3, total_bytes=16 * 1024**3, runtime_id="geniex", model_context_length=32768,
            model_shape={"kvPerToken": 125_000, "fixedKvBytes": 0, "vocabSize": 131072, "embeddingParams": 1, "isMoe": 0},
        )
        self.assertEqual(
            {v["precision"]: (v["memoryFit"]["tier"], v["fitsUsableContext"]) for v in shared["variants"]},
            {"Q4_0": ("tight", True), "Q8_0": ("tight", False)},
        )

        # The 4 GiB runs leave 768 MiB for other allocations in addition to llama's 512 MiB target.
        def on_4gb(free_gib: float) -> dict:
            card = {"vendor": "nvidia", "totalVramBytes": 4 * 1024**3, "freeVramBytes": int(free_gib * 1024**3)}
            return analyze_hf_siblings([{"rfilename": "M-Q4_K_M.gguf", "size": int(2.3 * 1024**3)}], avail_bytes=9 * 1024**3,
                                       total_bytes=16 * 1024**3, runtime_id="llama-cuda", env_report={"gpus": [card]},
                                       model_context_length=16384)["variants"][0]["memoryFit"]
        self.assertEqual(on_4gb(3.5)["tier"], "comfortable")
        for free in (3.5, 0.5):  # Explore estimates capacity after the current model is unloaded.
            self.assertEqual(on_4gb(free)["memoryBreakdown"]["vramBudgetBytes"], 2816 * 1024**2)

    def test_drafter_recommendation_requires_repo_and_fit(self) -> None:
        def starts_with(context: int, mode: str = "full_gpu", **drafter: object) -> str | None:
            fit = {"tier": "comfortable", "offloadMode": "full_gpu", "recommendedContext": 48 * 1024}
            other = dict(fit, offloadMode=mode, recommendedContext=context)
            return recommended_drafter({"memoryFit": fit, "withDrafter": {"d": {"memoryFit": other}}}, [{"id": "d", "source": "model", **drafter}])
        self.assertEqual(starts_with(16 * 1024), "d")
        self.assertIsNone(starts_with(16 * 1024, source="declared", installed=True, automatic=True))  # not the model's own
        self.assertIsNone(starts_with(6 * 1024))
        self.assertIsNone(starts_with(16 * 1024, "partial_offload"))
        self.assertIsNone(starts_with(6 * 1024, installed=True, automatic=True))

    def test_quant_compatibility_and_ranking(self) -> None:
        for quant, rank in (("Q4_K_L", 2), ("UD-Q4_K_XL", 2), ("Q3_K_M", 3), ("UD-Q2_K_XL", 3), ("NVFP4", 2)):
            with self.subTest(quant=quant):
                self.assertEqual(_classify_llama_gguf_compatibility(quant, "llama-cuda")["rank"], rank)
        self.assertEqual(_classify_gguf_compatibility("Q3_K_L")["rank"], 3)
        self.assertEqual(_classify_gguf_compatibility("Q6_K_L")["rank"], 2)
        self.assertEqual(_classify_llama_gguf_compatibility("BF16", "llama-cuda")["status"], "heavy_or_unoptimized")
        self.assertEqual(_detect_quant_tag("LFM3-VL-2B-NVFP4.gguf"), "NVFP4")

    def test_quant_recommendation_and_measured_memory(self) -> None:
        # One version is suggested: Q4, or Q5 or Q6 when a long chat still fits beside it; never Q8 or a low-bit one.
        quants = [{"rfilename": f"M-{q}.gguf", "size": gib * 1024**3} for q, gib in
                  (("Q3_K_M", 7), ("Q4_K_M", 6), ("Q6_K", 7), ("Q8_0", 11))]
        card = {"gpus": [{"vendor": "nvidia", "totalVramBytes": 12 * 1024**3}]}
        def suggested(measured: dict | None = None) -> dict:
            return analyze_hf_siblings(quants, avail_bytes=32 * 1024**3, total_bytes=64 * 1024**3,
                                       runtime_id="llama-cuda", env_report=card, measured=measured)
        self.assertEqual([v["precision"] for v in suggested()["variants"] if v["recommended"]], ["Q4_K_M"])
        # Not when the vision file or too little context leaves no room, nor for old formats; removed ones are not listed.
        def picked(files: tuple, context: int = 32768) -> list[str]:
            res = analyze_hf_siblings([{"rfilename": f"{n}.gguf", "size": int(gib * 1024**3)} for n, gib in files],
                                      avail_bytes=32 * 1024**3, total_bytes=64 * 1024**3, runtime_id="llama-cuda",
                                      env_report=card, model_context_length=context)
            return [v["precision"] for v in res["variants"] if v["recommended"]]
        self.assertEqual(picked((("M-Q4_K_M", 5), ("M-Q8_0", 7.5), ("mmproj-F16", 1))), ["Q4_K_M"])
        self.assertEqual(picked((("M-Q4_K_M", 5), ("M-Q4_1", 6), ("M-Q4_0_4_4", 5), ("M-Q4_0_8_8", 5))), ["Q4_K_M"])
        # Too little room for a long chat beside Q6 or Q5 keeps it at Q4; the dynamic XL only when about the same size.
        many = (("M-Q4_K_S", 4.8), ("M-Q4_K_M", 5), ("M-UD-Q4_K_XL", 5.3), ("M-Q5_K_M", 5.8), ("M-Q6_K", 6.7),
                ("M-UD-Q6_K_XL", 7.9), ("M-Q8_0", 8.5), ("M-UD-Q8_K_XL", 9))
        self.assertEqual(picked(many, 131072), ["UD-Q4_K_XL"])
        self.assertEqual(picked(tuple((n, gib / 4) for n, gib in many), 131072), ["Q6_K"])
        # When only low-bit versions fit, none is suggested.
        self.assertEqual(picked((("M-UD-IQ2_XXS", 7), ("M-Q4_K_M", 60))), [])
        # A small model steps up sooner than a big one, and never down to Q4_K_S.
        def level(precision: str, context: int) -> dict:
            return {"precision": precision, "modelBytes": 1, "memoryFit": {"tier": "comfortable", "recommendedContext": context}}
        sizes = [level("Q6_K", 48_000), level("Q4_K_M", 69_000)]
        short = [level("Q4_K_S", 25_000), level("Q4_K_M", 23_000)]
        for billions, wanted in ((2, ["Q6_K", "Q4_K_M"]), (8, ["Q4_K_M", "Q4_K_S"])):
            self.assertEqual([recommended_precision(v, runtime_id="llama-cuda", gpu_total_bytes=4 * 1024**3,
                                                    model_context=131072, param_billions=billions) for v in (sizes, short)], wanted)
        # Prefer Q4_0 if the K quant cannot leave usable context on the GPU.
        close = [level("Q4_K_M", 8192), level("Q4_0", 16384)]
        for v in close:
            v["memoryFit"]["offloadMode"] = "full_gpu"
        self.assertEqual(recommended_precision(close, runtime_id="llama-cuda", gpu_total_bytes=4 * 1024**3), "Q4_0")
        # llama's measured memory replaces the estimate for a downloaded version.
        q8 = next(v for v in suggested({"Q8_0": lambda ctx: 9 * 1024**3})["variants"] if v["precision"] == "Q8_0")
        self.assertEqual((q8["measured"], q8["memoryFit"]["estimatedNeedBytes"]), (True, 9 * 1024**3))

    def test_search_hf_gguf_supports_empty_query_sort_and_filters_companions(self) -> None:
        fake_rows = [
            {
                "id": "unsloth/Qwen3-30B-A3B-GGUF",
                "downloads": 50000,
                "likes": 420,
                "gated": False,
                "private": False,
                "lastModified": "2026-04-01T00:00:00.000Z",
                "gguf": {"architecture": "qwen3moe", "total": 30_000_000_000, "context_length": 40960},
                "siblings": [{"rfilename": "Qwen3-30B-A3B-Q4_K_M.gguf"}],
            },
            {
                "id": "someone/Qwen3-DFlash-GGUF",
                "downloads": 1000,
                "likes": 10,
                "gated": False,
                "gguf": {"architecture": "dflash"},
                "siblings": [{"rfilename": "qwen3-dflash-Q8_0.gguf"}],
            },
            {
                "id": "someone/Only-Projector-GGUF",
                "downloads": 500,
                "likes": 5,
                "gated": False,
                "gguf": {"architecture": "clip"},
                "siblings": [{"rfilename": "mmproj-f16.gguf"}],
            },
        ]
        with patch("app.api.model_catalog._hf_get_json", return_value=fake_rows) as mock_get:
            rows = search_hf_gguf("", sort="last_modified")
        url = mock_get.call_args.args[0]
        self.assertIn("sort=lastModified", url)
        self.assertNotIn("search=", url)
        self.assertEqual([r["id"] for r in rows], ["unsloth/Qwen3-30B-A3B-GGUF"])
        self.assertTrue(rows[0]["isMoe"])
        self.assertEqual(rows[0]["parameters"], 30_000_000_000)
        self.assertEqual(rows[0]["contextLength"], 40960)
        self.assertEqual(rows[0]["architecture"], "qwen3moe")
        with self.assertRaises(ModelActionError):
            search_hf_gguf("qwen", sort="bogus")

    def test_family_selection_by_generation_popularity_and_fit(self) -> None:
        # Choosing a family recommends its largest official model that fits, not a bigger or more popular remix.
        def repo(repo_id: str, base: str, billions: float, downloads: int, *files: str) -> dict:
            return {
                "id": repo_id, "downloads": downloads, "gated": False, "private": False, "createdAt": "2026-04-01T00:00:00.000Z",
                "pipeline_tag": "text-generation", "tags": [f"base_model:quantized:{base}"],
                "gguf": {"architecture": "gemma4", "total": int(billions * 1e9), "context_length": 131072},
                "siblings": [{"rfilename": f} for f in files],
            }
        family = [
            repo("someone/gemma-4-12b-remix-GGUF", "someone/gemma-4-12b-remix", 12, 900_000, "g-Q4_K_M.gguf"),
            repo("unsloth/gemma-4-31B-it-GGUF", "google/gemma-4-31B-it", 31, 500_000, "g-Q4_K_M.gguf"),
            repo("unsloth/gemma-4-12b-it-GGUF", "google/gemma-4-12b-it", 12, 400_000, "g-Q4_K_M.gguf", "mtp-gemma-4-12b-it.gguf"),
            repo("unsloth/gemma-4-E2B-it-GGUF", "google/gemma-4-E2B-it", 5, 450_000, "g-Q4_K_M.gguf"),
        ]
        variant = {"precision": "Q4_K_M", "recommended": True,
                   "memoryFit": {"tier": "comfortable", "offloadMode": "full_gpu", "recommendedContext": 65536}}
        def recommend(rows: list[dict], gib: int, variant: dict = variant) -> dict:
            env = {"gpus": [{"vendor": "nvidia", "totalVramBytes": gib * 1024**3}]}
            with (
                patch("app.api.model_catalog._hf_get_json", return_value=rows),
                patch("app.api.model_catalog.inspect_hf_repo", return_value={"variants": [variant]}),
            ):
                return recommend_hf_model("gemma", runtime_id="llama-cuda", env_report=env,
                                          memory={"availBytes": 40 * 1024**3, "totalBytes": 64 * 1024**3})
        best = recommend(family, 12)
        self.assertEqual((best["model"]["id"], best["model"]["hasDrafter"]), ("unsloth/gemma-4-12b-it-GGUF", True))
        self.assertIn("12 GB graphics card", best["reason"])
        nothing = recommend(family[:2], 12)
        self.assertIsNone(nothing["model"])
        self.assertIn("No current official Gemma model fits well", nothing["reason"])

        # A new generation goes before a bigger model of an earlier one, unless they came out together or few use it.
        def generations(new_date: str, new_downloads: int) -> str:
            old = repo("unsloth/gemma-4.5-8B-A1B-GGUF", "google/gemma-4.5-8B-A1B", 8.5, 200_000, "g-Q4_K_M.gguf")
            new = dict(repo("unsloth/gemma-5-1.7B-GGUF", "google/gemma-5-1.7B", 1.7, new_downloads, "g-Q4_K_M.gguf"), createdAt=new_date)
            return recommend([old, new], 12)["model"]["id"]
        self.assertIn("gemma-5", generations("2026-10-01T00:00:00.000Z", 500_000))
        self.assertIn("gemma-4.5", generations("2026-04-15T00:00:00.000Z", 500_000))
        self.assertIn("gemma-4.5", generations("2026-10-01T00:00:00.000Z", 10_000))

        # A hit too big for this PC does not hide the ones that fit, and a tiny model is not a suggestion.
        big = repo("unsloth/gemma-5-90b-GGUF", "google/gemma-5-90b", 19, 90_000_000, "g-Q4_K_M.gguf")
        too_big = dict(variant, memoryFit={"tier": "exceeds", "recommendedContext": 4096})
        with (
            patch("app.api.model_catalog._hf_get_json", return_value=[big, family[2]]),
            patch("app.api.model_catalog.inspect_hf_repo",
                  side_effect=lambda repo_id, **_: {"variants": [too_big if repo_id == big["id"] else variant]}),
        ):
            pick = recommend_hf_model("gemma", runtime_id="llama-cuda", memory={"availBytes": 40 * 1024**3, "totalBytes": 64 * 1024**3},
                                      env_report={"gpus": [{"vendor": "nvidia", "totalVramBytes": 12 * 1024**3}]})
        self.assertEqual(pick["model"]["id"], family[2]["id"])
        self.assertIsNone(recommend([repo("unsloth/gemma-4-270m-GGUF", "google/gemma-4-270m", 0.27, 900_000, "g-Q4_K_M.gguf")], 12)["model"])

        # A mixture-of-experts model may keep its experts in system RAM; an ordinary model split in two is not suggested.
        moe = repo("unsloth/gemma-4-26B-A4B-it-GGUF", "google/gemma-4-26B-A4B-it", 26, 400_000, "g-Q4_K_M.gguf")
        def split(layers: int) -> dict:
            return dict(variant, memoryFit={"tier": "tight", "offloadMode": "partial_offload",
                                            "recommendedContext": 32768, "recommendedGpuLayers": layers})
        pick = recommend([moe], 12, split(99))
        self.assertEqual(pick["model"]["id"], moe["id"])
        self.assertIn("system memory", pick["reason"])
        self.assertIsNone(recommend(family[2:3], 12, split(20))["model"])

        # Similar sizes: a newer model goes before an older, more downloaded one. No chat length is promised off NVIDIA.
        older = dict(repo("unsloth/gemma-3-4b-GGUF", "google/gemma-3-4b", 4.0, 900_000, "g-Q4_K_M.gguf"), createdAt="2025-08-06T00:00:00.000Z")
        newer = repo("unsloth/gemma-4-4b-GGUF", "google/gemma-4-4b", 4.2, 800_000, "g-Q4_K_M.gguf")
        def on_cpu(fits: bool) -> dict:
            with (
                patch("app.api.model_catalog._hf_get_json", return_value=[older, newer]),
                patch("app.api.model_catalog.inspect_hf_repo", return_value={"variants": [dict(variant, fitsUsableContext=fits)]}),
            ):
                return recommend_hf_model("gemma", runtime_id="llama-cpu", memory={"availBytes": 8 * 1024**3, "totalBytes": 16 * 1024**3})
        self.assertEqual(on_cpu(True)["model"]["id"], "unsloth/gemma-4-4b-GGUF")
        self.assertTrue(on_cpu(True)["reason"].endswith("fits in this PC's free memory."))
        self.assertIsNone(on_cpu(False)["model"])
        # On GenieX a model with room for 32K goes before a bigger one that only just fits.
        bigger = repo("unsloth/gemma-4-9b-GGUF", "google/gemma-4-9b", 7.5, 800_000, "g-Q4_K_M.gguf")
        too_slow = repo("unsloth/gemma-4-9b-it-GGUF", "google/gemma-4-9b-it", 9, 800_000, "g-Q4_K_M.gguf")  # with 16 GB of RAM
        def on_geniex(ram_gb: int) -> dict:
            with (
                patch("app.api.model_catalog._hf_get_json", return_value=[too_slow, bigger, newer]),
                patch("app.api.model_catalog.inspect_hf_repo", side_effect=lambda repo_id, **_: {"variants": [
                    dict(variant, fitsUsableContext=True, codingFit={"tier": "tight" if repo_id == bigger["id"] else "comfortable"})]}),
            ):
                return recommend_hf_model("gemma", runtime_id="geniex", memory={"availBytes": 9 * 1024**3, "totalBytes": ram_gb * 1024**3})
        self.assertEqual(on_geniex(16)["model"]["id"], newer["id"])
        self.assertEqual(on_geniex(32)["model"]["id"], too_slow["id"])

    def test_variant_only_deletion_guard(self) -> None:
        with self.assertRaises(ModelActionError):
            remove_model_variant("qualcomm/Qwen3-0.6B")
        with self.assertRaises(ModelActionError):
            remove_model_variant("qualcomm/Qwen3-0.6B:")

    def test_localfs_rejects_bare_gguf_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            gguf = Path(tmp) / "sample.gguf"
            gguf.write_bytes(b"GGUF")
            mgr = PullJobManager()
            with patch("app.api.model_jobs.find_geniex_binary", return_value="geniex.exe"):
                with self.assertRaises(ModelActionError) as ctx:
                    mgr.start_pull(
                        model="test-local",
                        model_hub="localfs",
                        local_path=str(gguf),
                        model_type="llm",
                    )
            self.assertIn("directory", str(ctx.exception).lower())

class ChatAndBudgetTests(IsolatedTestCase):
    def test_combined_budget_discloses_truncation(self) -> None:
        old_history = [{"role": "user", "content": "old " * 800} for _ in range(6)]
        attachments = [{"filename": "big.pdf", "text": "x" * 6_000, "truncated": True}]
        search_ctx = "Search snippets:\n" + ("y" * 3_000)
        budgeted = budget_context(
            history=old_history,
            attachments=attachments,
            search_context=search_ctx,
            user_prompt="Summarize",
            max_prompt_chars=5_000,
        )
        self.assertTrue(budgeted["truncated"])
        self.assertGreaterEqual(len(budgeted["disclosures"]), 2)
        total_chars = sum(len(m["content"]) for m in budgeted["apiMessages"])
        self.assertLessEqual(total_chars, 5_600)

    def test_system_prompt_omits_citations_without_search(self) -> None:
        no_search = budget_context(
            history=[],
            attachments=[],
            search_context="",
            user_prompt="What is the capital of Spain?",
        )
        self.assertNotIn("[1]", no_search["apiMessages"][0]["content"])

        with_search = budget_context(
            history=[],
            attachments=[],
            search_context="[1] Spain — Wikipedia (https://en.wikipedia.org/wiki/Spain)",
            user_prompt="What is the capital of Spain?",
        )
        self.assertIn("[1]", with_search["apiMessages"][0]["content"])

        custom_prompt = budget_context(
            history=[],
            attachments=[],
            search_context="[1] Docs — https://example.com",
            user_prompt="Write a parser",
            system_prompt_override="Respond only with valid Python code.",
        )
        sys_text = str(custom_prompt["apiMessages"][0]["content"])
        self.assertIn("Respond only with valid Python code.", sys_text)
        self.assertIn("[1]", sys_text)

    def test_conversation_store_crud_persists_across_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "conversations.json"
            s1 = ConversationStore(store_path)
            c = s1.create_conversation("Initial", "qualcomm/Qwen3-0.6B:W4A16")
            s1.rename_conversation(c["id"], "Renamed Chat")
            s1.save_messages(c["id"], [{"role": "user", "content": "hi"}])

            s2 = ConversationStore(store_path)
            loaded = s2.get_conversation(c["id"])
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded["title"], "Renamed Chat")
            self.assertEqual(len(loaded["messages"]), 1)
            self.assertTrue(s2.delete_conversation(c["id"]))
            self.assertEqual(s2.list_conversations(), [])

    def test_conversation_store_rejects_damaged_json_without_overwriting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store_path = Path(tmp) / "conversations.json"
            store_path.write_text("[{damaged", encoding="utf-8")
            store = ConversationStore(store_path)

            with self.assertRaises(ConversationStoreError):
                store.list_conversations()
            with self.assertRaises(ConversationStoreError):
                store.create_conversation("Will not overwrite")
            self.assertEqual(store_path.read_text(encoding="utf-8"), "[{damaged")
            backups = list(store_path.parent.glob("conversations.*.damaged.bak"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(encoding="utf-8"), "[{damaged")

    def test_multimodal_image_budget_and_cap(self) -> None:
        imgs = [
            {
                "filename": f"img{i}.png",
                "kind": "image",
                "dataUrl": "data:image/png;base64," + ("A" * 20_000),
            }
            for i in range(4)
        ]
        res = budget_context(
            history=[],
            attachments=imgs,
            search_context="",
            user_prompt="What is in these images?",
        )
        self.assertTrue(res["hasImages"])
        content = res["apiMessages"][-1]["content"]
        self.assertIsInstance(content, list)
        self.assertEqual(len(content), 4)  # 1 text part + 3 capped image_url parts
        self.assertTrue(any("max 3 images" in d.lower() for d in res["disclosures"]))
        # The reply may use the room left after the prompt and the three images (512 tokens each).
        mt = compute_max_tokens(context_tokens=4096, api_messages=res["apiMessages"], enable_think=False)
        self.assertTrue(2000 < mt < 4096 - 3 * 512 - 128, mt)


class ServerSecurityAndRoutingTests(IsolatedTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        server, _, _ = start_app(cls.addClassCleanup, "test-secret-token")
        cls.port = server.server_port

    def test_health_and_token_and_origin_enforcement(self) -> None:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health") as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(json.loads(resp.read())["app"], "genie_chat_x")

        # Missing token rejected on /api/*
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/conversations")
        self.assertEqual(ctx.exception.code, 401)

        # Foreign Origin rejected
        foreign_req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/conversations",
            headers={
                "X-Session-Token": "test-secret-token",
                "Origin": "https://evil.example",
            },
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx2:
            urllib.request.urlopen(foreign_req)
        self.assertEqual(ctx2.exception.code, 403)

        # Valid token succeeds
        ok_req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/conversations",
            headers={"X-Session-Token": "test-secret-token"},
        )
        with urllib.request.urlopen(ok_req) as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(json.loads(resp.read())["conversations"], [])

    def test_bootstrap_token_injected_and_bare_remove_blocked(self) -> None:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/") as resp:
            html_body = resp.read().decode("utf-8")
            self.assertIn("test-secret-token", html_body)
            self.assertIn('<script type="module" src="/app.js"></script>', html_body)

        for asset in (
            "jade.png", "violet.png", "coral.png", "cobalt.png", "emerald.png", "sterling.png",
            "wish.ico", "swirl.ico", "crosschat.ico", "crescent.ico", "gem.ico", "nova.ico",
        ):
            signature = b"\x89PNG" if asset.endswith(".png") else b"\x00\x00\x01\x00"
            self.assertIn(f'"/assets/{asset}"', html_body)
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/assets/{asset}") as resp:
                self.assertEqual(resp.headers.get_content_maintype(), "image")
                self.assertTrue(resp.read().startswith(signature))

        for asset in ("appearance.js", "chat_ui.js", "message_rendering.js", "model_ui.js", "search_ui.js"):
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/{asset}") as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("javascript", resp.headers["Content-Type"])

        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/models/remove",
            data=json.dumps({"target": "qualcomm/Qwen3-0.6B"}).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Session-Token": "test-secret-token",
            },
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)

    def test_search_config_endpoints(self) -> None:
        cfg_req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/search/config",
            headers={"X-Session-Token": "test-secret-token"},
        )
        with urllib.request.urlopen(cfg_req) as resp:
            self.assertEqual(resp.status, 200)
            cfg = json.loads(resp.read())
            self.assertEqual(cfg["defaultProvider"], "ddgs")

        upd_req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/search/config",
            data=json.dumps({"defaultProvider": "google_free", "maxResults": 3}).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-Session-Token": "test-secret-token",
            },
        )
        with urllib.request.urlopen(upd_req) as resp:
            self.assertEqual(resp.status, 200)
            updated = json.loads(resp.read())
            self.assertEqual(updated["defaultProvider"], "google_free")
            self.assertEqual(updated["maxResults"], 3)


if __name__ == "__main__":
    unittest.main()
