"""Real bench results and a saved Hugging Face catalog, run through the app's own estimates and suggestions.

tests/fixtures/bench_runs.jsonl    one line per model and PC: paste the "fixture:" lines of a bench log here
tests/fixtures/suggestions.json    PCs to check, and what the app suggested on each when last accepted
tests/fixtures/hf_catalog.json.gz  Hugging Face's answers, so the suggestions change only when the code does

To accept new suggestions, run this file with GENIE_UPDATE_FIXTURES=1. It reads the whole catalog again (online).
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api import drafters, model_catalog
from app.server import create_http_server, create_services

FIXTURES = Path(__file__).with_name("fixtures")
UPDATE = os.environ.get("GENIE_UPDATE_FIXTURES") == "1"
GIB = 1024**3


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        catalog_path = FIXTURES / "hf_catalog.json.gz"
        saved = {} if UPDATE else json.loads(gzip.decompress(catalog_path.read_bytes()))
        live = model_catalog._hf_get_json

        def slim(value: object) -> object:
            if isinstance(value, dict):
                return {k: slim(v) for k, v in value.items() if k not in ("chat_template", "tokenizer_config", "spaces", "lfs", "sha", "blobId")}
            return [slim(v) for v in value] if isinstance(value, list) else value

        def answer(url: str, *_: object, **__: object) -> object:
            if UPDATE and url not in saved:
                try:
                    saved[url] = {"ok": slim(live(url))}
                except model_catalog.ModelActionError as exc:
                    saved[url] = {"error": str(exc)}
            found = saved.get(url, {"error": f"not in {catalog_path.name}: {url}"})
            if "error" in found:
                raise model_catalog.ModelActionError(found["error"])
            return found["ok"]

        for target in (
            patch.object(model_catalog, "_hf_get_json", answer), patch.object(drafters, "_hf_get_json", answer),
            patch.object(drafters, "_SEARCH_CACHE", {}), patch.object(model_catalog, "_resolve_hf_token", return_value=None),
        ):
            target.start()
            cls.addClassCleanup(target.stop)
        if UPDATE:
            cls.addClassCleanup(lambda: catalog_path.write_bytes(gzip.compress(json.dumps(saved, sort_keys=True).encode(), mtime=0)))

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_estimates_match_bench_results(self) -> None:
        rows = [json.loads(line) for line in (FIXTURES / "bench_runs.jsonl").read_text(encoding="utf-8").splitlines() if line]
        env = {"os": {"nativeArch": "x64"}, "runtimes": {}}
        svc = create_services(
            port=0, conversations_path=self.root / "c.json", search_config_path=self.root / "s.json", runtime_config_path=self.root / "r.json",
            gguf_catalog_path=self.root / "g.json", model_profiles_path=self.root / "p.json", hf_cache_dir=self.root, env_report=env,
            session_token="tok",
        )
        server, svc = create_http_server(port=0, services=svc)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}/api/models/installed", headers={"X-Session-Token": "tok"})
        for row in rows:
            real = row["real"]
            repo, _, precision = row["model"].partition(":")
            file = {"id": row["model"], "sizeBytes": row["sizeBytes"], "ggufMeta": row["ggufMeta"]}
            listed = {"name": repo, "type": "llm", "sizeBytes": row["sizeBytes"], "variants": {precision: file}}
            # On shared memory the app sets the context itself, so there the memory for that context is what can be wrong.
            profile = row["profile"] if row["gpus"] else {**row["profile"], "contextSize": real["context"]}
            drafter = None
            if row["drafterBytes"]:  # It had one. What it needs is worked out by the app now, not taken from the record.
                own = (row["profile"].get("llama") or {}).get("drafter")
                if own:
                    # Replay the saved choice even when today's search would no longer offer it.
                    draft_repo, file_name = drafters.parse_id(own)
                    sizes, _ = drafters._gguf_sizes(draft_repo)
                    drafter = drafters.make(self.root, draft_repo, file_name, sizes[file_name], "declared")
                    self.assertIsNotNone(drafter)
                else:
                    # Historical Auto also used reviewed third-party drafters.
                    offered = drafters.search({"name": repo, "source": "hf_cache"}, self.root)
                    drafter = next(d for d in offered if d["source"] in ("model", "reviewed"))
            svc.environment.update(memory=row["memory"], gpus=row["gpus"])
            adapter = svc.runtimes.get(row["runtime"])
            with (
                self.subTest(runtime=row["runtime"], model=row["model"], ram=round(row["memory"]["totalBytes"] / GIB)),
                patch.object(svc.runtimes, "get_active", return_value=adapter),
                patch.object(adapter, "list_installed_models", return_value=[listed]),
                patch.object(adapter, "refresh_free_memory", create=True),
                patch.object(adapter, "_probe_live_context", return_value=None) if hasattr(adapter, "_probe_live_context") else patch.dict({}),
                patch.object(svc.profiles, "resolve", return_value={"effective": profile}),
                patch.object(svc.profiles, "summarize", return_value={}),
                patch("app.server.drafters.selected", return_value=(drafter, None)),
            ):
                with urllib.request.urlopen(request) as resp:
                    fit = json.loads(resp.read())["models"][0]["variants"][precision]["memoryFit"]
                if not row["gpus"]:
                    hope = (row["memory"]["availBytes"] - real["freeRamBytes"]) / fit["estimatedNeedBytes"]
                elif drafter and not fit["memoryBreakdown"]["drafterBytes"]:
                    self.assertLess(real["context"], 16_384, "the drafter was dropped though it left room")
                    continue
                elif "contextSize" in profile:
                    continue
                else:
                    hope = fit["autoContext"] / real["context"]
                self.assertLess(hope, 1.25, "too optimistic")
                self.assertGreater(hope, 0.65, "too cautious")

    def test_suggestions_on_other_pcs(self) -> None:
        accepted_path = FIXTURES / "suggestions.json"

        def suggest(pc: dict, family: str) -> str | None:
            memory = {"availBytes": int(pc["freeRamGb"] * GIB), "totalBytes": int(pc["ramGb"] * GIB)}
            gpu = {"vendor": "nvidia", "totalVramBytes": pc["gpuGb"] * GIB, "freeVramBytes": (pc["gpuGb"] - 1) * GIB}
            here = {"runtime_id": pc["runtime"], "env_report": {"gpus": [gpu] if pc["gpuGb"] else []}, "memory": memory, "hf_cache_dir": self.root}
            pick = model_catalog.recommend_hf_model(family, **here)
            if not pick or not pick["model"]:
                return None
            details = model_catalog.inspect_hf_repo(pick["model"]["id"], **here)
            variant = next(v for v in details["variants"] if v["precision"] == pick["precision"])
            drafter = next((d for d in details["drafters"] if d["recommended"]), None)
            fit = (variant["withDrafter"][drafter["id"]] if drafter else variant)["memoryFit"]
            beside = f" + {drafter['file']}" if drafter else ""
            return f"{pick['model']['id']}:{pick['precision']} {fit['recommendedContext']} {fit['offloadMode']}{beside}"

        pcs = json.loads(accepted_path.read_text(encoding="utf-8"))
        with (
            patch.object(model_catalog, "_measure_downloaded", return_value={}),  # not the models on this PC
            ThreadPoolExecutor(6) as pool,
        ):
            now = [dict(pc, suggested=dict(zip(model_catalog._FAMILY_MAKERS, pool.map(lambda f: suggest(pc, f), model_catalog._FAMILY_MAKERS)))) for pc in pcs]
        if UPDATE:
            accepted_path.write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8")
            return
        for was, pc in zip(pcs, now):
            with self.subTest(runtime=pc["runtime"], gpu=pc["gpuGb"], ram=pc["ramGb"]):
                self.assertEqual(pc["suggested"], was["suggested"])


if __name__ == "__main__":
    unittest.main()
