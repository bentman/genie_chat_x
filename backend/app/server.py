"""HTTP server, Host/Origin/token guards, and API routing for genie_chat_x."""

from __future__ import annotations

import json
import mimetypes
import os
import secrets
import threading
import urllib.parse
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from app.api import drafters
from app.api.chat import (
    ChatProxyError,
    ConversationStore,
    ConversationStoreError,
    budget_context,
    compute_max_tokens,
    compute_prompt_char_budget,
    has_image_attachments,
    proxy_agentic_chat_stream,
    proxy_chat_stream,
)
from app.api.files import FileExtractionError, extract_file_text
from app.api.geniex import GenieXManager
from app.api.launch import LaunchHelper, launch_commands
from app.api.model_catalog import (
    chat_context_for_memory, drafter_crowds, estimate_llama_fit, gpu_chat_context, largest_fitting_context,
)
from app.api.models import (
    ModelActionError,
    PullJobManager,
    inspect_hf_repo,
    list_aihub_models,
    recommend_hf_model,
    search_hf_gguf,
)
from app.api.search import SearchConfigStore, SearchError, run_search
from app.runtimes import (
    GgufModelStore,
    LlamaCppAdapter,
    ModelProfileStore,
    RuntimeConfigStore,
    RuntimeRegistry,
    suggest_replacement_model,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "frontend"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_JSON_BYTES = 16 * 1024 * 1024

STATIC_ASSETS: dict[str, tuple[Path, str]] = {
    "/": (FRONTEND_DIR / "index.html", "text/html; charset=utf-8"),
    "/index.html": (FRONTEND_DIR / "index.html", "text/html; charset=utf-8"),
    "/assets/jade.png": (FRONTEND_DIR / "assets/jade.png", "image/png"),
    "/assets/violet.png": (FRONTEND_DIR / "assets/violet.png", "image/png"),
    "/assets/coral.png": (FRONTEND_DIR / "assets/coral.png", "image/png"),
    "/assets/cobalt.png": (FRONTEND_DIR / "assets/cobalt.png", "image/png"),
    "/assets/emerald.png": (FRONTEND_DIR / "assets/emerald.png", "image/png"),
    "/assets/sterling.png": (FRONTEND_DIR / "assets/sterling.png", "image/png"),
    "/assets/wish.ico": (FRONTEND_DIR / "assets/wish.ico", "image/x-icon"),
    "/assets/swirl.ico": (FRONTEND_DIR / "assets/swirl.ico", "image/x-icon"),
    "/assets/crosschat.ico": (FRONTEND_DIR / "assets/crosschat.ico", "image/x-icon"),
    "/assets/crescent.ico": (FRONTEND_DIR / "assets/crescent.ico", "image/x-icon"),
    "/assets/gem.ico": (FRONTEND_DIR / "assets/gem.ico", "image/x-icon"),
    "/assets/nova.ico": (FRONTEND_DIR / "assets/nova.ico", "image/x-icon"),
    "/favicon.ico": (FRONTEND_DIR / "assets/wish.ico", "image/x-icon"),
    "/styles.css": (FRONTEND_DIR / "styles.css", "text/css; charset=utf-8"),
    "/appearance.js": (FRONTEND_DIR / "appearance.js", "application/javascript; charset=utf-8"),
    "/app.js": (FRONTEND_DIR / "app.js", "application/javascript; charset=utf-8"),
    "/chat_ui.js": (FRONTEND_DIR / "chat_ui.js", "application/javascript; charset=utf-8"),
    "/launch_ui.js": (FRONTEND_DIR / "launch_ui.js", "application/javascript; charset=utf-8"),
    "/message_rendering.js": (FRONTEND_DIR / "message_rendering.js", "application/javascript; charset=utf-8"),
    "/model_ui.js": (FRONTEND_DIR / "model_ui.js", "application/javascript; charset=utf-8"),
    "/search_ui.js": (FRONTEND_DIR / "search_ui.js", "application/javascript; charset=utf-8"),
}


@dataclass
class AppServices:
    """Container for stateful services wired into the HTTP server."""

    geniex: GenieXManager
    runtimes: RuntimeRegistry
    pulls: PullJobManager
    conversations: ConversationStore
    search_config: SearchConfigStore
    profiles: ModelProfileStore
    session_token: str
    port: int
    shutdown_event: threading.Event
    launch: LaunchHelper = field(default_factory=LaunchHelper)

    @property
    def environment(self) -> dict[str, object]:
        return self.runtimes.environment


def create_services(
    *,
    port: int,
    conversations_path: Path | None = None,
    search_config_path: Path | None = None,
    geniex_base_url: str | None = None,
    llama_base_url: str | None = None,
    runtime_config_path: Path | None = None,
    gguf_catalog_path: Path | None = None,
    model_profiles_path: Path | None = None,
    hf_cache_dir: Path | None = None,
    env_report: dict[str, object] | None = None,
    session_token: str | None = None,
) -> AppServices:
    """Create initialized AppServices container."""
    manager = GenieXManager(base_url=geniex_base_url) if geniex_base_url else GenieXManager()
    cfg_store = RuntimeConfigStore(path=runtime_config_path)
    gguf_store = GgufModelStore(catalog_path=gguf_catalog_path)
    profile_store = ModelProfileStore(path=model_profiles_path)
    registry = RuntimeRegistry(
        env_report=env_report,
        config_store=cfg_store,
        geniex_manager=manager,
        gguf_store=gguf_store,
        hf_cache_dir=hf_cache_dir,
        llama_base_url=llama_base_url or "http://127.0.0.1:18182",
    )
    return AppServices(
        geniex=manager,
        runtimes=registry,
        pulls=PullJobManager(),
        conversations=ConversationStore(path=conversations_path),
        search_config=SearchConfigStore(path=search_config_path),
        profiles=profile_store,
        session_token=session_token or secrets.token_urlsafe(32),
        port=port,
        shutdown_event=threading.Event(),
    )


def _build_status_payload(services: AppServices) -> dict[str, object]:
    active = services.runtimes.get_active()
    env = services.environment
    status = active.get_status(env)
    available = services.runtimes.available_runtimes()
    usable_count = sum(1 for item in available if item.get("usable"))
    rec = env.get("recommendation") or {}
    venv = (env.get("python") or {}).get("venv") or {}
    status["availableRuntimes"] = available
    status["showRuntimeSelector"] = usable_count >= 2
    status["runtimeConfig"] = services.runtimes.config_store.get()
    status["recommendation"] = rec
    status["environmentWarnings"] = rec.get("warnings") or []
    status["deferredCapabilities"] = rec.get("deferredCapabilities") or {}
    status["venvStatus"] = venv.get("status")
    status["setupRequired"] = (venv.get("status") != "detected") or (status.get("runtimeStatus") != "detected")
    return status


def _installed_choices(adapter: object) -> list[str]:
    choices: list[str] = []
    for m in adapter.list_installed_models():  # type: ignore[attr-defined]
        if m.get("externalModelId"):
            choices.append(str(m["externalModelId"]))
            continue
        precs = m.get("precisions") or [""]
        for p in precs:
            choices.append(f"{m['name']}:{p}" if p else str(m["name"]))
    return choices


def create_handler(services: AppServices, frontend_dir: Path = FRONTEND_DIR) -> type[BaseHTTPRequestHandler]:
    """Build a request handler bound to the given AppServices instance."""

    static_map = {
        url: (frontend_dir / path.relative_to(FRONTEND_DIR), mime)
        for url, (path, mime) in STATIC_ASSETS.items()
    }

    class GenieChatXHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
                self.close_connection = True

        def log_message(self, format: str, *args: object) -> None:
            if os.environ.get("GENIE_CHAT_X_DEBUG"):
                super().log_message(format, *args)

        def _allowed_hosts(self) -> set[str]:
            actual_port = self.server.server_port
            return {f"127.0.0.1:{actual_port}", f"localhost:{actual_port}"}

        def _check_host_and_origin(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in self._allowed_hosts():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid Host header"})
                return False

            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin:
                allowed_origins = {f"http://{h}" for h in self._allowed_hosts()}
                if origin not in allowed_origins:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin request rejected"})
                    return False
            return True

        def _require_api_auth(self) -> bool:
            if not self._check_host_and_origin():
                return False
            provided = (self.headers.get("X-Session-Token") or "").strip()
            if not provided or not secrets.compare_digest(provided, services.session_token):
                self._send_json(HTTPStatus.UNAUTHORIZED, {"error": "Missing or invalid session token"})
                return False
            return True

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: object) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def _read_json_body(self, max_bytes: int = MAX_JSON_BYTES) -> dict[str, object] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return None
            if length <= 0 or length > max_bytes:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid request body size"})
                return None
            try:
                parsed = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return None
            if not isinstance(parsed, dict):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "JSON object expected"})
                return None
            return parsed

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            if path == "/health":
                if not self._check_host_and_origin():
                    return
                self._send_json(HTTPStatus.OK, {"app": "genie_chat_x", "ok": True})
                return

            if path.startswith("/api/"):
                if not self._require_api_auth():
                    return
                self._route_api_get(path, urllib.parse.parse_qs(parsed.query))
                return

            if not self._check_host_and_origin():
                return
            asset = static_map.get(path)
            if asset is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            file_path, default_mime = asset
            if not file_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Missing {file_path.name}"})
                return

            raw = file_path.read_bytes()
            if path in ("/", "/index.html"):
                bootstrap = json.dumps(
                    {"token": services.session_token, "port": self.server.server_port}
                ).replace("</", "<\\/")
                html_text = raw.decode("utf-8").replace("/*__BOOTSTRAP_JSON__*/null", bootstrap)
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html_text.encode("utf-8"))
                return

            mime = mimetypes.guess_type(file_path.name)[0] or default_mime
            if mime.startswith("text/") or "javascript" in mime:
                mime = f"{mime.split(';')[0]}; charset=utf-8"
            self._send_bytes(HTTPStatus.OK, mime, raw)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            if not parsed.path.startswith("/api/"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            if not self._require_api_auth():
                return
            self._route_api_post(parsed.path)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlsplit(self.path)
            if not parsed.path.startswith("/api/"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            if not self._require_api_auth():
                return
            if parsed.path.startswith("/api/conversations/"):
                conv_id = urllib.parse.unquote(parsed.path.removeprefix("/api/conversations/"))
                try:
                    deleted = services.conversations.delete_conversation(conv_id)
                except ConversationStoreError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                    return
                if not deleted:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Conversation not found"})
                    return
                self._send_json(HTTPStatus.OK, {"deleted": conv_id})
                return
            if parsed.path.startswith("/api/profiles/"):
                key = urllib.parse.unquote(parsed.path.removeprefix("/api/profiles/"))
                qs = urllib.parse.parse_qs(parsed.query)
                scope = (qs.get("scope") or [""])[0].strip().lower()
                try:
                    if scope == "model":
                        res = services.profiles.reset_model(key)
                    elif scope == "variant" or ":" in key:
                        res = services.profiles.reset_variant(key)
                    else:
                        res = services.profiles.reset_model(key)
                    self._send_json(HTTPStatus.OK, {**res, "state": services.profiles.get_all()})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def _route_api_get(self, path: str, qs: dict[str, list[str]]) -> None:
            if path == "/api/status":
                self._send_json(HTTPStatus.OK, _build_status_payload(services))
                return

            if path == "/api/environment":
                refresh = (qs.get("refresh") or ["0"])[0] in ("1", "true")
                env = services.runtimes.refresh_environment() if refresh else services.environment
                self._send_json(HTTPStatus.OK, env)
                return

            if path == "/api/models/installed":
                active = services.runtimes.get_active()
                try:
                    installed = [
                        item
                        for item in active.list_installed_models()
                        if str(item.get("type") or "llm").strip().lower() in {"llm", "vlm"}
                    ]
                    is_llama = hasattr(active, "_probe_live_context")
                    if is_llama and not active.is_owned_running():  # type: ignore[attr-defined]
                        # With a model loaded, keep the reading from before it loaded: its memory is freed when switching.
                        active.refresh_free_memory(services.environment)  # type: ignore[attr-defined]
                    live_ctx = active._probe_live_context() if is_llama else None  # type: ignore[attr-defined]
                    ctx_kw = {"live_ctx": live_ctx, "probe_live": False} if is_llama else {}
                    def _fit_for(
                        size_bytes: int | None,
                        gguf: dict,
                        model_name: str,
                        quant: str,
                        runtime_kind: str,
                        resolved_profile: dict | None = None,
                    ) -> dict[str, object]:
                        mem = services.environment.get("memory") or {}
                        avail_phys = int(mem.get("availBytes") or mem.get("availableBytes") or 0)
                        total_phys = int(mem.get("totalBytes") or 0)
                        is_qairt = runtime_kind.lower() == "qairt"
                        native_ctx = 4096 if is_qairt else int(gguf.get("contextLength") or 32768)
                        fit_rt = "llama-cpu" if active.runtime_id == "geniex" else active.runtime_id
                        gpus = services.environment.get("gpus") or []
                        nv = next((g for g in gpus if g.get("vendor") == "nvidia"), None)
                        total_vram = nv.get("totalVramBytes") if nv else None
                        free_vram = nv.get("freeVramBytes") if nv else None
                        eff = resolved_profile if isinstance(resolved_profile, dict) else {}
                        llama_cfg = eff.get("llama") if isinstance(eff.get("llama"), dict) else {}
                        override_ctx = eff.get("contextSize")
                        drafter_bytes, drafter_dropped = 0, False
                        if active.runtime_id != "geniex" and hasattr(active, "hf_cache_dir"):
                            d_choice, _ = drafters.selected(
                                {"name": model_name, "ggufMeta": gguf},
                                active.hf_cache_dir,  # type: ignore[attr-defined]
                                llama_cfg.get("drafter"),
                            )
                            drafter_bytes = int((d_choice or {}).get("memoryBytes") or 0)

                        def _fit_at(ctx_len: int) -> dict[str, object]:
                            return estimate_llama_fit(
                                size_bytes,
                                runtime_id=fit_rt,
                                avail_phys_bytes=avail_phys,
                                total_phys_bytes=total_phys,
                                total_vram_bytes=total_vram,
                                free_vram_bytes=free_vram,
                                context_length=ctx_len,
                                model_name=model_name,
                                quant=quant,
                                layer_count=gguf.get("blockCount"),
                                architecture=str(gguf.get("architecture") or ""),
                                head_count_kv=gguf.get("headCountKv"),
                                global_head_count_kv=gguf.get("globalHeadCountKv"),
                                slots=1 if active.runtime_id == "geniex" else llama_cfg.get("parallel") or 4,
                                head_dim_k=gguf.get("headDimK"),
                                head_dim_v=gguf.get("headDimV"),
                                kv_type_k=llama_cfg.get("kvCacheTypeK"),
                                kv_type_v=llama_cfg.get("kvCacheTypeV"),
                                attention_layers=gguf.get("attentionLayers"),
                                geniex_compute=((eff.get("geniex") or {}).get("compute") or "npu") if active.runtime_id == "geniex" else None,
                                extra_vram_bytes=drafter_bytes,
                                is_moe=bool(int(gguf.get("expertCount") or 0) > 0),
                                kv_in_ram=llama_cfg.get("noKvOffload") is True,
                            )

                        if fit_rt == "llama-cuda" and drafter_bytes and not override_ctx and drafter_crowds(native_ctx, _fit_at):
                            drafter_bytes, drafter_dropped = 0, True  # the load drops it too
                        auto_ctx = None
                        if fit_rt == "llama-cuda" and llama_cfg.get("noKvOffload") is not True:
                            auto_ctx = largest_fitting_context(native_ctx, _fit_at)  # as llama serve fits it
                        auto_ctx = auto_ctx or (
                            gpu_chat_context(native_ctx, _fit_at, bool(gguf.get("expertCount")))
                            if fit_rt in ("llama-cuda", "llama-opencl") else chat_context_for_memory(native_ctx, _fit_at)
                        )
                        target_ctx = override_ctx if isinstance(override_ctx, int) and override_ctx > 0 else auto_ctx
                        fit = _fit_at(target_ctx)
                        fit["autoContext"] = auto_ctx
                        fit["drafterDropped"] = drafter_dropped
                        if active.runtime_id == "geniex":  # sized like llama.cpp on the CPU, but it runs on the NPU or GPU
                            fit["label"] = (
                                str(fit["label"]).replace("CPU fit: fits", "Fits").replace("CPU tight: close", "Close")
                                .replace(" (expect CPU token speeds)", "")
                            )
                        return fit

                    for item in installed:
                        base_target = str(item.get("externalModelId") or item.get("name") or "")
                        base_resolved = services.profiles.resolve(base_target)["effective"]
                        item["profileSummary"] = services.profiles.summarize(base_target)
                        item["effectiveContextTokens"] = active.effective_context_tokens(
                            services.environment,
                            model=base_target,
                            profile=base_resolved,
                            **ctx_kw,
                        )
                        variants = item.get("variants")
                        first_gguf = {}
                        first_load = None
                        if isinstance(variants, dict) and variants:
                            first_v = next(iter(variants.values()))
                            if isinstance(first_v, dict):
                                first_gguf = first_v.get("ggufMeta") or {}
                                first_load = first_v.get("loadBytes")
                        item["memoryFit"] = _fit_for(
                            first_load or item.get("sizeBytes"),
                            item.get("ggufMeta") or first_gguf,
                            str(item.get("name") or ""),
                            str((item.get("precisions") or [""])[0]),
                            str(item.get("runtime") or ""),
                            resolved_profile=base_resolved,
                        )
                        if isinstance(variants, dict):
                            for prec, vmeta in variants.items():
                                if not isinstance(vmeta, dict):
                                    continue
                                target = str(vmeta.get("id") or f"{item.get('name')}:{prec}")
                                v_resolved = services.profiles.resolve(target)["effective"]
                                vmeta["profileSummary"] = services.profiles.summarize(target)
                                vmeta["effectiveContextTokens"] = active.effective_context_tokens(
                                    services.environment,
                                    model=target,
                                    profile=v_resolved,
                                    **ctx_kw,
                                )
                                vmeta["memoryFit"] = _fit_for(
                                    vmeta.get("loadBytes") or vmeta.get("sizeBytes") or item.get("sizeBytes"),
                                    vmeta.get("ggufMeta") or {},
                                    str(item.get("name") or ""),
                                    str(prec),
                                    str(item.get("runtime") or ""),
                                    resolved_profile=v_resolved,
                                )
                    self._send_json(HTTPStatus.OK, {"models": installed})
                except ModelActionError as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if path == "/api/profiles":
                self._send_json(HTTPStatus.OK, services.profiles.get_all())
                return

            if path == "/api/launch/commands":
                model = (qs.get("model") or [""])[0]
                self._send_json(HTTPStatus.OK, {"agents": launch_commands(model)})
                return

            if path == "/api/launch/wait":
                window = (qs.get("window") or [""])[0]
                self._send_json(HTTPStatus.OK, {"state": services.launch.wait(window)})
                return

            if path == "/api/profiles/resolve":
                model_id = (qs.get("model") or [""])[0]
                if not model_id.strip():
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "model query parameter is required"})
                    return
                self._send_json(HTTPStatus.OK, services.profiles.resolve(model_id))
                return

            if path == "/api/models/aihub":
                active = services.runtimes.get_active()
                if not active.capabilities().supportsAihub:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Qualcomm AI Hub is only available on the Qualcomm GenieX runtime."},
                    )
                    return
                include_all = (qs.get("all") or ["0"])[0] in ("1", "true")
                try:
                    self._send_json(HTTPStatus.OK, list_aihub_models(include_all=include_all))
                except ModelActionError as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if path == "/api/models/hf/search":
                q = (qs.get("q") or [""])[0]
                sort = (qs.get("sort") or ["trending_score"])[0]
                try:
                    self._send_json(HTTPStatus.OK, {"results": search_hf_gguf(q, sort=sort)})
                except ModelActionError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/models/hf/recommend":
                active = services.runtimes.get_active()
                try:
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "recommendation": recommend_hf_model(
                                (qs.get("family") or [""])[0],
                                runtime_id=active.runtime_id,
                                env_report=services.environment,
                                hf_cache_dir=getattr(active, "hf_cache_dir", None),
                                memory=active.memory_without_model(services.environment),
                            )
                        },
                    )
                except ModelActionError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/models/hf/inspect":
                repo = (qs.get("repo") or [""])[0]
                active = services.runtimes.get_active()
                try:
                    self._send_json(
                        HTTPStatus.OK,
                        inspect_hf_repo(
                            repo,
                            runtime_id=active.runtime_id,
                            env_report=services.environment,
                            hf_cache_dir=getattr(active, "hf_cache_dir", None),
                            memory=active.memory_without_model(services.environment),
                        ),
                    )
                except ModelActionError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/server/log":
                active = services.runtimes.get_active()
                lines = active.server_log() if isinstance(active, LlamaCppAdapter) else []
                self._send_json(HTTPStatus.OK, {"lines": lines})
                return

            if path == "/api/drafters":
                active = services.runtimes.get_active()
                model = (qs.get("model") or [""])[0]
                is_llama = isinstance(active, LlamaCppAdapter)
                try:
                    if not model:
                        found = drafters.downloaded(active.hf_cache_dir)
                    else:
                        entry = active._lookup_entry(model) if is_llama else active.drafter_entry(model)
                        if not entry and not is_llama:
                            self._send_json(HTTPStatus.OK, {"supported": False, "drafters": []})
                            return
                        if not entry:
                            raise ModelActionError("Model not found.")
                        lookup = drafters.search if (qs.get("search") or [""])[0] == "1" else drafters.known
                        found = lookup(entry, active.hf_cache_dir)
                        if not is_llama:
                            found = [{**d, "automatic": False} for d in found] + [drafters.no_download()]
                    self._send_json(HTTPStatus.OK, {"supported": True, "drafters": found})
                except ModelActionError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path.startswith("/api/models/jobs/"):
                job_id = path.removeprefix("/api/models/jobs/")
                job = services.pulls.get_job(job_id)
                if not job:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found"})
                    return
                self._send_json(HTTPStatus.OK, job)
                return

            if path == "/api/search/config":
                self._send_json(HTTPStatus.OK, services.search_config.get_public())
                return

            if path == "/api/search":
                q = (qs.get("q") or [""])[0]
                provider = (qs.get("provider") or [""])[0] or None
                try:
                    self._send_json(
                        HTTPStatus.OK,
                        run_search(q, config_store=services.search_config, provider_override=provider),
                    )
                except SearchError as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            if path == "/api/conversations":
                try:
                    self._send_json(
                        HTTPStatus.OK,
                        {"conversations": services.conversations.list_conversations()},
                    )
                except ConversationStoreError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                return

            if path.startswith("/api/conversations/"):
                conv_id = urllib.parse.unquote(path.removeprefix("/api/conversations/"))
                try:
                    conv = services.conversations.get_conversation(conv_id)
                except ConversationStoreError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                    return
                if not conv:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Conversation not found"})
                    return
                active = services.runtimes.get_active()
                saved_model = str(conv.get("model") or "")
                try:
                    choices = _installed_choices(active)
                except ModelActionError:
                    choices = []
                if saved_model and saved_model not in choices:
                    conv["modelAvailableOnRuntime"] = False
                    conv["suggestedReplacement"] = suggest_replacement_model(saved_model, choices)
                else:
                    conv["modelAvailableOnRuntime"] = True
                    conv["suggestedReplacement"] = None
                self._send_json(HTTPStatus.OK, conv)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def _route_api_post(self, path: str) -> None:
            if path == "/api/runtime/select":
                body = self._read_json_body(max_bytes=4_096)
                if body is None:
                    return
                rt_id = str(body.get("runtime") or "").strip()
                try:
                    services.runtimes.select(rt_id)
                    self._send_json(HTTPStatus.OK, _build_status_payload(services))
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/runtime/config":
                body = self._read_json_body(max_bytes=8_192)
                if body is None:
                    return
                try:
                    cfg = services.runtimes.config_store.update(body)
                    env = services.runtimes.refresh_environment()
                    self._send_json(
                        HTTPStatus.OK,
                        {"config": cfg, "status": _build_status_payload(services), "environment": env},
                    )
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/server/start":
                origin = f"http://127.0.0.1:{self.server.server_port}"
                active = services.runtimes.get_active()
                try:
                    if isinstance(active, LlamaCppAdapter):
                        active.ensure_started(app_origin=origin, env_report=services.environment)
                    else:
                        active.ensure_started(app_origin=origin)
                    self._send_json(HTTPStatus.OK, _build_status_payload(services))
                except (FileNotFoundError, RuntimeError, TimeoutError, ModelActionError) as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if path == "/api/server/stop":
                services.runtimes.get_active().stop_owned()
                self._send_json(HTTPStatus.OK, _build_status_payload(services))
                return

            if path == "/api/app/shutdown":
                self._send_json(HTTPStatus.OK, {"shuttingDown": True})
                services.shutdown_event.set()
                services.pulls.stop_all()
                failures = services.runtimes.stop_all_owned()
                if failures:
                    print("Runtime shutdown warnings:")
                    for failure in failures:
                        print(f"- {failure}")
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return

            if path in ("/api/launch/selection", "/api/launch/answer", "/api/launch/handoff"):
                body = self._read_json_body(max_bytes=4_096)
                if body is None:
                    return
                try:
                    if path == "/api/launch/selection":
                        services.launch.select_model(str(body.get("model") or ""))
                    elif path == "/api/launch/answer":
                        services.launch.answer(str(body.get("window") or ""), str(body.get("busy") or ""))
                    else:
                        status = services.launch.command(str(body.get("action") or ""))
                        status["downloading"] = services.pulls.has_active()
                        self._send_json(HTTPStatus.OK, status)
                        return
                    self._send_json(HTTPStatus.OK, {"ok": True})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except OSError as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if path == "/api/profiles":
                body = self._read_json_body(max_bytes=32_768)
                if body is None:
                    return
                try:
                    if "useBuiltinPresets" in body and "key" not in body:
                        state = services.profiles.set_use_builtin_presets(bool(body["useBuiltinPresets"]))
                        self._send_json(HTTPStatus.OK, {"state": state})
                        return
                    key = str(body.get("key") or "").strip()
                    patch = body.get("profile")
                    resolved = services.profiles.upsert_profile(key, patch)  # type: ignore[arg-type]
                    self._send_json(HTTPStatus.OK, {"resolved": resolved, "state": services.profiles.get_all()})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/profiles/reset":
                body = self._read_json_body(max_bytes=8_192)
                if body is None:
                    return
                target = str(body.get("target") or "").strip()
                scope = str(body.get("scope") or "variant").strip().lower()
                try:
                    if scope == "model":
                        res = services.profiles.reset_model(target)
                    elif scope == "variant":
                        res = services.profiles.reset_variant(target)
                    else:
                        raise ValueError("scope must be 'variant' or 'model'.")
                    self._send_json(HTTPStatus.OK, {**res, "state": services.profiles.get_all()})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/models/load":
                body = self._read_json_body(max_bytes=4_096)
                if body is None:
                    return
                model = str(body.get("model") or "").strip()
                if not model:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "model is required"})
                    return
                active = services.runtimes.get_active()
                resolved = services.profiles.resolve(model)
                try:
                    res = active.prepare_model(model, env_report=services.environment, profile=resolved["effective"])
                    self._send_json(HTTPStatus.OK, {"load": res, "status": _build_status_payload(services)})
                except (ModelActionError, FileNotFoundError, RuntimeError, TimeoutError) as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            if path == "/api/files/extract":
                self._handle_file_extract()
                return

            if path == "/api/search/config":
                body = self._read_json_body(max_bytes=16_384)
                if body is None:
                    return
                try:
                    self._send_json(HTTPStatus.OK, services.search_config.update(body))
                except SearchError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path in ("/api/search", "/api/search/test"):
                body = self._read_json_body(max_bytes=16_384)
                if body is None:
                    return
                q = str(body.get("query") or "")
                provider = str(body.get("provider") or "").strip() or None
                try:
                    self._send_json(
                        HTTPStatus.OK,
                        run_search(q, config_store=services.search_config, provider_override=provider),
                    )
                except SearchError as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            if path == "/api/models/pull":
                body = self._read_json_body(max_bytes=16_384)
                if body is None:
                    return
                active = services.runtimes.get_active()
                hub = str(body.get("modelHub") or "hf").strip().lower()
                try:
                    if isinstance(active, LlamaCppAdapter):
                        if hub == "hf":
                            job = services.pulls.start_hf_download(
                                model=str(body.get("model") or ""),
                                precision=str(body.get("precision") or ""),
                                cache_dir=active.hf_cache_dir,
                            )
                            self._send_json(HTTPStatus.ACCEPTED, job)
                            return
                        if hub in {"local_gguf", "localfs"}:
                            entry = active.gguf_store.register_local(
                                name=str(body.get("model") or ""),
                                local_path=str(body.get("localPath") or ""),
                                model_type=str(body.get("modelType") or "llm"),
                            )
                            self._send_json(
                                HTTPStatus.OK,
                                {
                                    "id": None,
                                    "target": entry["id"],
                                    "hub": hub,
                                    "status": "completed",
                                    "percent": 100,
                                    "message": f"Linked local GGUF: {entry['id']}",
                                    "entry": entry,
                                },
                            )
                            return
                        raise ModelActionError("Supported model sources for llama.cpp: hf, local_gguf.")

                    job = services.pulls.start_pull(
                        model=str(body.get("model") or ""),
                        precision=str(body.get("precision") or "") or None,
                        model_hub=hub,
                        local_path=str(body.get("localPath") or "") or None,
                        model_type=str(body.get("modelType") or "") or None,
                    )
                    self._send_json(HTTPStatus.ACCEPTED, job)
                except ModelActionError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path in ("/api/drafters/download", "/api/drafters/remove"):
                body = self._read_json_body(max_bytes=4_096)
                if body is None:
                    return
                active = services.runtimes.get_active()
                try:
                    is_llama = isinstance(active, LlamaCppAdapter)
                    drafter_id = str(body.get("id") or "")
                    repo, file = drafters.parse_id(drafter_id)
                    if path == "/api/drafters/remove":
                        if is_llama:
                            active.stop_if_drafting_with(drafter_id)
                        drafters.remove(active.hf_cache_dir, drafter_id)
                        self._send_json(HTTPStatus.OK, {"removed": drafter_id})
                        return
                    job = services.pulls.start_drafter_download(repo=repo, file=file, cache_dir=active.hf_cache_dir)
                    self._send_json(HTTPStatus.ACCEPTED, job)
                except ModelActionError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/models/remove":
                body = self._read_json_body(max_bytes=8_192)
                if body is None:
                    return
                active = services.runtimes.get_active()
                try:
                    res = active.remove_model(
                        str(body.get("target") or ""),
                        allow_whole_model=bool(body.get("allowWholeModel", False)),
                    )
                    self._send_json(HTTPStatus.OK, res)
                except ModelActionError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/conversations":
                body = self._read_json_body(max_bytes=16_384)
                if body is None:
                    return
                active = services.runtimes.get_active()
                try:
                    conv = services.conversations.create_conversation(
                        title=str(body.get("title") or "New Chat"),
                        model=str(body.get("model") or ""),
                        runtime=str(body.get("runtime") or active.runtime_id),
                    )
                except ConversationStoreError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.CREATED, conv)
                return

            if path.startswith("/api/conversations/") and path.endswith("/rename"):
                conv_id = urllib.parse.unquote(
                    path.removeprefix("/api/conversations/").removesuffix("/rename")
                )
                body = self._read_json_body(max_bytes=8_192)
                if body is None:
                    return
                try:
                    updated = services.conversations.rename_conversation(conv_id, str(body.get("title") or ""))
                except (ConversationStoreError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                if not updated:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Conversation not found"})
                    return
                self._send_json(HTTPStatus.OK, updated)
                return

            if path.startswith("/api/conversations/") and path.endswith("/messages"):
                conv_id = urllib.parse.unquote(
                    path.removeprefix("/api/conversations/").removesuffix("/messages")
                )
                body = self._read_json_body()
                if body is None:
                    return
                msgs = body.get("messages")
                if not isinstance(msgs, list):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "messages list required"})
                    return
                active = services.runtimes.get_active()
                try:
                    updated = services.conversations.save_messages(
                        conv_id,
                        msgs,
                        model=str(body.get("model")) if body.get("model") is not None else None,
                        runtime=str(body.get("runtime") or active.runtime_id),
                        auto_title=str(body.get("autoTitle")) if body.get("autoTitle") else None,
                    )
                except ConversationStoreError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                    return
                if not updated:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Conversation not found"})
                    return
                self._send_json(HTTPStatus.OK, updated)
                return

            if path == "/api/chat":
                self._handle_chat_proxy()
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def _handle_file_extract(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return
            if length <= 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Empty file upload"})
                return
            if length > MAX_UPLOAD_BYTES:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"error": f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit"},
                )
                return
            raw_name = self.headers.get("X-Filename", "upload.txt")
            filename = urllib.parse.unquote(raw_name)
            data = self.rfile.read(length)
            try:
                self._send_json(HTTPStatus.OK, extract_file_text(filename, data))
            except FileExtractionError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def _handle_chat_proxy(self) -> None:
            body = self._read_json_body()
            if body is None:
                return
            model = str(body.get("model") or "").strip()
            prompt = str(body.get("prompt") or "").strip()
            if not model:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "model is required"})
                return
            if not prompt:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "prompt is required"})
                return

            history = body.get("history") if isinstance(body.get("history"), list) else []
            attachments = body.get("attachments") if isinstance(body.get("attachments"), list) else []
            search_context = str(body.get("searchContext") or "")
            enable_think = bool(body.get("enableThink", False))
            web_search = bool(body.get("webSearch", False))
            search_provider = str(body.get("searchProvider") or "").strip() or None
            force_search = bool(body.get("forceSearch", False))

            active = services.runtimes.get_active()
            resolved_profile = services.profiles.resolve(model)
            eff_profile = resolved_profile["effective"]
            if has_image_attachments(attachments) and active.supports_vision(model) is False:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {
                        "error": (
                            f"Model '{model}' is text-only (no vision support / mmproj projector). "
                            "Select a VLM model (such as Qwen3.5-4B or Ministral-3-3B) or remove the image."
                        )
                    },
                )
                return

            try:
                prep_res = active.prepare_model(
                    model,
                    env_report=services.environment,
                    profile=eff_profile,
                )
            except (ModelActionError, FileNotFoundError, RuntimeError, TimeoutError) as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            ctx_tokens = active.effective_context_tokens(
                services.environment,
                model=model,
                profile=eff_profile,
            )
            max_prompt_chars = compute_prompt_char_budget(ctx_tokens, enable_think=enable_think)

            if web_search and not search_context:
                budgeted = budget_context(
                    history=history,
                    attachments=attachments,
                    search_context="",
                    user_prompt=prompt,
                    max_prompt_chars=max_prompt_chars,
                    system_prompt_override=eff_profile.get("systemPrompt"),
                    has_search_tool=not force_search,
                )
                base_disclosures: list[str] = []
                for d in [*(prep_res.get("disclosures") or []), *(budgeted["disclosures"] or [])]:
                    if isinstance(d, str) and d and d not in base_disclosures:
                        base_disclosures.append(d)

                def _build_req(
                    *,
                    api_messages: list[dict[str, object]],
                    max_tokens: int,
                    tools: list[dict[str, object]] | None = None,
                ) -> dict[str, object]:
                    return active.build_chat_request(
                        model=model,
                        api_messages=api_messages,
                        enable_think=enable_think,
                        max_tokens=max_tokens,
                        context_tokens=ctx_tokens,
                        profile=eff_profile,
                        tools=tools,
                    )

                def _fallback_budget(sc_text: str) -> dict[str, object]:
                    return budget_context(
                        history=history,
                        attachments=attachments,
                        search_context=sc_text,
                        user_prompt=prompt,
                        max_prompt_chars=max_prompt_chars,
                        system_prompt_override=eff_profile.get("systemPrompt"),
                        has_search_tool=False,
                    )

                try:
                    proxy_agentic_chat_stream(
                        self,
                        base_url=str(active.base_url),
                        build_request_fn=_build_req,
                        api_messages=budgeted["apiMessages"],
                        user_prompt=prompt,
                        context_tokens=ctx_tokens,
                        enable_think=enable_think,
                        max_tokens_override=eff_profile.get("maxTokens"),
                        disclosures=base_disclosures,
                        search_fn=lambda q, distill=False: run_search(
                            q,
                            config_store=services.search_config,
                            provider_override=search_provider,
                            distill=distill,
                        ),
                        fallback_budget_fn=_fallback_budget,
                        force_direct_search=force_search,
                        max_tool_rounds=3,
                        searxng_reader_url=(
                            str(services.search_config.get_public().get("searxngUrl") or "")
                            if (search_provider or services.search_config.get_public().get("defaultProvider")) == "searxng"
                            else None
                        ),
                    )
                except ChatProxyError as exc:
                    self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
                return

            budgeted = budget_context(
                history=history,
                attachments=attachments,
                search_context=search_context,
                user_prompt=prompt,
                max_prompt_chars=max_prompt_chars,
                system_prompt_override=eff_profile.get("systemPrompt"),
            )
            max_tokens = compute_max_tokens(
                context_tokens=ctx_tokens,
                api_messages=budgeted["apiMessages"],
                enable_think=enable_think,
                max_tokens_override=eff_profile.get("maxTokens"),
            )
            req_info = active.build_chat_request(
                model=model,
                api_messages=budgeted["apiMessages"],
                enable_think=enable_think,
                max_tokens=max_tokens,
                context_tokens=ctx_tokens,
                profile=eff_profile,
            )
            combined_disclosures: list[str] = []
            for d in [
                *(prep_res.get("disclosures") or []),
                *(budgeted["disclosures"] or []),
                *(req_info.get("disclosures") or []),
            ]:
                if isinstance(d, str) and d and d not in combined_disclosures:
                    combined_disclosures.append(d)
            try:
                proxy_chat_stream(
                    self,
                    base_url=str(req_info["baseUrl"]),
                    model=model,
                    api_messages=budgeted["apiMessages"],
                    enable_think=enable_think,
                    disclosures=combined_disclosures,
                    max_tokens=max_tokens,
                    payload_override=req_info["payload"],
                    fallback_payload=req_info.get("fallbackPayload"),
                    fallback_payloads=req_info.get("fallbackPayloads"),
                )
            except ChatProxyError as exc:
                self._send_json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})

    return GenieChatXHandler


def create_http_server(
    *,
    port: int,
    services: AppServices | None = None,
) -> tuple[ThreadingHTTPServer, AppServices]:
    """Create a configured ThreadingHTTPServer bound to 127.0.0.1."""
    svc = services or create_services(port=port)
    server = ThreadingHTTPServer(("127.0.0.1", port), create_handler(svc))
    svc.port = server.server_port
    return server, svc
