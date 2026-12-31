"""Chooses a model and context, then runs a private model server for one agent session.

Hardware detection, installed models, saved settings and llama.cpp launch flags all
come from GenieChatX's own code; nothing is written back to its files.
"""

from __future__ import annotations

import ctypes
import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_launch.engine import LocalModel
from app.api.geniex import GenieXManager, find_geniex_binary, get_memory_info
from app.api.model_catalog import TIGHT_FIT_LIMIT, choose_fitting_context, context_steps, estimate_llama_fit
from app.runtimes import ModelProfileStore, RuntimeRegistry, read_gguf_metadata

# Agents spend thousands of tokens on instructions and tools before the first question.
UNREPORTED_CONTEXT = 65536  # assumed when a model does not say how much it can hold
COMFORTABLE_CONTEXT = TIGHT_FIT_LIMIT
SMALLEST_CONTEXT = 16384
KEEPALIVE_SECONDS = 86400
START_SECONDS = 300.0


class LaunchError(Exception):
    """A problem explained in words the user can act on."""


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class Choice:
    """An installed model: its id and the catalog entry it came from."""

    id: str
    entry: dict[str, Any]

    @property
    def unusable_reason(self) -> str | None:
        if self.entry.get("runtime") == "qairt":
            return "Qualcomm AI Hub models are limited to 4,096 tokens, too few for coding agents"
        return None


class ModelServer:
    """Owns one `geniex serve` or `llama serve` process on its own port."""

    def __init__(self, *, registry: RuntimeRegistry | None = None, profiles: ModelProfileStore | None = None) -> None:
        self.url = f"http://127.0.0.1:{free_port()}"
        self.registry = registry or RuntimeRegistry(
            geniex_manager=GenieXManager(base_url=self.url),
            llama_base_url=self.url,
        )
        self.profiles = profiles or ModelProfileStore()
        self.adapter = self.registry.get_active()
        self.is_geniex = self.adapter.runtime_id == "geniex"
        self._process: subprocess.Popen[bytes] | None = None
        self._job = _KillOnCloseJob()

    def choices(self) -> list[Choice]:
        found: list[Choice] = []
        for entry in self.adapter.list_installed_models():
            for precision in entry.get("precisions") or [""]:
                found.append(Choice(f"{entry['name']}:{precision}" if precision else str(entry["name"]), entry))
        return found

    def _model_facts(self, choice: Choice) -> tuple[int, dict[str, Any]]:
        """Return (file size, GGUF metadata); metadata is empty when it cannot be read."""
        if not self.is_geniex:
            entry = self.adapter._lookup_entry(choice.id) or {}  # type: ignore[attr-defined]
            return int(entry.get("sizeBytes") or 0), entry.get("ggufMeta") or {}
        data_dir = Path(os.environ.get("GENIEX_DATADIR") or Path.home() / ".cache" / "geniex")
        precision = choice.id.rsplit(":", 1)[-1].lower()
        folder = data_dir / "models" / str(choice.entry["name"])
        files = [f for f in sorted(folder.glob("*.gguf")) if not f.name.lower().startswith("mmproj")]
        match = next((f for f in files if precision in f.name.lower()), None)
        return int(choice.entry.get("sizeBytes") or 0), read_gguf_metadata(match) if match else {}

    def _refuse_short_model(self, choice: Choice) -> tuple[int, dict[str, Any], int | None]:
        """Return (file size, metadata, model maximum); refuse a model too short for coding agents."""
        size, meta = self._model_facts(choice)
        limit = meta.get("contextLength") if isinstance(meta.get("contextLength"), int) else None
        if limit and limit < SMALLEST_CONTEXT:
            raise LaunchError(
                f"{choice.id} can only hold {limit:,} tokens. Coding agents need at least {SMALLEST_CONTEXT:,}; "
                "please choose another model."
            )
        return size, meta, limit

    def pick_context(self, choice: Choice, profile: dict[str, Any], requested: int | None) -> tuple[int, list[str]]:
        """Choose the most context the model supports that also fits this PC, with any warnings to show."""
        size, meta, limit = self._refuse_short_model(choice)
        if requested:
            if limit and requested > limit:
                return limit, [f"This model holds at most {limit:,} tokens, so --context {requested:,} was lowered."]
            return requested, []

        saved = profile.get("contextSize")
        options = context_steps(limit or max(UNREPORTED_CONTEXT, saved if isinstance(saved, int) else 0))
        env = self.registry.environment
        # Read memory now: GenieChatX may have just closed and released its model.
        memory = get_memory_info()
        gpu = next((g for g in env.get("gpus") or [] if g.get("vendor") == "nvidia"), {})
        llama = profile.get("llama") or {}

        def fit(context: int) -> dict[str, Any]:
            return estimate_llama_fit(
                size,
                # GenieX's NPU and GPU share system memory, like a CPU-only PC.
                runtime_id="llama-cpu" if self.is_geniex else self.adapter.runtime_id,
                avail_phys_bytes=memory["availBytes"],
                total_phys_bytes=memory["totalBytes"],
                total_vram_bytes=gpu.get("totalVramBytes"),
                free_vram_bytes=gpu.get("freeVramBytes"),
                context_length=context,
                model_name=str(choice.entry.get("name") or ""),
                quant=choice.id.rsplit(":", 1)[-1],
                layer_count=meta.get("blockCount"),
                architecture=str(meta.get("architecture") or ""),
                head_count_kv=meta.get("headCountKv"),
                global_head_count_kv=meta.get("globalHeadCountKv"),
                slots=1 if self.is_geniex else llama.get("parallel") or 4,
                head_dim_k=meta.get("headDimK"),
                head_dim_v=meta.get("headDimV"),
                kv_type_k=llama.get("kvCacheTypeK"),
                kv_type_v=llama.get("kvCacheTypeV"),
                attention_layers=meta.get("attentionLayers"),
            )

        # A tight fit is worth it for a workable size but not for more; spilling off the GPU never is.
        context, tier = choose_fitting_context(options, fit)
        if tier == "exceeds":
            return context, ["Free memory looks too low for this model. Close other apps if it fails to start or runs slowly."]
        if context < COMFORTABLE_CONTEXT:
            return context, [f"Only {context:,} tokens of context fit in free memory. Longer tasks may run out of room."]
        return context, []

    def start(
        self,
        choice: Choice,
        *,
        context: int | None = None,
        thinking: bool | None = None,
        target_context: int = COMFORTABLE_CONTEXT,
    ) -> tuple[LocalModel, list[str]]:
        """Start serving; returns the ready model and any notes for the user."""
        profile = self.profiles.resolve(choice.id)["effective"]
        if self.is_geniex:
            context, notes = self.pick_context(choice, profile, context)
            profile = {**profile, "contextSize": context}
            self._start_geniex(choice.id, context)
            prepared = self.adapter.prepare_model(choice.id, env_report=self.registry.environment, profile=profile)
        else:
            # llama serve uses the model's own context and fits it to free memory, unless --context is given.
            notes = []
            profile = {k: v for k, v in profile.items() if k != "contextSize"}
            requested = context
            if context:
                context, notes = self.pick_context(choice, profile, context)
                profile["contextSize"] = context
                prepared = self._start_llama(choice.id, profile, model_context=False)
                context = self.adapter.effective_context_tokens(self.registry.environment, model=choice.id, profile=profile)  # type: ignore[attr-defined]
            else:
                _, _, limit = self._refuse_short_model(choice)
                want = min(limit, target_context) if limit else target_context
                prepared = self._start_llama(choice.id, profile, model_context=True)
                context = self.adapter.effective_context_tokens(self.registry.environment, model=choice.id, profile=profile)  # type: ignore[attr-defined]
                llama_cfg = dict(profile.get("llama") or {})
                has_kv_cfg = bool(llama_cfg.get("kvCacheTypeK") or llama_cfg.get("kvCacheTypeV"))
                # Ladder on CUDA: 1) full GPU FP16 KV -> 2) full GPU Q8_0 KV -> 3) GPU weights + RAM KV (-nkvo).
                if context < want and self.adapter.runtime_id == "llama-cuda" and not has_kv_cfg:
                    self.stop()
                    q8_profile = {**profile, "llama": {**llama_cfg, "kvCacheTypeK": "q8_0", "kvCacheTypeV": "q8_0"}}
                    prepared = self._start_llama(choice.id, q8_profile, model_context=True)
                    q8_ctx = self.adapter.effective_context_tokens(self.registry.environment, model=choice.id, profile=q8_profile)  # type: ignore[attr-defined]
                    if q8_ctx > context:
                        profile, context = q8_profile, q8_ctx
                        if context >= want:
                            notes.append(f"Enabled Q8_0 KV cache to fit {context:,} tokens on the GPU.")
                if context < want and self.adapter.runtime_id == "llama-cuda" and not llama_cfg.get("noKvOffload"):
                    self.stop()
                    nkvo_profile = {**profile, "contextSize": want, "llama": {**(profile.get("llama") or {}), "noKvOffload": True}}
                    prepared = self._start_llama(choice.id, nkvo_profile, model_context=False)
                    nkvo_ctx = self.adapter.effective_context_tokens(self.registry.environment, model=choice.id, profile=nkvo_profile)  # type: ignore[attr-defined]
                    if nkvo_ctx > context:
                        profile, context = nkvo_profile, nkvo_ctx
                        notes.append(f"Using system RAM for conversation memory ({context:,} tokens) so the model stays on the GPU.")
            if not requested and context < SMALLEST_CONTEXT:
                raise LaunchError(
                    f"Only {context:,} tokens of context fit in free memory; coding agents need at least "
                    f"{SMALLEST_CONTEXT:,}. Pass --context {SMALLEST_CONTEXT} (or higher) to use more memory, "
                    "or choose a smaller model."
                )
            if context < COMFORTABLE_CONTEXT:
                notes.append(f"Only {context:,} tokens of context fit in free memory. Longer tasks may run out of room.")
        notes += prepared.get("disclosures") or []

        think = profile.get("think") or {}
        if thinking is None:
            thinking = bool(think.get("defaultEnabled"))
        elif thinking and think.get("supported") is False:
            notes.append("This model has no thinking mode, so --think has no effect.")
        model = LocalModel(
            name=choice.id,
            context=context,
            build_request=self.adapter.build_chat_request,  # type: ignore[attr-defined]
            profile=profile,
            vision=bool(self.adapter.supports_vision(choice.id)),  # type: ignore[attr-defined]
            thinking=thinking,
            supports_tool_choice=not self.is_geniex,
        )
        return model, notes

    def _start_geniex(self, model: str, context: int) -> None:
        binary = find_geniex_binary()
        if not binary:
            raise LaunchError("GenieX was not found. Please install it, or open GenieChatX for setup help.")
        host = self.url.removeprefix("http://")
        self._process = subprocess.Popen(
            [
                binary, "--skip-update", "serve", "--host", host, "--origins", self.url,
                "--keepalive", str(KEEPALIVE_SECONDS), "--model", model, "--nctx", str(context),
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self._job.add(self._process)
        manager = self.registry.geniex_manager
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if manager.health_check(timeout=1.0)[0]:
                return
            if self._process.poll() is not None:
                raise LaunchError(f"GenieX stopped while starting (code {self._process.returncode}).")
            time.sleep(0.2)
        raise LaunchError("GenieX did not start within 30 seconds.")

    def _start_llama(self, model: str, profile: dict[str, Any], *, model_context: bool = False) -> dict[str, Any]:
        adapter: Any = self.adapter
        loaded = threading.Event()

        def guard() -> None:
            # prepare_model blocks until the model is loaded; protect its process meanwhile.
            while not loaded.wait(0.05):
                if adapter._process is not None:
                    self._job.add(adapter._process)
                    return

        threading.Thread(target=guard, daemon=True).start()
        try:
            return adapter.prepare_model(
                model,
                env_report=self.registry.environment,
                wait_seconds=START_SECONDS,
                profile=profile,
                model_context=model_context,
            )
        finally:
            loaded.set()

    def stop(self) -> None:
        """Stop only the server this session started."""
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        if not self.is_geniex:
            self.adapter.stop_owned()
        self._job.close()


class _KillOnCloseJob:
    """Windows job object: if this program dies for any reason, so does the model server."""

    _KILL_ON_JOB_CLOSE = 0x2000
    _EXTENDED_LIMITS = 9

    def __init__(self) -> None:
        self._handle: int | None = None
        if sys.platform != "win32":
            return
        from ctypes import wintypes

        class Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class Extended(ctypes.Structure):
            _fields_ = [
                ("Basic", Basic),
                ("IoInfo", ctypes.c_uint64 * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        self._kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self._kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self._kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self._kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = self._kernel32.CreateJobObjectW(None, None)
        limits = Extended()
        limits.Basic.LimitFlags = self._KILL_ON_JOB_CLOSE
        if handle and self._kernel32.SetInformationJobObject(
            handle, self._EXTENDED_LIMITS, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            self._handle = handle

    def add(self, process: subprocess.Popen[bytes]) -> None:
        if self._handle:
            self._kernel32.AssignProcessToJobObject(self._handle, int(process._handle))  # type: ignore[attr-defined]

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            self._kernel32.CloseHandle(handle)
