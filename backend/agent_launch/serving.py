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
from app.api.geniex import GenieXManager, find_geniex_binary
from app.api.model_catalog import gpu_reserve_bytes
from app.runtimes import ModelProfileStore, RuntimeRegistry, read_gguf_metadata
from app.runtimes.profiles import GENIEX_APP_OPTIONS, parse_extra_options

# Agents spend 12,000 to 17,000 tokens on instructions and tools before the first question (measured at 32K).
TARGET_CONTEXT = 32768
SMALLEST_CONTEXT = 24576
# Ways to store the conversation on the GPU, each smaller than the one before (llama.cpp's own default first).
KV_TYPES = ("f16", "q8_0", "q5_0", "q4_0")
# Extra llama options that already decide what the memory steps would change.
_MEMORY_OPTIONS = {
    "ctx-size", "cache-type-k", "cache-type-v", "gpu-layers", "n-gpu-layers", "kv-offload", "no-kv-offload", "fit", "flash-attn",
}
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

    def _model_facts(self, choice: Choice) -> dict[str, Any]:
        """Return the model's GGUF metadata; empty when it cannot be read."""
        if not self.is_geniex:
            return (self.adapter._lookup_entry(choice.id) or {}).get("ggufMeta") or {}  # type: ignore[attr-defined]
        data_dir = Path(os.environ.get("GENIEX_DATADIR") or Path.home() / ".cache" / "geniex")
        precision = choice.id.rsplit(":", 1)[-1].lower()
        folder = data_dir / "models" / str(choice.entry["name"])
        files = [f for f in sorted(folder.glob("*.gguf")) if not f.name.lower().startswith("mmproj")]
        match = next((f for f in files if precision in f.name.lower()), None)
        return read_gguf_metadata(match) if match else {}

    def _refuse_short_model(self, choice: Choice) -> tuple[dict[str, Any], int | None]:
        """Return (metadata, model maximum); refuse a model too short for coding agents."""
        meta = self._model_facts(choice)
        limit = meta.get("contextLength") if isinstance(meta.get("contextLength"), int) else None
        if limit and limit < SMALLEST_CONTEXT:
            raise LaunchError(
                f"{choice.id} can only hold {limit:,} tokens. Coding agents need at least {SMALLEST_CONTEXT:,}; "
                "please choose another model."
            )
        return meta, limit

    def _memory_plans(self, profile: dict[str, Any], meta: dict[str, Any], want: int) -> list[tuple[dict[str, Any], str | None]]:
        """Ways to load the model, the app's saved settings first, each needing less GPU memory; with a note for the user."""
        llama = profile.get("llama") or {}
        extra = {name for name, _ in parse_extra_options(llama.get("extraOptions") or "")}
        if (
            self.adapter.runtime_id != "llama-cuda" or meta.get("expertCount")
            or llama.get("gpuLayers") is not None or extra & _MEMORY_OPTIONS
        ):
            return [(profile, None)]  # the app sizes these itself, or the user already has

        def plan(**changes: Any) -> dict[str, Any]:
            return {**profile, "llama": {**llama, **changes}}

        plans: list[tuple[dict[str, Any], str | None]] = [(profile, None)]
        if llama.get("noKvOffload") is not True:
            saved = max(KV_TYPES.index(llama.get(key) or "f16") for key in ("kvCacheTypeK", "kvCacheTypeV"))
            if llama.get("flashAttn") != "off":  # llama.cpp cannot compress the conversation without it
                for kind in KV_TYPES[saved + 1 :]:
                    plans.append((
                        plan(kvCacheTypeK=kind, kvCacheTypeV=kind),
                        f"Storing the conversation in a smaller format ({kind[:2].upper()}) so {want:,} tokens fit on the graphics card.",
                    ))
            if llama.get("noKvOffload") is None:
                plans.append((
                    {**plan(noKvOffload=True), "contextSize": want},
                    f"Keeping the conversation in system RAM so {want:,} tokens fit. Replies will be slower.",
                ))
        plans.append((
            {**profile, "contextSize": want},
            f"This model and {want:,} tokens do not fit on the graphics card, so part of it runs from system RAM. Replies will be slower.",
        ))
        return plans

    def _fits_gpu(self, choice: Choice, profile: dict[str, Any], context: int) -> bool | None:
        """Whether the whole model fits the GPU at this context, by llama's own calculator; None when it cannot tell."""
        adapter: Any = self.adapter
        env = self.registry.environment
        gpu = next((g for g in env.get("gpus") or [] if g.get("vendor") == "nvidia"), {})
        binary, entry = adapter._resolve_binary(env), adapter._lookup_entry(choice.id)
        if not (binary and entry and gpu.get("freeVramBytes")):
            return None
        llama = profile.get("llama") or {}
        options = ["--cache-type-k", llama.get("kvCacheTypeK") or "f16", "--cache-type-v", llama.get("kvCacheTypeV") or "f16"]
        if llama.get("noKvOffload"):
            options.append("--no-kv-offload")
        used = adapter._fitted_gpu_bytes(binary, entry, context, options)
        if used is None:
            return None
        drafter, _ = adapter._select_drafter(binary, entry, profile)
        projector = Path(str(entry.get("mmprojPath") or ""))
        need = used[0] + (drafter["memoryBytes"] if drafter else 0) + (projector.stat().st_size if projector.is_file() else 0)
        return need <= gpu["freeVramBytes"] - gpu_reserve_bytes(gpu.get("totalVramBytes"))

    def _load_llama(self, choice: Choice, profile: dict[str, Any], meta: dict[str, Any], want: int, *, fixed: bool) -> tuple[dict[str, Any], int, list[str]]:
        """Load with the app's settings, giving up GPU memory step by step only while `want` tokens do not fit."""
        env = self.registry.environment
        plans = [(profile, None)] if fixed else self._memory_plans(profile, meta, want)
        if len(plans) > 1:
            self.adapter.refresh_free_memory(env, settle=True)  # type: ignore[attr-defined]
        for position, (plan, note) in enumerate(plans, 1):
            last = position == len(plans)
            if not last and self._fits_gpu(choice, plan, want) is False:
                continue
            prepared = self._start_llama(choice.id, plan)
            context = self.adapter.effective_context_tokens(env, model=choice.id, profile=plan)
            if last or context >= want:
                break
        return plan, context, [*([note] if note else []), *(prepared.get("disclosures") or [])]

    def start(
        self,
        choice: Choice,
        *,
        context: int | None = None,
        thinking: bool | None = None,
    ) -> tuple[LocalModel, list[str]]:
        """Start serving with the app's saved settings; returns the ready model and any notes for the user."""
        profile = self.profiles.resolve(choice.id)["effective"]
        env = self.registry.environment
        meta, limit = self._refuse_short_model(choice)
        want = min(limit, TARGET_CONTEXT) if limit else TARGET_CONTEXT
        saved = profile.get("contextSize") or self.adapter.context_override  # type: ignore[attr-defined]
        notes: list[str] = []
        if context:
            if limit and context > limit:
                notes.append(f"This model holds at most {limit:,} tokens, so --context {context:,} was lowered.")
                context = limit
            profile = {**profile, "contextSize": context}
        elif saved and saved < want:
            notes.append(f"The context length saved in GenieChatX ({saved:,}) is too short for coding agents; using {want:,} for this session.")
            profile = {**profile, "contextSize": want}

        if self.is_geniex:
            used = self.adapter.effective_context_tokens(env, model=choice.id, profile=profile)
            self._refuse_short_context(used)
            profile = {**profile, "contextSize": used}
            self._start_geniex(choice.id, used)
            notes += self.adapter.prepare_model(choice.id, env_report=env, profile=profile).get("disclosures") or []
        else:
            fixed = bool(context or (saved and saved >= want))
            profile, used, more = self._load_llama(choice, profile, meta, want, fixed=fixed)
            self._refuse_short_context(used)
            notes += more
        if used < TARGET_CONTEXT:
            notes.append(f"This session has {used:,} tokens of context. Longer tasks may run out of room.")

        think = profile.get("think") or {}
        if thinking is None:
            thinking = bool(think.get("defaultEnabled"))
        elif thinking and think.get("supported") is False:
            notes.append("This model has no thinking mode, so --think has no effect.")
        model = LocalModel(
            name=choice.id,
            context=used,
            build_request=self.adapter.build_chat_request,  # type: ignore[attr-defined]
            profile=profile,
            vision=bool(self.adapter.supports_vision(choice.id)),  # type: ignore[attr-defined]
            thinking=thinking,
            supports_tool_choice=not self.is_geniex,
        )
        return model, notes

    @staticmethod
    def _refuse_short_context(context: int) -> None:
        if context < SMALLEST_CONTEXT:
            raise LaunchError(
                f"Only {context:,} tokens of context fit in free memory; coding agents need at least {SMALLEST_CONTEXT:,}. "
                f"Close other apps, choose a smaller model, or pass --context {SMALLEST_CONTEXT} to try anyway."
            )

    def _start_geniex(self, model: str, context: int) -> None:
        binary = find_geniex_binary()
        if not binary:
            raise LaunchError("GenieX was not found. Please install it, or open GenieChatX for setup help.")
        host = self.url.removeprefix("http://")
        extra = parse_extra_options(self.adapter.extra_options or "", GENIEX_APP_OPTIONS)  # type: ignore[attr-defined]
        self._process = subprocess.Popen(
            [
                binary, "--skip-update", "serve", "--host", host, "--origins", self.url,
                "--keepalive", str(KEEPALIVE_SECONDS),
                *(f"--{name}={value}" for name, value in extra), "--model", model, "--nctx", str(context),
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

    def _start_llama(self, model: str, profile: dict[str, Any]) -> dict[str, Any]:
        adapter: Any = self.adapter
        adapter.stop_owned()  # so the guard below protects the new process, not one from an earlier step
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
