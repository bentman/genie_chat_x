"""Background model download and import jobs."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from app.api.geniex import find_geniex_binary, get_disk_info, get_memory_info
from app.api.model_support import (
    ModelActionError,
    _ANSI_RE,
    _hf_repo_disk_bytes,
    _path_size_bytes,
    _resolve_hf_token,
)
from app.environment import llama_download_command_prefix, llama_hf_cache_dir

_LOGGER = logging.getLogger(__name__)

_PCT_RE = re.compile(r"(\d{1,3})%")


class PullJobManager:
    """Runs `geniex pull` / `llama download` in background jobs and tracks progress."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, object]] = {}
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

    def stop_all(self) -> None:
        """Terminate any active background download subprocesses cleanly."""
        with self._lock:
            procs = list(self._procs.values())
            self._procs.clear()
        for proc in procs:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=3)
                except (OSError, subprocess.SubprocessError):
                    try:
                        proc.kill()
                        proc.wait(timeout=3)
                    except (OSError, subprocess.SubprocessError):
                        if proc.poll() is None:
                            _LOGGER.warning("Could not stop model pull process %s", proc.pid, exc_info=True)

    def has_active(self) -> bool:
        """Return True while any download or import is running."""
        with self._lock:
            return any(job.get("status") == "running" for job in self._jobs.values())

    def get_job(self, job_id: str) -> dict[str, object] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def _update(self, job_id: str, **fields: object) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)

    def start_pull(
        self,
        *,
        model: str,
        precision: str | None = None,
        model_hub: str = "hf",
        local_path: str | None = None,
        model_type: str | None = None,
    ) -> dict[str, object]:
        exe = find_geniex_binary()
        if not exe:
            raise ModelActionError("geniex.exe not found.")

        hub = (model_hub or "hf").strip().lower()
        clean_model = (model or "").strip()
        clean_prec = (precision or "").strip()

        if hub not in {"aihub", "hf", "localfs"}:
            raise ModelActionError("Supported hubs: aihub, hf, localfs.")
        if not clean_model:
            raise ModelActionError("Model name is required.")

        if hub == "hf":
            if not clean_prec:
                raise ModelActionError(
                    "Hugging Face downloads require an explicit quant/precision selection."
                )
            target = f"{clean_model}:{clean_prec}"
            cmd = [exe, "pull", target, "--model-hub", "hf"]
        elif hub == "aihub":
            target = f"{clean_model}:{clean_prec}" if clean_prec else clean_model
            cmd = [exe, "pull", target, "--model-hub", "aihub"]
        else:
            raw_path = (local_path or "").strip()
            if not raw_path:
                raise ModelActionError("Local path is required for localfs import.")
            src_path = Path(raw_path)
            if not src_path.exists():
                raise ModelActionError(f"Local path does not exist: {raw_path}")
            if src_path.is_file() and src_path.suffix.lower() != ".zip":
                raise ModelActionError(
                    "GenieX localfs requires a model directory or an AI Hub .zip archive (place a standalone .gguf file inside a folder and select that folder)."
                )
            mtype = (model_type or "llm").strip().lower()
            if mtype not in {"llm", "vlm"}:
                raise ModelActionError("model_type must be 'llm' or 'vlm'.")

            needed = _path_size_bytes(src_path)
            free_bytes = get_disk_info()["freeBytes"]
            if needed > 0 and needed >= free_bytes:
                raise ModelActionError("Not enough free disk space to copy model into GenieX cache.")

            slug = clean_model if clean_model.startswith("local/") else f"local/{clean_model}"
            target = slug
            cmd = [
                exe,
                "pull",
                slug,
                "--model-hub",
                "localfs",
                "--local-path",
                str(src_path),
                "--model-type",
                mtype,
            ]

        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "target": target,
            "hub": hub,
            "expectedPrecision": clean_prec or None,
            "status": "running",
            "percent": 0,
            "message": f"Starting pull for {target}…",
            "error": None,
            "createdAt": time.time(),
        }
        with self._lock:
            self._jobs[job_id] = job

        thread = threading.Thread(
            target=self._run_job,
            args=(job_id, cmd, clean_model, clean_prec, hub),
            daemon=True,
        )
        thread.start()
        return dict(job)

    def _stream_pull_process(
        self,
        job_id: str,
        cmd: list[str],
        *,
        env: dict[str, str] | None = None,
        tool_label: str = "pull",
    ) -> None:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        lines: list[str] = []
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            creationflags=flags,
        )
        with self._lock:
            self._procs[job_id] = proc
        try:
            assert proc.stdout is not None
            buf = b""
            while True:
                chunk = proc.stdout.read(256)
                if not chunk:
                    break
                buf += chunk
                parts = re.split(rb"[\r\n]+", buf)
                buf = parts[-1]
                for raw_line in parts[:-1]:
                    text = _ANSI_RE.sub("", raw_line.decode("utf-8", errors="replace")).strip()
                    if not text:
                        continue
                    lines.append(text)
                    lines = lines[-40:]
                    pct_match = _PCT_RE.search(text)
                    if pct_match:
                        self._update(
                            job_id,
                            percent=min(99, int(pct_match.group(1))),
                            message=text[:140],
                        )
                    elif any(tok in text.lower() for tok in ("fetching", "copy", "downloading", "manifest", "mmproj")):
                        self._update(job_id, message=text[:140])

            code = proc.wait()
        finally:
            with self._lock:
                self._procs.pop(job_id, None)

        if code != 0:
            tail = " ".join(lines[-5:])
            if any(tok in tail.lower() for tok in ("401", "403", "gated", "unauthorized", "forbidden")):
                raise ModelActionError(
                    "Gated or private Hugging Face model: accept the license on Hugging Face and authenticate locally via `hf auth login` or HF_TOKEN."
                )
            raise ModelActionError(tail or f"{tool_label} exited with code {code}")

    def _run_job(
        self,
        job_id: str,
        cmd: list[str],
        model_name: str,
        expected_prec: str,
        hub: str,
    ) -> None:
        try:
            from app.api.models import list_installed_models

            self._stream_pull_process(job_id, cmd, tool_label="geniex pull")
            installed = list_installed_models()
            expected_name = model_name if hub != "localfs" or model_name.startswith("local/") else f"local/{model_name}"
            matched = next((m for m in installed if m["name"] == expected_name), None)
            if not matched:
                self._update(
                    job_id,
                    status="failed",
                    error=f"Download exited cleanly but '{expected_name}' was not found in geniex list --format json.",
                )
                return
            if expected_prec and expected_prec not in matched["precisions"]:
                self._update(
                    job_id,
                    status="failed",
                    error=f"Requested precision '{expected_prec}' not found after pull (got {matched['precisions']}).",
                )
                return

            self._update(
                job_id,
                status="completed",
                percent=100,
                message=f"Ready: {matched['name']} ({', '.join(matched['precisions'])})",
            )
        except ModelActionError as exc:
            self._update(job_id, status="failed", error=str(exc), message=str(exc))
        except (OSError, subprocess.SubprocessError) as exc:
            _LOGGER.warning("Model pull job %s failed: %s", job_id, exc, exc_info=True)
            self._update(job_id, status="failed", error=str(exc), message=str(exc))
        except Exception as exc:
            _LOGGER.exception("Unexpected failure in model pull job %s", job_id)
            self._update(job_id, status="failed", error=str(exc), message=str(exc))

    def _download_hf_file(
        self,
        *,
        job_id: str,
        repo: str,
        revision: str,
        file_name: str,
        size: int,
        expected_sha256: str,
        dest_dir: Path,
        done_before: int = 0,
        total_bytes: int = 0,
    ) -> int:
        """Stream one Hugging Face file into dest_dir atomically and verify size/SHA-256."""
        from app.api.model_catalog import _USER_AGENT

        target = dest_dir / file_name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and size and target.stat().st_size == size:
            return done_before + size
        part = target.with_name(f"{target.name}.{job_id}.part")
        request = urllib.request.Request(
            f"https://huggingface.co/{repo}/resolve/{revision}/{urllib.parse.quote(file_name)}",
            headers={"User-Agent": _USER_AGENT},
        )
        token = _resolve_hf_token()
        if token:
            # Not passed on when Hugging Face redirects to its file host.
            request.add_unredirected_header("Authorization", f"Bearer {token}")
        digest, done = hashlib.sha256(), 0
        overall = total_bytes or size
        try:
            with urllib.request.urlopen(request, timeout=30) as response, part.open("wb") as out:
                while chunk := response.read(1024 * 1024):
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if overall:
                        cur = done_before + done
                        self._update(
                            job_id,
                            percent=min(99, cur * 100 // overall),
                            message=f"Downloading {file_name} ({cur / 1024**2:.0f} / {overall / 1024**2:.0f} MiB)",
                        )
            if (size and done != size) or (expected_sha256 and digest.hexdigest() != expected_sha256):
                raise ModelActionError("The download was incomplete or damaged. Please try again.")
            part.replace(target)
            return done_before + done
        except BaseException:
            part.unlink(missing_ok=True)
            raise

    def start_hf_download(
        self,
        *,
        model: str,
        precision: str,
        cache_dir: Path | None = None,
    ) -> dict[str, object]:
        """Download a Hugging Face GGUF quant (+ optional mmproj) directly via Python into the shared HF cache."""
        clean_repo = (model or "").strip().strip("/")
        clean_prec = (precision or "").strip()
        if "/" not in clean_repo:
            raise ModelActionError("Repository must be in '<owner>/<repo>' format.")
        if not clean_prec:
            raise ModelActionError("Hugging Face downloads require an explicit quant/precision selection.")

        target = f"{clean_repo}:{clean_prec}"
        root = (cache_dir or llama_hf_cache_dir()).expanduser().resolve()
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "target": target,
            "hub": "hf",
            "expectedPrecision": clean_prec,
            "status": "running",
            "percent": 0,
            "message": f"Preparing Hugging Face download for {target}…",
            "error": None,
            "createdAt": time.time(),
        }
        with self._lock:
            self._jobs[job_id] = job
        threading.Thread(
            target=self._run_hf_model_download,
            args=(job_id, clean_repo, clean_prec, root),
            daemon=True,
        ).start()
        return dict(job)

    def _run_hf_model_download(self, job_id: str, repo: str, precision: str, cache_dir: Path) -> None:
        from app.api.model_catalog import _hf_get_json, analyze_hf_siblings

        try:
            info = _hf_get_json(f"https://huggingface.co/api/models/{repo}?blobs=true")
            info = info if isinstance(info, dict) else {}
            siblings = info.get("siblings") or []
            revision = str(info.get("sha") or "")
            if not siblings or not re.fullmatch(r"[0-9a-f]{7,64}", revision):
                raise ModelActionError(f"Repository '{repo}' is unavailable on Hugging Face.")
            analyzed = analyze_hf_siblings(siblings, avail_bytes=get_memory_info()["availBytes"], total_bytes=get_memory_info()["totalBytes"])
            variant = next(
                (v for v in analyzed["variants"] if str(v["precision"]).upper() == precision.upper()),
                None,
            )
            if not variant:
                raise ModelActionError(f"Precision '{precision}' was not found in '{repo}'.")

            by_name = {str(s.get("rfilename") or ""): s for s in siblings if isinstance(s, dict)}
            wanted_files = list(variant["files"])
            best_proj = analyzed.get("bestProjector")
            if isinstance(best_proj, dict) and best_proj.get("file"):
                wanted_files.append(str(best_proj["file"]))

            total_bytes = sum(int((by_name.get(f) or {}).get("size") or 0) for f in wanted_files)
            if total_bytes and total_bytes >= get_disk_info(cache_dir)["freeBytes"]:
                raise ModelActionError("Not enough free disk space for this model.")

            owner, repo_slug = repo.split("/", 1)
            repo_dir = cache_dir / f"models--{owner}--{repo_slug}"
            snap_dir = repo_dir / "snapshots" / revision
            done_so_far = 0
            for fname in wanted_files:
                meta = by_name.get(fname) or {}
                size = int(meta.get("size") or 0)
                sha = str((meta.get("lfs") or {}).get("sha256") or "")
                done_so_far = self._download_hf_file(
                    job_id=job_id,
                    repo=repo,
                    revision=revision,
                    file_name=fname,
                    size=size,
                    expected_sha256=sha,
                    dest_dir=snap_dir,
                    done_before=done_so_far,
                    total_bytes=total_bytes,
                )

            ref_file = repo_dir / "refs" / "main"
            ref_file.parent.mkdir(parents=True, exist_ok=True)
            ref_file.write_text(revision, encoding="utf-8")
            self._update(job_id, status="completed", percent=100, message=f"Ready: {repo} ({precision})")
        except (ModelActionError, urllib.error.URLError, OSError, ValueError) as exc:
            _LOGGER.warning("HF model download %s failed: %s", job_id, exc)
            self._update(job_id, status="failed", error=f"Download failed: {exc}", message=str(exc))

    def start_llama_pull(
        self,
        *,
        model: str,
        precision: str,
        binary: str | None = None,
        cache_dir: Path | None = None,
        use_cache_env: bool = False,
        expected_bytes: int = 0,
    ) -> dict[str, object]:
        """Compatibility wrapper: download Hugging Face GGUF models via Python HF downloader."""
        return self.start_hf_download(model=model, precision=precision, cache_dir=cache_dir)

    def start_drafter_pull(
        self,
        *,
        repo: str,
        file: str,
        binary: str,
        cache_dir: Path | None = None,
        use_cache_env: bool = False,
        expected_bytes: int = 0,
    ) -> dict[str, object]:
        """Pull one drafter file with `llama download`."""
        cmd = [*llama_download_command_prefix(binary), "-hf", repo, "--hf-file", file, "--no-mmproj"]
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "target": f"{repo}/{file}",
            "hub": "hf",
            "status": "running",
            "percent": 0,
            "message": f"Starting download of drafter {file}…",
            "error": None,
            "createdAt": time.time(),
        }
        with self._lock:
            self._jobs[job_id] = job
        threading.Thread(
            target=self._run_llama_job,
            args=(job_id, cmd, repo, "drafter", binary, cache_dir, use_cache_env, int(expected_bytes or 0), file),
            daemon=True,
        ).start()
        return dict(job)

    def start_drafter_download(self, *, repo: str, file: str, cache_dir: Path) -> dict[str, object]:
        """Download one drafter file from Hugging Face without llama.cpp, into the same cache folders it uses."""
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id, "target": f"{repo}/{file}", "hub": "hf", "status": "running", "percent": 0,
            "message": f"Starting download of drafter {file}…", "error": None, "createdAt": time.time(),
        }
        with self._lock:
            self._jobs[job_id] = job
        threading.Thread(target=self._run_drafter_download, args=(job_id, repo, file, cache_dir), daemon=True).start()
        return dict(job)

    def _run_drafter_download(self, job_id: str, repo: str, file: str, cache_dir: Path) -> None:
        from app.api.model_catalog import _hf_get_json

        try:
            info = _hf_get_json(f"https://huggingface.co/api/models/{repo}?blobs=true")
            info = info if isinstance(info, dict) else {}
            found = next((s for s in info.get("siblings") or [] if s.get("rfilename") == file), None)
            revision = str(info.get("sha") or "")
            if not found or not re.fullmatch(r"[0-9a-f]{7,64}", revision):
                raise ModelActionError("The drafter file is no longer on Hugging Face.")
            size = int(found.get("size") or 0)
            if size >= get_disk_info(cache_dir)["freeBytes"]:
                raise ModelActionError("Not enough free disk space for this drafter.")
            snap_dir = cache_dir / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
            expected = str((found.get("lfs") or {}).get("sha256") or "")
            self._download_hf_file(
                job_id=job_id,
                repo=repo,
                revision=revision,
                file_name=file,
                size=size,
                expected_sha256=expected,
                dest_dir=snap_dir,
            )
            self._update(job_id, status="completed", percent=100, message=f"Ready: {file}")
        except (ModelActionError, urllib.error.URLError, OSError, ValueError) as exc:
            _LOGGER.warning("Drafter download %s failed: %s", job_id, exc)
            self._update(job_id, status="failed", error=f"Download failed: {exc}", message=str(exc))

    def _run_llama_job(
        self,
        job_id: str,
        cmd: list[str],
        repo_name: str,
        expected_prec: str,
        binary: str,
        cache_dir: Path | None,
        use_cache_env: bool,
        expected_bytes: int = 0,
        drafter_file: str | None = None,
    ) -> None:
        from app.api.drafters import installed_path
        from app.runtimes.llamacpp_adapter import list_hf_cached_models

        stop_poll = threading.Event()
        poll_thread: threading.Thread | None = None
        try:
            env = None
            token = _resolve_hf_token()
            if token or (use_cache_env and cache_dir is not None):
                env = os.environ.copy()
                if token and not env.get("HF_TOKEN"):
                    env["HF_TOKEN"] = token
                if use_cache_env and cache_dir is not None:
                    env["LLAMA_CACHE"] = str(cache_dir.resolve())

            owner, repo_slug = repo_name.split("/", 1)
            root = (cache_dir or llama_hf_cache_dir()).expanduser().resolve()
            repo_dir = root / f"models--{owner}--{repo_slug}"
            baseline_bytes = _hf_repo_disk_bytes(repo_dir)

            def _poll_progress() -> None:
                while not stop_poll.wait(0.5):
                    cur_bytes = _hf_repo_disk_bytes(repo_dir)
                    downloaded = max(0, cur_bytes - baseline_bytes)
                    if downloaded <= 0:
                        continue
                    if expected_bytes > 0:
                        pct = min(99, max(1, int((downloaded * 100) / expected_bytes)))
                        msg = (
                            f"Downloading {repo_name}:{expected_prec} "
                            f"({downloaded / (1024**3):.2f} / {expected_bytes / (1024**3):.2f} GiB)"
                        )
                    else:
                        pct = 0
                        msg = f"Downloading {repo_name}:{expected_prec} ({downloaded / (1024**3):.2f} GiB)"
                    self._update(job_id, percent=pct, message=msg)

            ref = repo_dir / "refs" / "main"
            model_ref = ref.read_text(encoding="utf-8") if drafter_file and ref.is_file() else None
            if model_ref and not any((repo_dir / "snapshots" / model_ref.strip()).rglob("*.gguf")):
                model_ref = None

            poll_thread = threading.Thread(target=_poll_progress, daemon=True)
            poll_thread.start()
            try:
                self._stream_pull_process(job_id, cmd, env=env, tool_label="llama download")
            finally:
                stop_poll.set()
                poll_thread.join(timeout=1.0)
                # A newer revision holding only the drafter must not take the place of the model's.
                if model_ref:
                    ref.write_text(model_ref, encoding="utf-8")

            if drafter_file:
                if installed_path(root, repo_name, drafter_file) is None:
                    self._update(job_id, status="failed", error="The drafter file was not found after the download.")
                else:
                    self._update(job_id, status="completed", percent=100, message=f"Ready: {drafter_file}")
                return

            installed = list_hf_cached_models(
                binary,
                cache_dir=cache_dir,
                use_cache_env=use_cache_env,
            )
            matched = next((m for m in installed if str(m["name"]).lower() == repo_name.lower()), None)
            if not matched:
                self._update(
                    job_id,
                    status="failed",
                    error=f"Download exited cleanly but '{repo_name}' was not found in llama serve --cache-list.",
                )
                return
            precs = [str(p) for p in (matched.get("precisions") or [])]
            if expected_prec and not any(p.upper() == expected_prec.upper() for p in precs):
                self._update(
                    job_id,
                    status="failed",
                    error=f"Requested precision '{expected_prec}' not found after pull (got {precs}).",
                )
                return

            self._update(
                job_id,
                status="completed",
                percent=100,
                message=f"Ready: {matched['name']} ({', '.join(precs)})",
            )
        except ModelActionError as exc:
            self._update(job_id, status="failed", error=str(exc), message=str(exc))
        except (OSError, subprocess.SubprocessError) as exc:
            _LOGGER.warning("Llama pull job %s failed: %s", job_id, exc, exc_info=True)
            self._update(job_id, status="failed", error=str(exc), message=str(exc))
        except Exception as exc:
            _LOGGER.exception("Unexpected failure in llama pull job %s", job_id)
            self._update(job_id, status="failed", error=str(exc), message=str(exc))
