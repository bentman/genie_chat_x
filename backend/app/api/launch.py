"""Coding-agent helper: launch commands, the last chosen model, and a safe hand-over.

Used by the app window (`launch_ui.js`) and by `genie.cmd` (`agent_launch`).
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from app.environment import app_data_dir

REPO_ROOT = Path(__file__).resolve().parents[3]
POLL_SECONDS = 25.0
# A window that has not asked again within this time is treated as closed.
WINDOW_GONE_SECONDS = 4.0
AGENT_LABELS = {
    "claude": "Claude Code",
    "codex": "Codex CLI",
    "copilot": "Copilot CLI",
    "agy": "Antigravity CLI",
}


def shim_dir() -> Path:
    """Folder that `genie --install` adds to the user's PATH."""
    return app_data_dir() / "bin"


def launch_commands(model: str) -> list[dict[str, Any]]:
    """PowerShell commands for each agent, short when `genie` is already on PATH."""
    found = shutil.which("genie")
    on_path = bool(found) and os.path.normcase(os.path.dirname(str(found))) == os.path.normcase(str(shim_dir()))
    script = str(REPO_ROOT / "genie.cmd").replace("'", "''")
    start = "genie" if on_path else f"& '{script}'"
    quoted = model.replace("'", "''")
    return [
        {
            "id": agent,
            "label": label,
            "installed": shutil.which(agent) is not None,
            "command": f"{start} {agent}" + (f" --model '{quoted}'" if model else ""),
        }
        for agent, label in AGENT_LABELS.items()
    ]


class LaunchHelper:
    """Remembers the chosen model and coordinates closing the app's windows."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (app_data_dir() / "launch_selection.json")
        self._changed = threading.Condition()
        self._state = "idle"  # idle | asking | closing
        self._windows: dict[str, dict[str, Any]] = {}

    def selected_model(self) -> str | None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        model = data.get("model") if isinstance(data, dict) else None
        return model if isinstance(model, str) and model else None

    def select_model(self, model: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"model": model}), encoding="utf-8")
        tmp.replace(self.path)

    def wait(self, window: str, timeout: float = POLL_SECONDS) -> str:
        """Long poll from one app window; returns as soon as it has something to do."""
        deadline = time.monotonic() + timeout
        with self._changed:
            info = self._windows.setdefault(window, {"waiting": 0, "answer": None})
            info["waiting"] += 1
            try:
                while True:
                    if self._state == "closing" or (self._state == "asking" and info["answer"] is None):
                        return self._state
                    left = deadline - time.monotonic()
                    if left <= 0:
                        return "idle"
                    self._changed.wait(left)
            finally:
                info["waiting"] -= 1
                info["seen"] = time.monotonic()

    def answer(self, window: str, busy_reason: str) -> None:
        """Record a window's reply: an empty reason means it is safe to close."""
        with self._changed:
            if window in self._windows:
                self._windows[window]["answer"] = busy_reason
                self._windows[window]["seen"] = time.monotonic()

    def command(self, action: str) -> dict[str, Any]:
        """Handle `ask`, `cancel`, `close`, or `status` from the launcher."""
        with self._changed:
            if action == "ask":
                self._state = "asking"
                for info in self._windows.values():
                    info["answer"] = None
            elif action == "cancel":
                self._state = "idle"
            elif action == "close":
                self._state = "closing"
            elif action != "status":
                raise ValueError("Unknown hand-over action.")
            self._changed.notify_all()
            now = time.monotonic()
            self._windows = {
                key: info
                for key, info in self._windows.items()
                if info["waiting"] or now - info.get("seen", 0.0) < WINDOW_GONE_SECONDS
            }
            answers = [info["answer"] for info in self._windows.values()]
            return {
                "windows": len(answers),
                "ready": bool(answers) and all(a == "" for a in answers),
                "busy": next((a for a in answers if a), None),
            }
