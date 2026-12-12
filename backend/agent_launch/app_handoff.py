"""Closes a running GenieChatX safely, so its model does not compete for memory."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from agent_launch.serving import LaunchError

ASK_SECONDS = 12.0
CLOSE_SECONDS = 20.0


class RunningApp:
    """Talks to GenieChatX through the same token-protected API its own window uses."""

    def __init__(self, port: int) -> None:
        self.base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{self.base}/", timeout=5) as response:
            page = response.read().decode("utf-8")
        match = re.search(r"window\.__GENIE_CHAT_X__ = (\{.*?\});", page)
        if not match:
            raise LaunchError("GenieChatX is open but could not be contacted. Please quit it and try again.")
        self.token = str(json.loads(match.group(1))["token"])

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Session-Token": self.token},
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))

    def alive(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base}/health", timeout=1.5):
                return True
        except (urllib.error.URLError, TimeoutError, OSError):
            return False


def close_app(port: int, *, confirm: Callable[[str], bool], say: Callable[[str], None]) -> None:
    """Ask every app window to finish up, then quit the app the normal way."""
    say("Closing GenieChatX to free memory...")
    try:
        app = RunningApp(port)
        status = app.post("/api/launch/handoff", {"action": "ask"})
        deadline = time.monotonic() + ASK_SECONDS
        try:
            while status["windows"] and not status["ready"] and not status["busy"] and time.monotonic() < deadline:
                time.sleep(0.25)
                status = app.post("/api/launch/handoff", {"action": "status"})
            if status["busy"]:
                raise LaunchError(f"GenieChatX is still in use: {status['busy']} Finish that, then try again.")
            if status["windows"] and not status["ready"]:
                raise LaunchError("GenieChatX did not answer. Please use its Quit App button, then try again.")
            if status["downloading"]:
                raise LaunchError("GenieChatX is downloading a model. Let it finish, then try again.")
            if not status["windows"] and not confirm("GenieChatX is running with no open window. Stop it?"):
                raise LaunchError("GenieChatX was left running, so the agent was not started.")
        except BaseException:
            app.post("/api/launch/handoff", {"action": "cancel"})
            raise
        app.post("/api/launch/handoff", {"action": "close"})
        time.sleep(0.5)  # let the windows hear it before the server goes away
        app.post("/api/app/shutdown", {})
    except urllib.error.HTTPError as exc:
        raise LaunchError(
            "The GenieChatX that is open is an older version. Please use its Quit App button, then try again."
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LaunchError(f"GenieChatX could not be closed ({exc}). Please quit it and try again.") from exc

    deadline = time.monotonic() + CLOSE_SECONDS
    while app.alive():
        if time.monotonic() > deadline:
            raise LaunchError("GenieChatX is taking too long to close. Please try again in a moment.")
        time.sleep(0.25)
