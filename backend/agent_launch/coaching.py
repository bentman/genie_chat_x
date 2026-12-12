"""Hints that help a local model along, the same for every agent.

These only ever add information. Nothing here limits what the model or agent may do.
Notes are worked out only from the conversation itself, so each turn repeats the
earlier ones exactly and the start of the prompt stays reusable.
"""

from __future__ import annotations

import re
from typing import Any

_COMMAND_ARGUMENTS = {"cmd", "command", "commandline"}
# Waiting on a running program legitimately gives the same answer many times.
_WAITING_TOOL = re.compile(r"wait|poll|stdin|status|output|sleep", re.IGNORECASE)
_VARIES = re.compile(r"Chunk ID: \w+|\d{4}-\d\d-\d\d|\d+(?:[.:]\d+)+")
_NOT_FROM_THE_USER = ("[System note]", "[Image returned", "<system-reminder>")

SHELL_NOTE = """This PC runs Windows, and shell commands run in PowerShell. Linux forms such as &&, ||, ls -la, find, \
head, grep and /dev/null may not work in it. PowerShell equivalents:
- list files: Get-ChildItem -Name
- find files: Get-ChildItem -Recurse -Name -Filter *.md
- read a file: Get-Content README.md
- read the first lines: Get-Content README.md -TotalCount 50
- search in files: Select-String -Path *.md -Pattern word
- run two commands: separate them with ;"""
REPEAT_NOTE = "\n\n[Note: this exact call already gave this same result earlier. A different approach may work better.]"


def needs_shell_note(tools: list[dict[str, Any]]) -> bool:
    """True when the agent can run commands but offers no Bash tool."""
    functions = [tool["function"] for tool in tools]
    if any(f["name"].lower() == "bash" for f in functions):
        return False
    return any(_COMMAND_ARGUMENTS & {p.lower() for p in f["parameters"].get("properties") or {}} for f in functions)


def note_repeats(messages: list[dict[str, Any]]) -> None:
    """Point out repeated identical tool results, in place. The model decides what to do next."""
    calls: dict[str, tuple[str, str]] = {}
    seen: set[tuple[str, str, str]] = set()
    for message in messages:
        for call in message.get("tool_calls") or []:
            calls[call["id"]] = (call["function"]["name"], call["function"]["arguments"])
        content = message.get("content")
        if message["role"] == "user" and not (isinstance(content, str) and content.startswith(_NOT_FROM_THE_USER)):
            seen = set()
        if message["role"] != "tool":
            continue
        name, arguments = calls.get(message["tool_call_id"], ("", ""))
        if _WAITING_TOOL.search(name):
            continue
        key = (name, arguments, _VARIES.sub("", content))
        if key in seen:
            message["content"] = content + REPEAT_NOTE
        seen.add(key)
