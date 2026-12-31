"""How each coding agent is found and pointed at the gateway, for one session only.

Every recipe uses the agent's own per-session mechanism. The user's saved agent
configuration is never edited.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from agent_launch.common import MODEL_ALIAS

# Agents are built for about 200,000 tokens. Below this, some defaults overfill the context by
# themselves, so they are scaled down; from here up, each agent keeps its own.
ROOMY_CONTEXT = 100_000
CLAUDE_FILE_READ_DEFAULT = 25_000  # Claude Code's own per-file read limit, in tokens


@dataclass
class Session:
    """What a recipe needs to know about the running gateway."""

    url: str
    key: str
    context: int
    model_name: str
    folder: Path  # temporary; deleted when the session ends
    mcp: bool = False  # load the user's MCP servers; their tools can fill much of a small context

    def write_json(self, name: str, payload: object) -> str:
        path = self.folder / name
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return str(path)

    @property
    def reply_limit(self) -> int:
        # Below 64K, cap at 4,096 so the agent keeps room for files and compaction.
        cap = 4_096 if self.context < 65_536 else 32_000
        return min(cap, self.context // 4)


@dataclass
class Launch:
    """Extra arguments (placed before the user's own) and environment changes."""

    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    unset: tuple[str, ...] = ()  # inherited variables, or prefixes ending in *, to drop


@dataclass(frozen=True)
class Agent:
    id: str
    label: str
    install_url: str
    recipe: Callable[[Session], Launch]

    def find(self) -> str | None:
        return shutil.which(self.id)


def _claude(session: Session) -> Launch:
    env = {
        "ANTHROPIC_BASE_URL": session.url,
        "ANTHROPIC_AUTH_TOKEN": session.key,
        "ANTHROPIC_API_KEY": "",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": MODEL_ALIAS,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL_ALIAS,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL_ALIAS,
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(session.context),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(session.reply_limit),
        "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
        "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "API_TIMEOUT_MS": "3600000",
    }
    # Claude's default is 25,000 per file, and it reads several files at once: a first turn that fills the
    # context cannot be compacted. A share of the context per file keeps room; it can read the rest in parts.
    file_read = max(2048, session.context // 16)
    if file_read < CLAUDE_FILE_READ_DEFAULT:
        env["CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS"] = str(file_read)
    settings = session.write_json("claude.settings.json", {"env": env})
    return Launch(
        args=["--settings", settings, "--model", MODEL_ALIAS, *([] if session.mcp else ["--strict-mcp-config"])],
        unset=("ANTHROPIC_*", "CLAUDE_CODE_USE_*"),
    )


def _listed_servers(agent: str, *options: str) -> list[str]:
    """MCP servers the agent would start here, by its own account; none when it cannot say."""
    program = shutil.which(agent)
    if not program:
        return []
    try:
        done = subprocess.run([program, *options, "mcp", "list", "--json"], capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
        found = json.loads(done.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return []
    # Codex lists servers with their names; Copilot maps names to servers.
    servers = found.get("mcpServers") or {} if isinstance(found, dict) else {s.get("name"): s for s in found}
    return [name for name, server in servers.items() if name and server.get("enabled") is not False]


def _broken_codex_servers() -> list[str]:
    """Names of the user's Codex MCP servers whose program is gone, e.g. after a Codex app update."""
    home = Path(os.environ.get("CODEX_HOME") or Path.home() / ".codex")
    try:
        import tomllib  # Python 3.11+; on 3.10 the check is skipped
    except ImportError:
        return []
    try:
        servers = tomllib.loads((home / "config.toml").read_text(encoding="utf-8")).get("mcp_servers") or {}
    except (OSError, ValueError):
        return []
    broken = []
    for name, server in servers.items():
        command = str(server.get("command") or "") if isinstance(server, dict) else ""
        if not os.path.isabs(command) or not re.fullmatch(r"[\w-]+", name):
            continue
        try:
            os.stat(command)
        except FileNotFoundError:
            broken.append(name)
        except OSError:
            pass  # present but not readable by us
    return broken


def _codex_offers(flag: str) -> bool:
    """Whether the installed Codex lists this flag; older releases stop on one they do not know."""
    codex = shutil.which("codex")
    if not codex:
        return False
    try:
        done = subprocess.run([codex, "--help"], capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return False
    return flag.encode() in done.stdout


def _unwanted_codex_servers(session: Session) -> list[str]:
    if session.mcp:
        return _broken_codex_servers()
    # Codex stops on a setting for a server that only a plugin provides, so plugins are left out of the list.
    names = _listed_servers("codex", "-c", "features.plugins=false", "-c", "features.apps=false")
    return [name for name in names if re.fullmatch(r"[\w-]+", name)]


def _codex(session: Session) -> Launch:
    provider = "model_providers.genie"
    overrides = {
        "model_provider": "genie",
        f"{provider}.name": "genie-launch",
        f"{provider}.base_url": f"{session.url}/v1",
        f"{provider}.wire_api": "responses",
        f"{provider}.env_key": "GENIE_SESSION_KEY",
        f"{provider}.requires_openai_auth": False,
        f"{provider}.supports_websockets": False,
        f"{provider}.stream_idle_timeout_ms": 3600000,
        "model_context_window": session.context,
        "model_auto_compact_token_limit": session.context * 3 // 4,
        # Account connectors run on OpenAI's servers and alone can overfill a local model.
        # Web search does too, but the gateway drops it, so it needs no setting here.
        "features.apps": False,
        **{f"mcp_servers.{name}.enabled": False for name in _unwanted_codex_servers(session)},
    }
    if session.context < ROOMY_CONTEXT:
        # Desktop-app plugins add tools and instructions a small context has no room for.
        overrides["features.plugins"] = False
    # Codex has deprecated -c for keys with a flag of their own.
    args = ["--model", MODEL_ALIAS]
    if _codex_offers("--no-daemon"):
        # -c settings and the session key only reach a Codex that runs on its own; saying so avoids a warning.
        args.append("--no-daemon")
    for key, value in overrides.items():
        args += ["-c", f"{key}={json.dumps(value)}"]
    return Launch(args=args, env={"GENIE_SESSION_KEY": session.key})


def _copilot(session: Session) -> Launch:
    registry = {
        "providers": [
            {"name": "genie", "type": "openai", "baseUrl": f"{session.url}/v1", "bearerToken": session.key}
        ],
        "models": [
            {
                "id": MODEL_ALIAS,
                "provider": "genie",
                "maxPromptTokens": session.context - session.reply_limit,
                "maxOutputTokens": session.reply_limit,
                "capabilities": {"supports": {"toolCalls": True}},
            }
        ],
    }
    unwanted = [] if session.mcp else _listed_servers("copilot")
    return Launch(
        args=["--model", f"genie/{MODEL_ALIAS}", *(f"--disable-mcp-server={name}" for name in unwanted)],
        env={
            "COPILOT_PROVIDERS_CONFIG": session.write_json("copilot.providers.json", registry),
            # No GitHub sign-in, repository indexing, telemetry or cloud models in a local session.
            "COPILOT_OFFLINE": "true",
        },
        unset=("COPILOT_PROVIDER_*", "COPILOT_MODEL"),
    )


def _agy(session: Session) -> Launch:
    if session.context < 24_576:
        raise ValueError(
            f"Antigravity CLI needs at least 24,576 tokens of context for its built-in instructions and tools "
            f"(only {session.context:,} available). Pass --context 32768 (or 24576) or choose a smaller model."
        )
    # agy 1.6.1 rejects some intermediate sizes (e.g. 40,960 / 49,152) with maxMessageTokens=0;
    # clamp sizes between 32K and 64K to 32,768 so agy always gets a valid budget.
    agy_max = 32_768 if 32_768 <= session.context < 65_536 else session.context
    max_output = min(session.reply_limit, 4_096 if agy_max < 65_536 else 32_000)
    # Registering the model shows its real name and lets agy compact before its context is full.
    model = {
        "modelName": f"gemini-api://{session.url.removeprefix('http://')}/models/{MODEL_ALIAS}",
        "label": f"{session.model_name} (local)",
        "maxTokens": agy_max,
        "maxOutputTokens": max_output,
    }
    settings = {"modelProvider": "gemini", "customModelsConfig": {"customModels": {MODEL_ALIAS: model}}}
    return Launch(
        args=["--settings", session.write_json("agy.settings.json", settings), "--model", MODEL_ALIAS],
        env={"GEMINI_API_KEY": session.key, "GOOGLE_GEMINI_BASE_URL": session.url},
    )


AGENTS: dict[str, Agent] = {
    agent.id: agent
    for agent in (
        Agent("claude", "Claude Code", "https://code.claude.com/docs", _claude),
        Agent("codex", "Codex CLI", "https://developers.openai.com/codex/cli/", _codex),
        Agent("copilot", "Copilot CLI", "https://github.com/features/copilot/cli/", _copilot),
        Agent("agy", "Antigravity CLI", "https://antigravity.google/docs/cli/install", _agy),
    )
}


def build_environment(launch: Launch, inherited: dict[str, str]) -> dict[str, str]:
    def dropped(name: str) -> bool:
        upper = name.upper()
        return any(upper.startswith(u[:-1]) if u.endswith("*") else upper == u for u in launch.unset)

    return {**{k: v for k, v in inherited.items() if not dropped(k)}, **launch.env}
