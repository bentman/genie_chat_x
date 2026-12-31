"""The `genie` command."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from agent_launch.agents import AGENTS, Agent, Session, build_environment
from agent_launch.serving import SMALLEST_CONTEXT, Choice, LaunchError, ModelServer

FOLDER_PREFIX = "genie-launch-"
IN_USE = "in-use"

EXAMPLES = """examples:
  genie claude                          use the model last chosen in GenieChatX
  genie codex --model <name>            use a particular installed model
  genie copilot -- -p "explain this"    everything after -- goes to the agent

agents: claude, codex, copilot, agy
"""


def say(message: str) -> None:
    # stderr, so an agent's own output can still be piped or saved.
    print(f"genie: {message}", file=sys.stderr, flush=True)


def interactive() -> bool:
    return sys.stdin is not None and sys.stdin.isatty() and sys.stderr.isatty()


def ask(question: str) -> str:
    print(f"genie: {question} ", end="", file=sys.stderr, flush=True)
    return input().strip()


def confirm(question: str) -> bool:
    return interactive() and ask(f"{question} [Y/n]").lower() in ("", "y", "yes")


def parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Split off everything after `--` for the agent, then parse the launcher's own options."""
    split = argv.index("--") if "--" in argv else len(argv)
    own, passed = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser(
        prog="genie",
        description="Run a coding agent on a local GenieChatX model.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("agent", nargs="?", choices=list(AGENTS), metavar="agent", help="coding agent to start")
    parser.add_argument("model_name", nargs="?", metavar="model", help="same as --model")
    parser.add_argument("--model", help="installed model to use")
    parser.add_argument("--context", type=int, metavar="TOKENS", help="context size (default: the one saved in GenieChatX, or what fits in memory)")
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, help="turn the model's thinking on or off")
    parser.add_argument("--mcp", action="store_true", help="also load your MCP servers (left out by default to save context)")
    parser.add_argument("--list", action="store_true", help="list installed models and agents")
    parser.add_argument("--install", action="store_true", help="make `genie` work from any folder")
    parser.add_argument("--uninstall", action="store_true", help="undo --install")
    args = parser.parse_args(own)
    args.model = args.model or args.model_name
    if args.context is not None and not SMALLEST_CONTEXT <= args.context <= 1_048_576:
        parser.error(f"--context must be between {SMALLEST_CONTEXT} and 1048576.")
    if not (args.agent or args.list or args.install or args.uninstall):
        parser.print_help()
        raise SystemExit(0)
    return args, passed


def match_model(wanted: str, choices: list[Choice]) -> Choice:
    """Find an installed model by full id, name without its quant, or an unambiguous part of it."""
    low = wanted.strip().lower()
    for test in (
        lambda c: c.id.lower() == low,
        lambda c: c.id.lower().rsplit(":", 1)[0] == low,
        lambda c: low in c.id.lower(),
    ):
        found = [c for c in choices if test(c)]
        if len(found) == 1:
            return found[0]
        if found:
            raise LaunchError(f"'{wanted}' matches several models: {', '.join(c.id for c in found)}. Please be more specific.")
    installed = ", ".join(c.id for c in choices) or "none"
    raise LaunchError(f"'{wanted}' is not installed. Installed models: {installed}. Add models in GenieChatX under Settings > Models.")


def choose_model(wanted: str | None, remembered: str | None, choices: list[Choice]) -> Choice:
    if wanted:
        choice = match_model(wanted, choices)
        if choice.unusable_reason:
            raise LaunchError(f"{choice.id} cannot be used: {choice.unusable_reason}.")
        return choice
    usable = [c for c in choices if not c.unusable_reason]
    if not usable:
        raise LaunchError("No suitable model is installed. Open GenieChatX, choose Models, and download a GGUF model first.")
    for choice in usable:
        if choice.id == remembered:
            return choice
    if len(usable) == 1:
        return usable[0]
    if not interactive():
        raise LaunchError(f"Please choose a model with --model: {', '.join(c.id for c in usable)}")
    say("Which model?")
    for number, choice in enumerate(usable, 1):
        print(f"  {number}. {choice.id}", file=sys.stderr)
    while True:
        answer = ask(f"Number 1-{len(usable)}:")
        if answer.isdigit() and 1 <= int(answer) <= len(usable):
            return usable[int(answer) - 1]


def run_agent(command: list[str], environment: dict[str, str]) -> int:
    """Run the agent in this terminal. Ctrl+C belongs to the agent, not to the launcher."""
    previous = {
        sig: signal.signal(sig, lambda *_: None)
        for sig in (signal.SIGINT, getattr(signal, "SIGBREAK", None))
        if sig is not None
    }
    try:
        return subprocess.Popen(command, env=environment).wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def clear_old_folders(root: Path) -> None:
    """Remove session folders left by a launcher that was closed abruptly, never one still in use."""
    for folder in root.glob(f"{FOLDER_PREFIX}*"):
        try:
            # Windows refuses to delete the marker while its launcher still has it open.
            (folder / IN_USE).unlink()
        except FileNotFoundError:
            try:
                if time.time() - folder.stat().st_mtime < 86400:
                    continue  # may be starting right now
            except OSError:
                continue
        except OSError:
            continue
        shutil.rmtree(folder, ignore_errors=True)


def launch(agent: Agent, args: argparse.Namespace, passed: list[str]) -> int:
    from agent_launch.app_handoff import close_app
    from agent_launch.gateway import Gateway
    from app.api.launch import LaunchHelper
    from run import find_running_instance_port

    executable = agent.find()
    if not executable:
        raise LaunchError(f"{agent.label} is not installed, or '{agent.id}' is not on your PATH. See {agent.install_url}")

    server = ModelServer()
    gateway = None
    clear_old_folders(Path(tempfile.gettempdir()))
    folder = Path(tempfile.mkdtemp(prefix=FOLDER_PREFIX))
    marker = open(folder / IN_USE, "w", encoding="utf-8")
    try:
        # Settle the model first: a typo should not cost the user their open app.
        choice = choose_model(args.model, LaunchHelper().selected_model(), server.choices())
        port = find_running_instance_port()
        if port is not None:
            close_app(port, confirm=confirm, say=say)
        say(f"Starting {choice.id}...")
        model, notes = server.start(choice, context=args.context, thinking=args.think)
        for note in notes:
            say(note)
        gateway = Gateway(model, log_path=os.environ.get("GENIE_LAUNCH_LOG") or None)
        gateway.start()
        session = Session(gateway.url, gateway.key, model.context, model.name, folder, mcp=args.mcp)
        recipe = agent.recipe(session)
        say(f"Opening {agent.label} with {model.context:,} tokens of context. The first reply can take a while.")
        return run_agent([executable, *recipe.args, *passed], build_environment(recipe, dict(os.environ)))
    finally:
        if gateway is not None:
            gateway.stop()
        server.stop()
        marker.close()
        shutil.rmtree(folder, ignore_errors=True)


def show_list() -> None:
    server = ModelServer()
    try:
        print("Models:")
        for choice in server.choices():
            print(f"  {choice.id}" + (f"  (not usable: {choice.unusable_reason})" if choice.unusable_reason else ""))
        print("Agents:")
        for agent in AGENTS.values():
            print(f"  {agent.id:<8} {agent.label}" + ("" if agent.find() else "  (not installed)"))
    finally:
        server.stop()


def main(argv: list[str] | None = None) -> int:
    args, passed = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        if args.install or args.uninstall:
            from agent_launch import install

            if args.install:
                install.install()
                say("Done. Open a new terminal, go to your project folder, and type: genie claude")
            else:
                install.uninstall()
                say("Removed. Terminals that are already open may still find `genie` until they are closed.")
            return 0
        if args.list:
            show_list()
            return 0
        return launch(AGENTS[args.agent], args, passed)
    except KeyboardInterrupt:
        say("Cancelled.")
        return 130
    except (LaunchError, OSError, RuntimeError, ValueError) as exc:
        say(str(exc))
        return 1
