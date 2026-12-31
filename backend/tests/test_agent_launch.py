"""genie-launch tests. Every agent must pass the same scenarios through the same gateway.

A scripted HTTP server stands in for the model; no model, agent, or user file is touched.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from agent_launch import cli, gateway as gateway_module
from agent_launch.agents import AGENTS, Session, _listed_servers as LISTED_SERVERS, build_environment
from agent_launch.app_handoff import close_app
from agent_launch.coaching import note_repeats
from agent_launch.common import AgentRequest, clean_schema, prepare_messages
from agent_launch.engine import LocalModel
from agent_launch.gateway import Gateway
from agent_launch.install import edit_path
from agent_launch.serving import Choice, LaunchError, ModelServer
from app.api.geniex import GenieXManager
from app.api.launch import AGENT_LABELS, LaunchHelper, launch_commands
from app.runtimes import GenieXAdapter
from app.server import create_http_server, create_services

SCHEMA = {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}


def delta(**fields: object) -> dict[str, object]:
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": None}]}


def finish(reason: str) -> dict[str, object]:
    return {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}


USAGE = {"choices": [], "usage": {"prompt_tokens": 50, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 20}}}
TEXT_REPLY = [delta(content="Hel"), delta(content="lo"), finish("stop"), USAGE]
TOOL_REPLY = [
    delta(tool_calls=[{"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": '{"path":'}}]),
    delta(tool_calls=[{"index": 0, "function": {"arguments": '"a.txt"}'}}]),
    finish("tool_calls"),
    USAGE,
]


class FakeModel:
    """Scripted /v1/chat/completions server; each script entry answers one request."""

    def __init__(self) -> None:
        self.requests: list[dict[str, object]] = []
        self.script: list[object] = []
        self.hung_up = threading.Event()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: object) -> None:
                return

            def do_GET(self) -> None:  # noqa: N802
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                fake.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                answer = fake.script.pop(0)
                if isinstance(answer, tuple):
                    self.send_response(answer[0])
                    self.end_headers()
                    self.wfile.write(json.dumps(answer[1]).encode())
                    return
                self.send_response(200)
                self.end_headers()
                try:
                    for chunk in answer:
                        if isinstance(chunk, float):
                            time.sleep(chunk)
                            continue
                        self.wfile.write(b"data:" + json.dumps(chunk).encode() + b"\n\n")
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    fake.hung_up.set()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Wire:
    """How one agent phrases the shared scenarios, and how its replies are read back."""

    path = ""

    def body(self, stream: bool = True, **extra: object) -> dict[str, object]:
        raise NotImplementedError

    def url(self, stream: bool) -> str:
        return self.path

    def read(self, events: list[dict[str, object]]) -> dict[str, object]:
        """Return {"text", "thinking", "tool": (id, name, args) | None, "finish", "prompt", "error"}."""
        raise NotImplementedError


class ClaudeWire(Wire):
    path = "/v1/messages?beta=true"

    def body(self, stream: bool = True, **extra: object) -> dict[str, object]:
        return {
            "model": "x",
            "max_tokens": 32000,
            "stream": stream,
            "thinking": {"type": "adaptive"},
            "system": [{"type": "text", "text": "SYSTEM", "cache_control": {"type": "ephemeral"}}],
            "messages": [
                {"role": "user", "content": "first"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "secret", "signature": "s"},
                        {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "b"}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "RESULT"}]},
                        {"type": "text", "text": "next"},
                    ],
                },
            ],
            "tools": [
                {"name": "read_file", "description": "Reads", "input_schema": SCHEMA},
                {"type": "web_search_20250305", "name": "web_search"},
            ],
            **extra,
        }

    def read(self, events: list[dict[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {"text": "", "thinking": "", "tool": None, "finish": None, "prompt": None, "error": None}
        block: dict = {}
        raw = ""
        for event in events:
            kind = event["type"]
            if kind == "content_block_start":
                block, raw = event["content_block"], ""
            elif kind == "content_block_delta":
                d = event["delta"]
                out["text"] += d.get("text", "")
                out["thinking"] += d.get("thinking", "")
                raw += d.get("partial_json", "")
            elif kind == "content_block_stop" and block["type"] == "tool_use":
                out["tool"] = (block["id"], block["name"], json.loads(raw))
            elif kind == "message_delta":
                usage = event["usage"]
                out["finish"] = event["delta"]["stop_reason"]
                out["prompt"] = usage["input_tokens"] + usage["cache_read_input_tokens"]
            elif kind == "error":
                out["error"] = event["error"]["message"]
        return out


class CodexWire(Wire):
    path = "/v1/responses"

    def body(self, stream: bool = True, **extra: object) -> dict[str, object]:
        def message(role: str, kind: str, text: str) -> dict[str, object]:
            return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}

        return {
            "model": "x",
            "stream": stream,
            "instructions": "SYSTEM",
            "input": [
                message("user", "input_text", "first"),
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "secret"}]},
                {"type": "function_call", "call_id": "t1", "name": "read_file", "arguments": '{"path":"b"}'},
                {"type": "function_call_output", "call_id": "t1", "output": "RESULT"},
                message("user", "input_text", "next"),
                {"type": "something_new"},
            ],
            "tools": [
                {"type": "function", "name": "read_file", "description": "Reads", "parameters": SCHEMA},
                {"type": "web_search"},
            ],
            **extra,
        }

    def read(self, events: list[dict[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {"text": "", "thinking": "", "tool": None, "finish": None, "prompt": None, "error": None}
        for event in events:
            kind = event["type"]
            if kind == "response.output_text.delta":
                out["text"] += event["delta"]
            elif kind == "response.reasoning_summary_text.delta":
                out["thinking"] += event["delta"]
            elif kind == "response.output_item.done" and event["item"]["type"] == "function_call":
                item = event["item"]
                out["tool"] = (item["call_id"], item["name"], json.loads(item["arguments"]))
            elif kind == "response.completed":
                out["finish"], out["prompt"] = "completed", event["response"]["usage"]["input_tokens"]
            elif kind == "response.failed":
                out["error"] = event["response"]["error"]["message"]
        return out


class CopilotWire(Wire):
    path = "/v1/chat/completions"

    def body(self, stream: bool = True, **extra: object) -> dict[str, object]:
        call = {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"b"}'}}
        return {
            "model": "x",
            "stream": stream,
            "messages": [
                {"role": "system", "content": "SYSTEM"},
                {"role": "user", "content": "first"},
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "t1", "content": "RESULT"},
                {"role": "user", "content": [{"type": "text", "text": "next"}]},
            ],
            "tools": [{"type": "function", "function": {"name": "read_file", "description": "Reads", "parameters": SCHEMA}}],
            **extra,
        }

    def read(self, events: list[dict[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {"text": "", "thinking": "", "tool": None, "finish": None, "prompt": None, "error": None}
        for event in events:
            if "error" in event:
                out["error"] = event["error"]["message"]
                continue
            if event.get("usage"):
                out["prompt"] = event["usage"]["prompt_tokens"]
            for choice in event["choices"]:
                d = choice["delta"]
                out["text"] += d.get("content") or ""
                out["thinking"] += d.get("reasoning_content") or ""
                for call in d.get("tool_calls") or []:
                    out["tool"] = (call["id"], call["function"]["name"], json.loads(call["function"]["arguments"]))
                out["finish"] = choice["finish_reason"] or out["finish"]
        return out


class AgyWire(Wire):
    def url(self, stream: bool) -> str:
        return "/v1beta/models/any:" + ("streamGenerateContent?alt=sse" if stream else "generateContent")

    def body(self, stream: bool = True, **extra: object) -> dict[str, object]:
        return {
            "systemInstruction": {"parts": [{"text": "SYSTEM"}]},
            "contents": [
                {"role": "user", "parts": [{"text": "first"}]},
                {
                    "role": "model",
                    "parts": [{"text": "secret", "thought": True}, {"functionCall": {"name": "read_file", "args": {"path": "b"}}}],
                },
                {"role": "user", "parts": [{"functionResponse": {"name": "read_file", "response": {"output": "RESULT"}}}]},
                {"role": "user", "parts": [{"text": "next"}]},
            ],
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "read_file",
                            "description": "Reads",
                            "parameters": {"type": "OBJECT", "properties": {"path": {"type": "STRING"}}, "required": ["path"]},
                        }
                    ]
                },
                {"googleSearch": {}},
            ],
            **extra,
        }

    def read(self, events: list[dict[str, object]]) -> dict[str, object]:
        out: dict[str, object] = {"text": "", "thinking": "", "tool": None, "finish": None, "prompt": None, "error": None}
        for event in events:
            if "error" in event:
                out["error"] = event["error"]["message"]
                continue
            candidate = event["candidates"][0]
            for part in candidate["content"]["parts"]:
                if "functionCall" in part:
                    call = part["functionCall"]
                    out["tool"] = (call["id"], call["name"], call["args"])
                else:
                    out["thinking" if part.get("thought") else "text"] += part["text"]
            out["finish"] = candidate.get("finishReason") or out["finish"]
            if event.get("usageMetadata"):
                out["prompt"] = event["usageMetadata"]["promptTokenCount"]
        return out


WIRES: dict[str, Wire] = {"claude": ClaudeWire(), "codex": CodexWire(), "copilot": CopilotWire(), "agy": AgyWire()}


class GatewayTestCase(unittest.TestCase):
    context = 32768

    def setUp(self) -> None:
        self.fake = FakeModel()
        self.addCleanup(self.fake.close)
        adapter = GenieXAdapter(manager=GenieXManager(base_url=self.fake.url))
        self.enterContext(mock.patch.object(GenieXAdapter, "list_installed_models", return_value=[]))
        self.gateway = Gateway(
            LocalModel(
                name="org/Model-GGUF:Q4_0",
                context=self.context,
                build_request=adapter.build_chat_request,
                profile={"sampling": {"temperature": 0.1, "top_p": None}},
                thinking=True,
            )
        )
        self.gateway.start()
        self.addCleanup(self.gateway.stop)

    def post(self, path: str, body: dict[str, object], **headers: str) -> tuple[int, bytes]:
        headers = {"Authorization": f"Bearer {self.gateway.key}", **headers}
        request = urllib.request.Request(self.gateway.url + path, json.dumps(body).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.read()

    def stream(self, wire: Wire, **extra: object) -> dict[str, object]:
        status, raw = self.post(wire.url(True), wire.body(**extra))
        self.assertEqual(status, 200, raw)
        lines = [line[6:] for line in raw.decode().splitlines() if line.startswith("data: ")]
        return wire.read([json.loads(line) for line in lines if line != "[DONE]"])

    def each_agent(self):
        self.assertEqual(set(WIRES), set(AGENTS))
        for name, wire in WIRES.items():
            with self.subTest(agent=name):
                self.fake.requests.clear()
                self.fake.script.clear()
                yield name, wire


class SharedAgentScenarios(GatewayTestCase):
    def test_text_reply_and_identical_upstream_history(self) -> None:
        for _, wire in self.each_agent():
            self.fake.script = [TEXT_REPLY]
            reply = self.stream(wire)
            self.assertEqual((reply["text"], reply["tool"], reply["prompt"]), ("Hello", None, 50))
            self.assertIn(reply["finish"], ("end_turn", "completed", "stop", "STOP"))

            sent = self.fake.requests[0]
            self.assertEqual([m["role"] for m in sent["messages"]], ["system", "user", "assistant", "tool", "user"])
            system, _, assistant, result, last = sent["messages"]
            self.assertEqual((system["content"], result["content"], last["content"]), ("SYSTEM", "RESULT", "next"))
            self.assertEqual(assistant["tool_calls"][0]["id"], result["tool_call_id"])
            self.assertEqual(json.loads(assistant["tool_calls"][0]["function"]["arguments"]), {"path": "b"})
            self.assertEqual([t["function"]["name"] for t in sent["tools"]], ["read_file"])
            self.assertEqual(sent["tools"][0]["function"]["parameters"], SCHEMA)
            self.assertNotIn("secret", json.dumps(sent))
            self.assertEqual((sent["nctx"], sent["temperature"]), (self.context, 0.1))
            self.assertLess(sent["max_tokens"], self.context)

    def test_tool_call(self) -> None:
        for _, wire in self.each_agent():
            self.fake.script = [TOOL_REPLY]
            self.assertEqual(self.stream(wire)["tool"], ("call_1", "read_file", {"path": "a.txt"}))

    def test_thinking_is_kept_apart_from_the_answer(self) -> None:
        for _, wire in self.each_agent():
            for script in (
                [delta(reasoning_content="hmm"), delta(content="ok"), finish("stop")],
                [delta(content="<thi"), delta(content="nk>hmm</think>ok"), finish("stop")],
            ):
                self.fake.script = [script]
                reply = self.stream(wire)
                self.assertEqual((reply["thinking"], reply["text"]), ("hmm", "ok"))

    def test_non_streaming_reply(self) -> None:
        for _, wire in self.each_agent():
            self.fake.script = [TOOL_REPLY]
            status, raw = self.post(wire.url(False), wire.body(stream=False))
            self.assertEqual(status, 200)
            self.assertIn("a.txt", raw.decode())
            self.assertIn("read_file", raw.decode())

    def test_model_errors_are_reported_not_retried(self) -> None:
        for _, wire in self.each_agent():
            self.fake.script = [(500, {"error": "boom"})]
            status, raw = self.post(wire.url(True), wire.body())
            self.assertEqual(status, 400)
            self.assertIn("boom", raw.decode())
            self.assertEqual(len(self.fake.requests), 1)

            self.fake.script = [[delta(content="par"), {"error": {"message": "broke"}}]]
            reply = self.stream(wire)
            self.assertEqual(reply["text"], "par")
            self.assertIn("broke", reply["error"])

            self.fake.script = [[delta(content="cut")]]
            self.assertIn("before finishing", self.stream(wire)["error"])

    def test_context_overflow_uses_the_wording_each_agent_compacts_on(self) -> None:
        wording = {
            "claude": "prompt is too long",
            "codex": "context_length_exceeded",
            "copilot": "context_length_exceeded",
            "agy": "exceeds the maximum number of tokens",
        }
        for name, wire in self.each_agent():
            # Reported by the model server (GenieX's own wording)...
            self.fake.script = [[{"code": -200103, "error": "SDKError(Input prompt too long)"}]]
            status, raw = self.post(wire.url(True), wire.body())
            self.assertEqual(status, 200 if name == "codex" else 400)
            self.assertIn(wording[name], raw.decode())
            # ...and caught before it is even sent.
            with mock.patch.object(self.gateway.engine.model, "context", 300):
                status, raw = self.post(wire.url(True), wire.body())
            self.assertIn(wording[name], raw.decode())
            self.assertEqual(len(self.fake.requests), 1)

    def test_slow_replies_keep_the_connection_alive(self) -> None:
        with mock.patch.object(gateway_module, "PING_SECONDS", 0.05):
            for _, wire in self.each_agent():
                self.fake.script = [[0.3, *TEXT_REPLY]]
                status, raw = self.post(wire.url(True), wire.body())
                self.assertEqual(status, 200)
                self.fake.script = [[0.3, *TEXT_REPLY]]
                self.assertEqual(self.stream(wire)["text"], "Hello")
                self.assertGreater(len(raw.split(b"\n\n")), 5)

    def test_hanging_up_stops_the_model(self) -> None:
        with mock.patch.object(gateway_module, "PING_SECONDS", 0.05):
            for _, wire in self.each_agent():
                self.fake.hung_up.clear()
                self.fake.script = [[delta(content="x"), *([0.02, delta(content="y")] * 400)], TEXT_REPLY]
                request = urllib.request.Request(
                    self.gateway.url + wire.url(True),
                    json.dumps(wire.body()).encode(),
                    {"x-api-key": self.gateway.key},
                )
                response = urllib.request.urlopen(request, timeout=20)
                response.readline()
                response.close()
                self.assertTrue(self.fake.hung_up.wait(5))
                self.assertEqual(self.stream(wire)["text"], "Hello")  # the next turn is not blocked

    def test_half_a_tool_call_never_runs(self) -> None:
        for _, wire in self.each_agent():
            self.fake.script = [[TOOL_REPLY[0], finish("length")]]
            reply = self.stream(wire)
            self.assertIsNone(reply["tool"])
            self.assertTrue(reply["finish"] in ("max_tokens", "length", "MAX_TOKENS") or "cut off" in reply["text"])


    def test_repeated_calls_get_a_hint_and_tools_stay_available(self) -> None:
        def repeated(name: str, wire: Wire, times: int) -> dict[str, object]:
            body = wire.body()
            key = {"codex": "input", "agy": "contents"}.get(name, "messages")
            start, stop = {"claude": (1, 3), "codex": (2, 4), "copilot": (2, 4), "agy": (1, 3)}[name]
            history = body[key]
            if name == "claude":
                history[2]["content"].pop()  # the user's follow-up question
            return {key: history[: 2 if name == "copilot" else 1] + history[start:stop] * times}

        for name, wire in self.each_agent():
            sent = []
            for times in (1, 2, 12):
                self.fake.script = [TEXT_REPLY]
                self.assertEqual(self.stream(wire, **repeated(name, wire, times))["text"], "Hello")
                sent.append(self.fake.requests[-1])
            results = [[m["content"] for m in r["messages"] if m["role"] == "tool"] for r in sent]
            self.assertEqual(results[0], ["RESULT"])
            self.assertIn("already gave this same result", results[1][1])
            self.assertEqual(results[2][:2], results[1])  # earlier turns never change
            self.assertEqual(sent[2]["tools"], sent[0]["tools"])


class GatewayDetails(GatewayTestCase):
    def test_only_real_repeats_count(self) -> None:
        def noted(*steps: tuple[str, str] | str, tool: str = "run") -> bool:
            messages: list[dict[str, object]] = []
            for number, step in enumerate(steps):
                if isinstance(step, str):
                    messages.append({"role": "user", "content": step})
                    continue
                call = {"id": f"c{number}", "function": {"name": tool, "arguments": step[0]}}
                messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
                messages.append({"role": "tool", "tool_call_id": f"c{number}", "content": step[1]})
            note_repeats(messages)
            return "already gave this same result" in str(messages[-1]["content"])

        timed = [("a", f"Chunk ID: {i}f Wall time: 0.{i} seconds failed") for i in range(5)]
        self.assertTrue(noted(*timed))
        self.assertTrue(noted(timed[0], "[System note]\nhurry", timed[1]))
        self.assertFalse(noted(timed[0], "please try again", timed[1]))
        self.assertFalse(noted(*[("a", f"{i} tests failed") for i in range(5)]))
        self.assertFalse(noted(*timed, tool="write_stdin"))

    def test_powershell_note_is_only_for_agents_without_bash(self) -> None:
        def tool(name: str, argument: str) -> dict[str, object]:
            return {"type": "function", "function": {"name": name, "parameters": {"properties": {argument: {}}}}}

        shell, bash = tool("run", "CommandLine"), tool("Bash", "command")
        for tools, expected in (([shell], True), ([shell, bash], False), ([tool("read_file", "path")], False)):
            self.fake.script = [TEXT_REPLY]
            self.stream(WIRES["copilot"], tools=tools)
            self.assertEqual("Get-ChildItem" in self.fake.requests[-1]["messages"][0]["content"], expected)

    def test_only_this_session_may_connect(self) -> None:
        body = ClaudeWire().body()
        self.assertEqual(self.post("/v1/messages", body, Authorization="Bearer wrong")[0], 401)
        self.assertEqual(self.post("/v1/messages", body, Origin="https://example.com")[0], 403)
        self.assertEqual(self.post("/v1/messages", body, Host="example.com")[0], 403)
        self.assertEqual(self.fake.requests, [])
        self.assertEqual(self.post("/v1/unknown", body)[0], 404)
        self.assertEqual(self.post("/v1/messages", {"messages": "nonsense"})[0], 400)

    def test_rejected_settings_are_retried_more_simply(self) -> None:
        self.fake.script = [(400, {"error": "unknown parameter"}), TEXT_REPLY]
        self.assertEqual(self.stream(ClaudeWire())["text"], "Hello")
        self.assertEqual(len(self.fake.requests), 2)

    def test_codex_custom_namespaced_and_late_tools(self) -> None:
        body = CodexWire().body()
        body["tools"] = [{"type": "custom", "name": "apply_patch", "description": "Patch", "format": {"definition": "GRAMMAR"}}]
        body["input"].append(
            {
                "type": "additional_tools",
                "role": "developer",
                "tools": [{"type": "namespace", "name": "functions", "tools": [{"type": "function", "name": "run", "parameters": SCHEMA}]}],
            }
        )
        calls = [
            {"index": 0, "id": "c1", "function": {"name": "apply_patch", "arguments": '{"input":"*** Begin"}'}},
            {"index": 1, "id": "c2", "function": {"name": "functions__run", "arguments": "{}"}},
        ]
        self.fake.script = [[delta(tool_calls=calls), finish("tool_calls")]]
        _, raw = self.post("/v1/responses", body)
        self.assertIn("GRAMMAR", json.dumps(self.fake.requests[0]["tools"]))
        events = [json.loads(line[6:]) for line in raw.decode().splitlines() if line.startswith("data: ")]
        custom, namespaced = events[-1]["response"]["output"]
        self.assertEqual((custom["type"], custom["name"], custom["input"]), ("custom_tool_call", "apply_patch", "*** Begin"))
        self.assertEqual((namespaced["namespace"], namespaced["name"]), ("functions", "run"))

    def test_long_tool_descriptions_are_shortened_only_when_space_is_tight(self) -> None:
        words = "word " * 12000
        schema = {"type": "object", "properties": {"description": {"type": "string", "description": words}}}
        for _, wire in self.each_agent():
            body = wire.body()
            tool = body["tools"][0]
            tool = tool.get("function") or (tool.get("functionDeclarations") or [tool])[0]
            tool["description"] = words
            tool["input_schema" if "input_schema" in tool else "parameters"] = schema
            self.fake.script = [TEXT_REPLY, TEXT_REPLY]
            self.stream(wire, tools=body["tools"])
            with mock.patch.object(self.gateway.engine.model, "context", 1_000_000):
                self.stream(wire, tools=body["tools"])
            slim, full = (r["tools"][0]["function"] for r in self.fake.requests)
            self.assertLess(len(json.dumps(slim)), 1500)
            self.assertEqual((slim["name"], list(slim["parameters"]["properties"])), ("read_file", ["description"]))
            self.assertEqual(full["description"], words)

    def test_token_counting(self) -> None:
        for path, field in (("/v1/messages/count_tokens", "input_tokens"), ("/v1beta/models/m:countTokens", "totalTokens")):
            wire = ClaudeWire() if "messages" in path else AgyWire()
            status, raw = self.post(path, wire.body())
            self.assertEqual(status, 200)
            self.assertGreater(json.loads(raw)[field], 10)

    def test_messages_are_arranged_for_local_templates(self) -> None:
        picture = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
        request = AgentRequest(
            messages=[
                {"role": "system", "content": "a"},
                {"role": "system", "content": "b"},
                {"role": "user", "content": "one"},
                {"role": "system", "content": "late"},
                {"role": "user", "content": [picture]},
                {"role": "tool", "tool_call_id": "lost", "content": "orphan"},
            ]
        )
        blind = prepare_messages(request, vision=False)
        self.assertEqual([m["role"] for m in blind], ["system", "user"])
        self.assertEqual(blind[0]["content"], "a\n\nb")
        for expected in ("one", "late", "cannot view images", "orphan"):
            self.assertIn(expected, blind[1]["content"])
        self.assertIn(picture, prepare_messages(request, vision=True)[1]["content"])

    def test_schema_cleaning_keeps_properties_named_like_keywords(self) -> None:
        schema = {"type": "OBJECT", "$schema": "x", "properties": {"pattern": {"type": "STRING", "pattern": "a+"}}}
        self.assertEqual(clean_schema(schema), {"type": "object", "properties": {"pattern": {"type": "string"}}})


class RecipeAndCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.listed = self.enterContext(mock.patch("agent_launch.agents._listed_servers", return_value=[]))

    def test_every_recipe_is_session_only_and_keeps_the_key_off_the_command_line(self) -> None:
        self.assertEqual(set(AGENTS), set(AGENT_LABELS))
        session = Session("http://127.0.0.1:5", "genie-KEY", 32768, "m", self.folder)
        inherited = {
            "PATH": "p", "ANTHROPIC_API_KEY": "real", "CLAUDE_CODE_USE_BEDROCK": "1",
            "COPILOT_PROVIDER_BASE_URL": "https://cloud", "GEMINI_API_KEY": "real",
        }
        for agent in AGENTS.values():
            with self.subTest(agent=agent.id):
                launch = agent.recipe(session)
                env = build_environment(launch, inherited)
                written = "".join(f.read_text(encoding="utf-8") for f in self.folder.iterdir())
                everything = " ".join(launch.args) + json.dumps(launch.env) + written
                self.assertNotIn("genie-KEY", " ".join(launch.args))
                self.assertIn("genie-KEY", everything)
                self.assertIn("http://127.0.0.1:5", everything)
                self.assertEqual(env["PATH"], "p")
        claude = build_environment(AGENTS["claude"].recipe(session), inherited)
        self.assertFalse({"ANTHROPIC_API_KEY", "CLAUDE_CODE_USE_BEDROCK"} & set(claude))
        self.assertNotIn("COPILOT_PROVIDER_BASE_URL", build_environment(AGENTS["copilot"].recipe(session), inherited))
        self.assertEqual(build_environment(AGENTS["copilot"].recipe(session), inherited)["COPILOT_OFFLINE"], "true")
        self.assertEqual(build_environment(AGENTS["agy"].recipe(session), inherited)["GEMINI_API_KEY"], "genie-KEY")

    def test_agent_defaults_are_scaled_down_only_for_a_small_context(self) -> None:
        for context, scaled in ((32768, True), (200_000, False)):
            session = Session("http://127.0.0.1:5", "k", context, "m", self.folder)
            with mock.patch("agent_launch.agents._codex_offers", return_value=True):
                args = AGENTS["codex"].recipe(session).args
            self.assertEqual(args[:3], ["--model", "genie-local", "--no-daemon"])
            self.assertEqual("features.plugins=false" in args, scaled)

    def test_claude_file_reads_are_a_share_of_the_context_until_its_own_default(self) -> None:
        for context, expected in ((32768, "2048"), (131072, "8192"), (400_000, None)):
            AGENTS["claude"].recipe(Session("http://127.0.0.1:5", "k", context, "m", self.folder))
            env = json.loads((self.folder / "claude.settings.json").read_text(encoding="utf-8"))["env"]
            self.assertEqual(env.get("CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS"), expected)

    def test_agy_requires_minimum_context_and_preserves_input_room(self) -> None:
        with self.assertRaises(ValueError):
            AGENTS["agy"].recipe(Session("http://127.0.0.1:5", "k", 16_384, "m", self.folder))
        AGENTS["agy"].recipe(Session("http://127.0.0.1:5", "k", 40_960, "m", self.folder))
        model_40k = json.loads((self.folder / "agy.settings.json").read_text(encoding="utf-8"))["customModelsConfig"]["customModels"]["genie-local"]
        self.assertEqual((model_40k["maxTokens"], model_40k["maxOutputTokens"]), (32_768, 4096))
        self.assertEqual(Session("http://127.0.0.1:5", "k", 32_768, "m", self.folder).reply_limit, 4096)
        self.assertEqual(Session("http://127.0.0.1:5", "k", 65_536, "m", self.folder).reply_limit, 16384)

    def test_mcp_servers_are_left_out_unless_asked_for(self) -> None:
        self.listed.return_value = ["docs", "io.github/x"]
        for mcp in (False, True):
            session = Session("http://127.0.0.1:5", "k", 32768, "m", self.folder, mcp=mcp)
            with mock.patch("agent_launch.agents._broken_codex_servers", return_value=[]):
                args = {name: AGENTS[name].recipe(session).args for name in ("claude", "codex", "copilot")}
            self.assertEqual("--strict-mcp-config" in args["claude"], not mcp)
            self.assertEqual([a for a in args["codex"] if a.startswith("mcp_servers")], [] if mcp else ["mcp_servers.docs.enabled=false"])
            self.assertEqual(
                [a for a in args["copilot"] if "mcp" in a],
                [] if mcp else ["--disable-mcp-server=docs", "--disable-mcp-server=io.github/x"],
            )

    def test_listed_servers_reads_each_agents_format(self) -> None:
        codex = [{"name": "docs", "enabled": True}, {"name": "off", "enabled": False}]
        copilot = {"mcpServers": {"docs": {"enabled": True}, "off": {"enabled": False}}}
        for printed, expected in ((json.dumps(codex), ["docs"]), (json.dumps(copilot), ["docs"]), ("older version", [])):
            with (
                mock.patch("agent_launch.agents.shutil.which", return_value="agent.exe"),
                mock.patch("agent_launch.agents.subprocess.run", return_value=mock.Mock(stdout=printed.encode())),
            ):
                self.assertEqual(LISTED_SERVERS("codex"), expected)

    def test_codex_skips_only_servers_whose_program_is_gone(self) -> None:
        config = {"gone": str(self.folder / "gone.exe"), "works": sys.executable, "on_path": "node"}
        text = "".join(f"[mcp_servers.{name}]\ncommand = '{command}'\n" for name, command in config.items())
        (self.folder / "config.toml").write_text(text, encoding="utf-8")
        with mock.patch.dict("os.environ", {"CODEX_HOME": str(self.folder)}):
            args = AGENTS["codex"].recipe(Session("http://127.0.0.1:5", "k", 32768, "m", self.folder, mcp=True)).args
        self.assertEqual([a for a in args if a.startswith("mcp_servers")], ["mcp_servers.gone.enabled=false"])

    @unittest.skipUnless(sys.platform == "win32", "relies on Windows file locking")
    def test_leftover_folders_are_removed_unless_in_use(self) -> None:
        for name in ("genie-launch-old", "genie-launch-live", "genie-launch-starting", "other"):
            (self.folder / name).mkdir()
        (self.folder / "genie-launch-old" / cli.IN_USE).touch()
        with open(self.folder / "genie-launch-live" / cli.IN_USE, "w", encoding="utf-8"):
            cli.clear_old_folders(self.folder)
            left = sorted(f.name for f in self.folder.iterdir())
        self.assertEqual(left, ["genie-launch-live", "genie-launch-starting", "other"])

    def test_command_line(self) -> None:
        args, passed = cli.parse_args(["codex", "qwen", "--context", "24576", "--no-think", "--", "exec", "--model", "x"])
        self.assertEqual((args.agent, args.model, args.context, args.think), ("codex", "qwen", 24576, False))
        self.assertEqual(passed, ["exec", "--model", "x"])

    def test_model_choice(self) -> None:
        small = Choice("org/Small-GGUF:Q4_0", {"runtime": "llama_cpp"})
        large = Choice("org/Large-GGUF:Q4_0", {"runtime": "llama_cpp"})
        hub = Choice("qualcomm/Tiny:W4A16", {"runtime": "qairt"})
        choices = [small, large, hub]
        self.assertIs(cli.choose_model("large", None, choices), large)
        self.assertIs(cli.choose_model("ORG/small-gguf", None, choices), small)
        self.assertIs(cli.choose_model(None, large.id, choices), large)
        self.assertIs(cli.choose_model(None, "removed", [small, hub]), small)
        with mock.patch.object(cli, "interactive", return_value=False):
            for wanted, models in (("tiny", choices), ("gguf", choices), ("nope", choices), (None, choices), (None, [hub])):
                with self.subTest(wanted=wanted), self.assertRaises(LaunchError):
                    cli.choose_model(wanted, None, models)

    def test_models_load_with_the_apps_settings_until_32k_does_not_fit(self) -> None:
        gib = 1024**3
        gpu = {"vendor": "nvidia", "totalVramBytes": 12 * gib, "freeVramBytes": 11 * gib}
        registry = mock.Mock(environment={"gpus": [gpu]})
        adapter = registry.get_active.return_value = mock.Mock(runtime_id="llama-cuda", context_override=None)
        server = ModelServer(registry=registry, profiles=mock.Mock())
        self.addCleanup(server.stop)
        choice = Choice("org/M-8B-GGUF:Q4_0", {"name": "org/M-8B-GGUF"})
        meta = {"contextLength": 262144}
        adapter._process = None
        adapter._lookup_entry.return_value = {"ggufMeta": meta}
        adapter._select_drafter.return_value = (None, None)
        adapter.prepare_model.return_value = {"disclosures": []}

        def start(profile: dict, needs_gib: dict[str, float], fitted: int = 60_160, context: int | None = None):  # noqa: ANN202
            """needs_gib: GPU memory at 32K for each conversation format, or "ram" when it is kept in system RAM."""
            def measured(_binary: str, _entry: dict, _context: int, options: list[str]) -> tuple[int, int]:
                return int(needs_gib["ram" if "--no-kv-offload" in options else options[1]] * gib), 0

            adapter._fitted_gpu_bytes.side_effect = measured
            adapter.effective_context_tokens.side_effect = lambda _env, *, model, profile: profile.get("contextSize") or fitted
            adapter.prepare_model.reset_mock()
            server.profiles.resolve.return_value = {"effective": profile}
            model, notes = server.start(choice, context=context)
            loaded = [call.kwargs["profile"] for call in adapter.prepare_model.call_args_list]
            self.assertEqual(len(loaded), 1)  # worked out beforehand, so the model loads once
            return model.context, loaded[0], notes

        roomy = {"f16": 9, "q8_0": 7, "q5_0": 6, "q4_0": 5, "ram": 4}
        for saved in (
            {}, {"contextSize": 49_152}, {"think": {"reasoningEffort": "low"}, "llama": {"kvCacheTypeK": "q8_0", "kvCacheTypeV": "q8_0"}},
        ):
            self.assertEqual(start(saved, roomy), (saved.get("contextSize") or 60_160, saved, []))
        context, _, notes = start({"contextSize": 8192}, roomy)
        self.assertEqual((context, len(notes)), (32_768, 1))  # saved for chat, too short for agents: the user is told
        adapter.context_override = 8192  # the same, saved under Hardware & setup
        self.assertEqual(start({}, roomy)[0], 32_768)
        adapter.context_override = None
        self.assertEqual(start({"contextSize": 49_152}, roomy, context=24_576)[0], 24_576)
        self.assertEqual(start({}, roomy, context=500_000)[0], 262_144)

        # Too big at 32K: one format smaller at a time from the saved one, then system RAM, then part of the model with it.
        for needs, saved_llama, expected in (
            ({"f16": 11, "q8_0": 9}, {}, {"kvCacheTypeK": "q8_0", "kvCacheTypeV": "q8_0"}),
            ({"f16": 14, "q8_0": 11, "q5_0": 9}, {}, {"kvCacheTypeK": "q5_0", "kvCacheTypeV": "q5_0"}),
            ({"f16": 14, "q8_0": 11, "q5_0": 9}, {"kvCacheTypeV": "q8_0"}, {"kvCacheTypeK": "q5_0", "kvCacheTypeV": "q5_0"}),
            ({"f16": 20, "q8_0": 15, "q5_0": 13, "q4_0": 12, "ram": 9}, {}, {"noKvOffload": True}),
            ({"f16": 20, "ram": 9}, {"flashAttn": "off"}, {"flashAttn": "off", "noKvOffload": True}),
            ({"f16": 20, "q8_0": 15, "q5_0": 13, "q4_0": 12}, {"noKvOffload": False}, {"noKvOffload": False}),
            ({"f16": 20, "q8_0": 18, "q5_0": 17, "q4_0": 16, "ram": 15}, {}, {}),
            ({}, {"gpuLayers": 20}, {"gpuLayers": 20}),  # placed by the user
        ):
            with self.subTest(needs=needs, saved=saved_llama):
                _, loaded, notes = start({"llama": saved_llama}, needs)
                self.assertEqual(loaded["llama"] if saved_llama or expected else {}, expected)
                self.assertEqual(len(notes), 0 if saved_llama.get("gpuLayers") else 1)

        meta["expertCount"] = 128  # llama splits these itself
        self.assertEqual(start({}, {}, fitted=32_768), (32_768, {}, []))
        with self.assertRaises(LaunchError):
            start({}, {}, fitted=12_032)
        meta["contextLength"] = 16_384
        with self.assertRaises(LaunchError):
            start({}, roomy)

        # A retry must still be tied to this program, so closing the terminal always ends the model.
        old, new = mock.Mock(), mock.Mock()
        adapter._process = old
        adapter.stop_owned.side_effect = lambda: setattr(adapter, "_process", None)
        def load(*_a: object, **_k: object) -> dict:
            adapter._process = new
            time.sleep(0.2)
            return {}
        adapter.prepare_model.side_effect = load
        with mock.patch.object(server, "_job") as job:
            server._start_llama("m", {})
        job.add.assert_called_once_with(new)

    def test_geniex_uses_the_apps_context_and_options(self) -> None:
        adapter = mock.Mock(runtime_id="geniex", context_override=None, extra_options="--ngl 20")
        adapter.effective_context_tokens.side_effect = lambda _env, *, model, profile: profile.get("contextSize") or 49_152
        adapter.prepare_model.return_value = {"disclosures": []}
        registry = mock.Mock(environment={})
        registry.get_active.return_value = adapter
        registry.geniex_manager.health_check.return_value = (True, [])
        server = ModelServer(registry=registry, profiles=mock.Mock())
        self.addCleanup(server.stop)
        choice = Choice("org/M-GGUF:Q4_0", {"name": "org/M-GGUF"})
        for saved, expected in (({}, "49152"), ({"contextSize": 65_536}, "65536"), ({"contextSize": 8192}, "32768")):
            server.profiles.resolve.return_value = {"effective": saved}
            with (
                mock.patch.object(server, "_model_facts", return_value={"contextLength": 131_072}),
                mock.patch("agent_launch.serving.find_geniex_binary", return_value="geniex.exe"),
                mock.patch("agent_launch.serving.subprocess.Popen") as popen,
                mock.patch.object(server, "_job"),
            ):
                model, _ = server.start(choice)
                server._process = None
            command = popen.call_args.args[0]
            self.assertEqual(command[command.index("--nctx") + 1], expected)
            self.assertEqual(model.profile["contextSize"], int(expected))
            self.assertIn("--ngl=20", command)

    def test_path_edit_only_touches_our_folder(self) -> None:
        added = edit_path(r"C:\A;;%X%\b", r"C:\G\bin", add=True)
        self.assertEqual(added, r"C:\A;;%X%\b;C:\G\bin")
        self.assertEqual(edit_path(added, "c:\\g\\BIN\\", add=True), added)
        self.assertEqual(edit_path(added, r"C:\G\bin", add=False), r"C:\A;;%X%\b")

    def test_app_commands_are_safe_to_paste(self) -> None:
        with mock.patch("app.api.launch.shutil.which", return_value=None):
            commands = launch_commands("org/it's $(x)")
        self.assertEqual([c["id"] for c in commands], list(AGENTS))
        self.assertTrue(commands[0]["command"].endswith("genie.cmd' claude --model 'org/it''s $(x)'"))


class HandOverTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        services = create_services(
            port=0,
            conversations_path=folder / "c.json",
            search_config_path=folder / "s.json",
            runtime_config_path=folder / "r.json",
            gguf_catalog_path=folder / "g.json",
            model_profiles_path=folder / "p.json",
            hf_cache_dir=folder / "hf",
            geniex_base_url="http://127.0.0.1:9",
            llama_base_url="http://127.0.0.1:9",
            env_report={"os": {"nativeArch": "arm64"}, "runtimes": {}, "recommendation": {}},
        )
        services.launch = LaunchHelper(folder / "launch.json")
        self.server, self.services = create_http_server(port=0, services=services)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def window(self, name: str, busy: str, seen: list[str]) -> threading.Thread:
        def run() -> None:
            while True:
                state = self.services.launch.wait(name, 10)
                seen.append(state)
                if state != "asking":
                    return
                self.services.launch.answer(name, busy)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        while not self.services.launch._windows.get(name, {}).get("waiting"):
            time.sleep(0.01)
        return thread

    def close(self, confirm: bool = False) -> None:
        # Once the test server stops answering, the app counts as closed.
        shutdown = self.server.shutdown

        def stop() -> None:
            shutdown()
            self.server.socket.close()

        with mock.patch.object(self.server, "shutdown", stop):
            close_app(self.server.server_port, confirm=lambda _: confirm, say=lambda _: None)

    def test_idle_windows_close_then_the_app_quits(self) -> None:
        seen: list[str] = []
        windows = [self.window("a", "", seen), self.window("b", "", seen)]
        self.close()
        for thread in windows:
            thread.join(5)
        self.assertEqual(sorted(seen), ["asking", "asking", "closing", "closing"])
        self.assertTrue(self.services.shutdown_event.is_set())

    def test_anything_unfinished_keeps_the_app_open(self) -> None:
        self.window("a", "", [])
        self.window("b", "a reply is still being written.", [])
        with self.assertRaisesRegex(LaunchError, "still being written"):
            self.close()
        self.assertFalse(self.services.shutdown_event.is_set())
        self.assertEqual(self.services.launch._state, "idle")

    def test_download_or_refusal_keeps_the_app_open(self) -> None:
        with mock.patch.object(self.services.pulls, "has_active", return_value=True):
            with self.assertRaisesRegex(LaunchError, "downloading"):
                self.close(confirm=True)
        with self.assertRaisesRegex(LaunchError, "left running"):
            self.close(confirm=False)
        self.assertFalse(self.services.shutdown_event.is_set())

    def test_selection_is_remembered_and_routes_need_the_token(self) -> None:
        self.assertIsNone(self.services.launch.selected_model())
        base = f"http://127.0.0.1:{self.server.server_port}"
        for path in ("/api/launch/commands", "/api/launch/wait?window=x"):
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(base + path, timeout=5)
            caught.exception.close()
            self.assertEqual(caught.exception.code, 401)
        request = urllib.request.Request(
            f"{base}/api/launch/selection", b'{"model": "org/M:Q4"}', {"X-Session-Token": self.services.session_token}
        )
        urllib.request.urlopen(request, timeout=5).close()
        self.assertEqual(self.services.launch.selected_model(), "org/M:Q4")


if __name__ == "__main__":
    unittest.main()
