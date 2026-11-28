"""Control tests for the PLE harness (serve.py) with a mock model.

No model key, no Docker, no network beyond localhost. A scripted
OpenAI-compatible endpoint plays the model; a fake task container plays the
evaluator side. The real `solve()` loop runs end to end.

Positive control: planner -> worker computes a beam reaction with code,
writes the deliverable, verifier recomputes it and replies PASS.
Negative control A: malformed tool-call arguments -> error string, run
continues instead of crashing.
Negative control B: worker writes to the wrong path -> verifier flags the
gap, worker fixes it in a fix round.
"""

import asyncio
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import taskbridge  # noqa: E402


def tool_call(call_id, name, arguments):
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def reply(content=None, calls=None, finish="stop"):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = calls
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "mock",
        "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10,
                  "total_tokens": 20},
    }


class MockModel:
    """FIFO scripted OpenAI-compatible endpoint on localhost."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever,
                                       daemon=True)

    def _handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length) or b"{}")
                outer.calls.append(body)
                if outer.script:
                    payload = outer.script.pop(0)
                else:
                    payload = reply("done")
                data = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        return Handler

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


class FakeSession:
    """Minimal taskbridge.Session stand-in backed by a temp directory."""

    def __init__(self, root, instruction):
        self.workdir = root
        self.instruction = instruction
        self.final_message = ""
        self.logs = []
        self.usage_calls = []

    def time_left(self):
        return None  # no deadline in control tests

    async def log(self, msg):
        self.logs.append(msg)

    async def usage(self, *args):
        self.usage_calls.append(args)

    async def exec(self, command):
        proc = subprocess.run(command, shell=True, cwd=self.workdir,
                              capture_output=True, text=True, timeout=60)
        return {"exit_code": proc.returncode,
                "output": proc.stdout + proc.stderr}

    async def read_file(self, path):
        full = os.path.join(self.workdir, path.lstrip("/"))
        if not os.path.exists(full):
            raise taskbridge.TaskError(f"no such file: {path}")
        with open(full, "rb") as fh:
            return fh.read()

    async def write_file(self, path, content):
        full = os.path.join(self.workdir, path.lstrip("/"))
        os.makedirs(os.path.dirname(full), exist_ok=True)
        data = content.encode()
        with open(full, "wb") as fh:
            fh.write(data)
        return len(data)


TASK = (
    "Simply supported beam, span L = 6 m, uniform load w = 12 kN/m. "
    "Write the reaction calculation to /app/output/beam_reactions.md, "
    "with R_A and R_B in kN, computed with code."
)

PLAN = (
    "## Plan\nDeliverable: /app/output/beam_reactions.md (Markdown). "
    "Method: R = w*L/2 for a simply supported beam under uniform load, "
    "SI units (kN, m). Verify by equilibrium: R_A + R_B = w*L."
)

CALC = (
    "python3 -c \"w=12; L=6; R=w*L/2; print(f'R_A = R_B = {R} kN'); "
    "print(f'check sum = {2*R} kN, total load = {w*L} kN')\""
)

DELIVERABLE = "# Beam reactions\n\n- R_A = 45.0 kN\n- R_B = 45.0 kN\n- Check: R_A + R_B = 90.0 kN = w*L = 12*6 kN. OK.\n"


def load_serve(port):
    """(Re)import serve.py so its global OpenAI client points at `port`.

    The module caches the client at import time; each test's mock runs on
    its own port, so a plain `import serve` would keep talking to the
    previous test's (closed) mock and burn through the retry backoffs.
    """
    import importlib
    os.environ["MODEL_NAME"] = "mock-gemini-3.8-flash"
    os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
    os.environ["OPENAI_API_KEY"] = "test-key"
    import serve
    return importlib.reload(serve)


def test_positive_control_passes_and_writes_deliverable():
    script = [
        reply(PLAN),  # planner
        reply(calls=[tool_call("c1", "bash", json.dumps({"command": CALC}))]),
        reply(calls=[tool_call("c2", "write_file", json.dumps(
            {"path": "/app/output/beam_reactions.md",
             "content": DELIVERABLE}))]),
        reply("Delivered /app/output/beam_reactions.md: "
              "R_A = R_B = 45.0 kN."),  # worker summary
        reply(calls=[tool_call("c3", "read_file", json.dumps(
            {"path": "/app/output/beam_reactions.md"}))]),
        reply("PASS"),  # verifier
    ]
    with tempfile.TemporaryDirectory() as root:
        with MockModel(script) as model:
            serve = load_serve(model.port)
            session = FakeSession(root, TASK)
            result = asyncio.run(serve.solve(session))
        delivered = os.path.join(root, "app/output/beam_reactions.md")
        assert os.path.exists(delivered), "deliverable was not written"
        with open(delivered) as fh:
            assert "45.0 kN" in fh.read()
        assert "beam_reactions.md" in result
        assert "45.0" in result
        assert any("verifier: PASS" in log for log in session.logs), \
            f"verifier did not PASS; logs={session.logs}"


def test_negative_malformed_tool_args_do_not_crash():
    script = [
        reply(PLAN),  # planner
        # worker sends malformed JSON arguments first
        reply(calls=[tool_call("c1", "bash", "{not json")]),
        reply(calls=[tool_call("c2", "write_file", json.dumps(
            {"path": "/app/output/beam_reactions.md",
             "content": DELIVERABLE}))]),
        reply("Delivered /app/output/beam_reactions.md: "
              "R_A = R_B = 45.0 kN."),
        reply(calls=[tool_call("c3", "read_file", json.dumps(
            {"path": "/app/output/beam_reactions.md"}))]),
        reply("PASS"),
    ]
    with tempfile.TemporaryDirectory() as root:
        with MockModel(script) as model:
            serve = load_serve(model.port)
            session = FakeSession(root, TASK)
            result = asyncio.run(serve.solve(session))
        delivered = os.path.join(root, "app/output/beam_reactions.md")
        assert os.path.exists(delivered), \
            "run died on malformed tool args instead of recovering"
        assert "beam_reactions.md" in result


def test_negative_wrong_path_flagged_and_fixed():
    script = [
        reply(PLAN),  # planner
        reply(calls=[tool_call("c1", "write_file", json.dumps(
            {"path": "/app/output/wrong_name.md", "content": DELIVERABLE}))]),
        reply("Delivered /app/output/wrong_name.md: R_A = R_B = 45.0 kN."),
        # verifier tries the planned path, file is missing
        reply(calls=[tool_call("c2", "read_file", json.dumps(
            {"path": "/app/output/beam_reactions.md"}))]),
        reply("1. Deliverable missing at /app/output/beam_reactions.md; "
              "found only /app/output/wrong_name.md. Write it to the "
              "planned path."),
        # fix round: worker writes the right path
        reply(calls=[tool_call("c3", "write_file", json.dumps(
            {"path": "/app/output/beam_reactions.md",
             "content": DELIVERABLE}))]),
        reply("Fixed: delivered /app/output/beam_reactions.md: "
              "R_A = R_B = 45.0 kN."),
        reply(calls=[tool_call("c4", "read_file", json.dumps(
            {"path": "/app/output/beam_reactions.md"}))]),
        reply("PASS"),
    ]
    with tempfile.TemporaryDirectory() as root:
        with MockModel(script) as model:
            serve = load_serve(model.port)
            session = FakeSession(root, TASK)
            result = asyncio.run(serve.solve(session))
        delivered = os.path.join(root, "app/output/beam_reactions.md")
        assert os.path.exists(delivered), \
            "fix round did not write the deliverable to the planned path"
        assert "beam_reactions.md" in result
        assert any("verifier: PASS" in log for log in session.logs), \
            f"verifier never PASSED after fix; logs={session.logs}"
