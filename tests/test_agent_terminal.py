"""The interactive terminal and the streaming client, against a local stub server."""
import asyncio
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import pytest

from apex_harness.agent import entry
from apex_harness.agent.client import ChatError, HttpChatClient
from apex_harness.agent.permissions import ApprovalRequest
from apex_harness.agent.terminal import Terminal, change_lines, describe_call

TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]


@pytest.fixture
def server():
    """A chat endpoint that streams the queued event lists; a queued (status, text) pair is an error reply."""
    queue, bodies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            reply = queue.pop(0)
            status, data = reply if isinstance(reply, tuple) else (200, "".join(f"data: {json.dumps(e)}\n\n" for e in reply) + "data: [DONE]\n\n")
            self.send_response(status)
            self.end_headers()
            self.wfile.write(data.encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", queue, bodies
    httpd.shutdown()
    httpd.server_close()


def delta(**fields):
    return {"choices": [{"delta": fields}]}


def tool_part(index=0, call_id=None, name=None, arguments=""):
    function = {"arguments": arguments, **({"name": name} if name else {})}
    return {"index": index, "function": function, **({"id": call_id} if call_id else {})}


def test_streamed_pieces_become_one_message(server):
    url, queue, bodies = server
    queue.append([delta(role="assistant", content=None), delta(reasoning_content="I must "), delta(reasoning_content="read x"), delta(content="Look"), delta(content="ing \u2192"),
                  delta(tool_calls=[tool_part(0, "a", "read_file", '{"pa')]), delta(tool_calls=[tool_part(0, arguments='th": "x"}')]),
                  delta(tool_calls=[tool_part(1, "b", "read_file", "{}")]), {"choices": [], "usage": {}}])
    client, seen = HttpChatClient(url), []
    client.on_stream = lambda kind, text: seen.append((kind, text))
    message = asyncio.run(client({"messages": [], "tools": TOOLS}))["choices"][0]["message"]
    assert message["reasoning_content"] == "I must read x"
    assert message["content"] == "Looking \u2192" and bodies[0]["stream"] is True
    assert [(c["id"], c["function"]["arguments"]) for c in message["tool_calls"]] == [("a", '{"path": "x"}'), ("b", "{}")]
    assert seen == [("think", "I must "), ("think", "read x"), ("text", "Look"), ("text", "ing \u2192"), ("tool", "read_file"), ("tool", "read_file")]


@pytest.mark.parametrize("reply, match", [
    ((400, '{"error": {"type": "exceed_context_size_error"}}'), "HTTP 400.*exceed_context_size"),
    ([delta(content="a"), {"error": {"message": "out of memory"}}], "out of memory"),
    ((200, "data: {broken\n\n"), "unreadable stream event"),
])
def test_stream_errors_are_chat_errors(server, reply, match):
    url, queue, _ = server
    queue.append(reply)
    client = HttpChatClient(url)
    client.on_stream = lambda kind, text: None
    with pytest.raises(ChatError, match=match):
        asyncio.run(client({"messages": [], "tools": TOOLS}))


def test_approval_shows_the_change_and_not_json():
    assert change_lines("edit_file", {"path": "a.py", "old": "x = 1", "new": "x = 2\ny = 3"}) == ["a.py", "- x = 1", "+ x = 2", "+ y = 3"]
    long = change_lines("write_file", {"path": "b.py", "content": "\n".join("abc" * 10)})
    assert long[0] == "b.py (30 lines)" and long[-1] == "... 10 more lines"
    assert change_lines("bash", {"command": "pytest -q"}) == ["$ pytest -q"]
    assert describe_call("read_file", {"path": "a.py", "offset": 3}) == "read_file a.py" and describe_call("x", "raw") == "x"


HIDDEN = "\x1b[2K\x1b[1A\r\x08\x7f\x9b\u202e\u2066\u200f\u2028\u200b"


@pytest.mark.parametrize("tool, args", [
    ("bash", {"command": f"rm -rf x {HIDDEN}\nls"}), ("write_file", {"path": f"a{HIDDEN}\nb", "content": f"x{HIDDEN}\ty"}),
    ("edit_file", {"path": f"a{HIDDEN}\nb", "old": HIDDEN, "new": HIDDEN}), ("browser", {"action": HIDDEN}), (f"mcp__{HIDDEN}", {HIDDEN: HIDDEN})])
def test_approval_shows_hidden_characters(monkeypatch, tool, args):
    monkeypatch.setattr("builtins.input", lambda _p="": "n")
    out = io.StringIO()
    Terminal(out).approve(ApprovalRequest(tool, args, f"why {HIDDEN}\nforged line", "ask"))
    text = out.getvalue()
    assert not [c for c in HIDDEN if not c.isprintable() and c in text]
    assert "\\x1b[2K" in text and "\\u202e" in text and "\\r" in text
    assert "\nforged line" not in text and "\n  b" not in text


def test_model_text_cannot_send_terminal_codes():
    out = io.StringIO()
    terminal = Terminal(out)
    terminal.stream("text", "a\x1b[8mb\n")
    terminal.stream("tool", "x\x1b[8m")
    terminal._streamed = False
    terminal.show({"type": "assistant", "text": "c\x1b[8m\nd"})
    terminal.show({"type": "tool_result", "tool": "bash", "arguments": {"command": "\x1b[8m"}, "is_error": False, "content": "\x1b[8m"})
    assert "\x1b" not in out.getvalue() and "a\\x1b[8mb\n" in out.getvalue() and "\nd\n" in out.getvalue()


def test_closed_input_refuses(monkeypatch):
    def closed(_prompt=""):
        raise EOFError
    monkeypatch.setattr("builtins.input", closed)
    assert Terminal(io.StringIO()).approve(ApprovalRequest("bash", {"command": "x"}, "runs", "ask")) is False


def test_repl_streams_text_once_asks_and_survives_ctrl_c(server, tmp_path, monkeypatch, capsys):
    url, queue, _ = server
    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setenv("APEX_WORK_DIR", str(tmp_path / "work"))
    edit = json.dumps({"path": "a.py", "old": "x = 1", "new": "x = 2"})
    queue += [[delta(content="Fixing it."), delta(tool_calls=[tool_part(0, "a", "edit_file", edit)])], [delta(content="Done \u2192 a.py")]]
    answers = iter(["fix x", "y", "stop me", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(answers))
    client, calls = HttpChatClient(url), []
    original = HttpChatClient.__call__

    async def interruptible(self, payload):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return await original(self, payload)

    monkeypatch.setattr(HttpChatClient, "__call__", interruptible)
    assert entry.run_repl(client, tmp_path) == 0
    out = capsys.readouterr().out
    assert (tmp_path / "a.py").read_text(encoding="utf-8") == "x = 2\n"
    assert out.count("Fixing it.") == 1 and out.count("Done \u2192 a.py") == 1 and "(stopped)" in out
    assert out.index("Fixing it.") < out.index("- x = 1") < out.index("approve?") < out.index("Done")
