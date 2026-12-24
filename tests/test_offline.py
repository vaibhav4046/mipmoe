"""Private mode: nothing leaves this computer. Each case runs in its own process, because the mode cannot be turned off.

The script first installs its own watch on the sockets, which knows nothing of Apex. Then it runs the main paths.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

WATCH = r'''
import asyncio, ipaddress, sys
left = []       # every address outside this computer that something tried to reach

def local(host):
    host = str(host or "").split("%")[0]
    try:
        return ipaddress.ip_address(host).is_loopback or host in ("0.0.0.0", "::")
    except ValueError:
        return host in ("", "localhost")

def watch(event, args):
    if event in ("socket.connect", "socket.sendto") and isinstance(args[1], tuple) and not local(args[1][0]):
        left.append((event, args[1]))
    if event in ("socket.getaddrinfo", "socket.gethostbyname") and args[0] is not None:
        host = args[0].decode() if isinstance(args[0], bytes) else str(args[0])
        if not local(host) and not host.replace(".", "").isdigit():
            left.append((event, host))

sys.addaudithook(watch)
if sys.platform == "win32":
    from asyncio import proactor_events
    real = proactor_events.BaseProactorEventLoop.sock_connect
    async def seen(self, sock, address):
        if not local(address[0]):
            left.append(("proactor", address))
        return await real(self, sock, address)
    proactor_events.BaseProactorEventLoop.sock_connect = seen
'''

MAIN_PATHS = WATCH + r'''
import io, json, os, time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from fastapi.testclient import TestClient

from apex_harness import auth, cli, offline
import apex_harness.server.app as api
from apex_harness.server import agent_api

work = Path(os.environ["APEX_WORKSPACE"])
assert offline.on()

out = io.StringIO()        # the command line agent, with a real HTTP client to a closed port of this computer
with redirect_stdout(out), redirect_stderr(out):
    code = cli.main(["agent", "-p", "hello", "--base-url", "http://127.0.0.1:1/v1", "--workspace", str(work)])
assert code == 1 and "model_error" in out.getvalue(), out.getvalue()

def reply(text="", **call):
    message = {"role": "assistant", "content": text}
    if call:
        message["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": call["name"], "arguments": json.dumps(call["args"])}}]
    return {"choices": [{"message": message}]}

steps = [reply(name="web_fetch", args={"url": "http://example.com/"}), reply(name="bash", args={"command": "curl http://example.com"}), reply("done")]
asked = []
async def model(payload):
    asked.append(payload)
    return steps.pop(0)
agent_api.model_for = lambda port: (model, None)

web = TestClient(api.app, base_url="http://127.0.0.1", headers={"authorization": f"Bearer {auth.token()}", "sec-fetch-site": "same-origin"})
assert "Private mode is on" in web.get("/ui/chat").text
for path in ("/health", "/v1/models", "/ui/api/agent", "/ui/api/agent/chats"):
    web.get(path)
assert web.post("/ui/api/agent/send", json={"text": "read a web page"}).status_code == 200
end = time.monotonic() + 30
while (state := web.get("/ui/api/agent").json())["state"] != "idle":
    assert time.monotonic() < end, state
    if state["pending"]:
        web.post("/ui/api/agent/answer", json={"id": state["pending"]["id"], "approve": True})
    time.sleep(0.05)
tools = [t["function"]["name"] for t in asked[0]["tools"]]
assert not {"web_fetch", "web_search", "ask_cloud"} & set(tools) and "bash" in tools
answers = [m["content"] for m in asked[-1]["messages"] if m["role"] == "tool"]
assert "private mode is on" in answers[0], answers       # web_fetch is not a tool at all, curl is refused
assert "could not be used" in asked[1]["messages"][-1]["content"]

with redirect_stderr(io.StringIO()) as err:
    name = next(iter(json.loads((Path(cli.ROOT) / "registry" / "models.json").read_text("utf-8"))["models"]))
    assert cli.main(["agent", "--browser", "-p", "x", "--base-url", "http://127.0.0.1:1/v1", "--workspace", str(work)]) == 1
assert "private mode" in err.getvalue()
print(json.dumps({"left": left, "refused": offline.refused}))
'''

REFUSALS = WATCH + r'''
import json, socket, urllib.request

import httpx

from apex_harness import offline

def refused(what):
    before = len(offline.refused)
    try:
        what()
    except Exception:       # some libraries replace the reason with their own words
        return len(offline.refused) > before
    return False

def udp():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.sendto(b"x", ("192.0.2.1", 9))

def tcp():
    with socket.socket() as s:
        s.settimeout(1)
        s.connect(("192.0.2.1", 80))       # an address for documentation: nothing answers there

async def stream():
    await asyncio.wait_for(asyncio.open_connection("192.0.2.1", 80), 2)

async def http():
    async with httpx.AsyncClient(timeout=2) as client:
        await client.get("http://192.0.2.1/")

tries = {
    "tcp": tcp, "udp": udp,
    "name": lambda: socket.getaddrinfo("example.com", 80),
    "urllib": lambda: urllib.request.urlopen("http://example.com/", timeout=2),
    "httpx": lambda: httpx.get("https://huggingface.co/", timeout=2),
    "asyncio": lambda: asyncio.run(stream()),
    "async httpx": lambda: asyncio.run(http()),
}
result = {name: refused(what) for name, what in tries.items()}
from apex_harness.agent.client import ChatError, HttpChatClient
try:
    asyncio.run(HttpChatClient("http://192.0.2.1:8080/v1")({"messages": []}))
except ChatError as exc:
    result["model client says why"] = "private mode is on" in str(exc)
try:
    socket.create_connection(("127.0.0.1", 1), 10)
except ConnectionRefusedError:
    result["this computer"] = True
print(json.dumps(result))
'''


def run(script, tmp_path, **env):
    (tmp_path / "work").mkdir(exist_ok=True)
    base = {k: v for k, v in os.environ.items() if k != "APEX_AUTH"}
    base.update(APEX_HOME=str(tmp_path), HOME=str(tmp_path), USERPROFILE=str(tmp_path), APEX_WORK_DIR=str(tmp_path / "state"),
                APEX_WORKSPACE=str(tmp_path / "work"), PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8", **env)
    done = subprocess.run([sys.executable, "-c", script], cwd=ROOT, env=base, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", timeout=90, check=False)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def test_the_main_paths_try_nothing_outside_this_computer(tmp_path):
    seen = run(MAIN_PATHS, tmp_path, APEX_OFFLINE="1")
    assert seen == {"left": [], "refused": []}


def test_every_way_out_is_refused_also_through_a_local_proxy(tmp_path):
    # a proxy on this computer would forward to the internet, so private mode must not use one
    result = run(REFUSALS, tmp_path, APEX_OFFLINE="1", HTTP_PROXY="http://127.0.0.1:9", HTTPS_PROXY="http://127.0.0.1:9")
    assert all(result.values()) and len(result) == 9, result


@pytest.mark.parametrize(("saved", "env", "expected"), [
    ('{"offline": true}', {}, True), ('{"offline": false}', {}, False), ("[]", {}, False), ('{"offline": true}', {"APEX_OFFLINE": "0"}, True),
])
def test_the_switch_in_setup_json(tmp_path, saved, env, expected):
    (tmp_path / ".apex").mkdir()
    (tmp_path / ".apex" / "setup.json").write_text(saved, encoding="utf-8")
    script = "import json, os; from apex_harness import offline; print(json.dumps([offline.on(), os.environ.get('HF_HUB_OFFLINE')]))"
    env = {"APEX_OFFLINE": "", **env}
    assert run(script, tmp_path, **env) == [expected, "1" if expected else None]
