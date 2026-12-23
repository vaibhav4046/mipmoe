import json
import subprocess
import sys


def _rpc(proc, msg):
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def test_mcp_server_lists_models():
    proc = subprocess.Popen(
        [sys.executable, "-m", "apex_harness", "mcp-server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        init = _rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init["result"]["serverInfo"]["name"] == "apex"

        tools = _rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert [t["name"] for t in tools["result"]["tools"]] == [
            "models",
            "spawn_swarm",
            "pager_1m",
            "verify_edit",
        ]

        call = _rpc(
            proc,
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "models", "arguments": {}}},
        )
        text = call["result"]["content"][0]["text"]
        assert "qwen4-35b-a3b" in text
        assert "23.0 tok/s" in text

        missing = _rpc(proc, {"jsonrpc": "2.0", "id": 4, "method": "nope"})
        assert missing["error"]["code"] == -32601
    finally:
        proc.stdin.close()
        proc.wait(timeout=10)
