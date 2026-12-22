"""Governance: policy, provenance hash chain, middleware, MCP enforce(), certification."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from mipmoe import governance as gov
from mipmoe.governance import cli as gov_cli
from mipmoe.governance.middleware import declared_tools

SAFE = ["read", "search", "bench", "draft"]


def manifest(**over) -> gov.Manifest:
    data = {"agent_id": "a1", "delegating_user_id": "u1", "task": "t", "allow": SAFE,
            "deny": ["delete_weights", "submit_external", "spend"], **over}
    return gov.Manifest.from_dict(data)


@pytest.fixture
def store(tmp_path: Path, monkeypatch) -> gov.PolicyStore:
    monkeypatch.setenv("MIPMOE_GOVERNANCE_DIR", str(tmp_path))
    monkeypatch.delenv("MIPMOE_GOVERNANCE", raising=False)
    monkeypatch.delenv("MIPMOE_GOVERNANCE_VERBOSE", raising=False)
    st = gov.PolicyStore(tmp_path)
    st.save(manifest())
    return st


# --- policy ----------------------------------------------------------------


def test_deny_wins_over_allow() -> None:
    m = manifest(allow=SAFE + ["draft"], deny=["draft"])
    assert not m.decide("draft").allowed
    assert "deny wins" in m.decide("draft").reason


@pytest.mark.parametrize("action", ["read", "search", "bench", "draft"])
def test_safe_actions_allowed(action: str) -> None:
    assert manifest().decide(action).allowed


@pytest.mark.parametrize("action", ["delete_weights", "submit_external", "spend", "rm_rf", "unknown:/x", ""])
def test_denied_and_unknown_actions_default_deny(action: str) -> None:
    assert not manifest().decide(action).allowed
    assert not manifest(deny=[]).decide(action).allowed  # default-deny without an explicit deny


def test_high_risk_action_cannot_be_allowed_by_policy() -> None:
    with pytest.raises(gov.ManifestError):
        manifest(allow=SAFE + ["spend"])


def test_manifest_needs_identity_and_store_rejects_path_ids(tmp_path: Path) -> None:
    with pytest.raises(gov.ManifestError):
        gov.Manifest.from_dict({"agent_id": "a"})
    assert gov.PolicyStore(tmp_path).load("../evil") is None


def test_tool_classification_hints_and_override() -> None:
    m = manifest(tool_actions={"my_tool": "spend"})
    assert m.classify_tool("send_email") == "submit_external"
    assert m.classify_tool("purchase_item") == "spend"
    assert m.classify_tool("MY_TOOL") == "spend"
    assert m.classify_tool("read_file") is None


# --- provenance chain ------------------------------------------------------


def _log(tmp_path: Path, n: int = 5) -> gov.ProvenanceLog:
    log = gov.ProvenanceLog(tmp_path / "p.jsonl")
    for i in range(n):
        log.append({"agent_id": "a1", "action": "draft", "i": i}, body=f"prompt {i}")
    return log


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def test_chain_verifies_and_hashes_link(tmp_path: Path) -> None:
    log = _log(tmp_path)
    report = gov.verify_chain(log.path)
    assert report == {"ok": True, "records": 5, "error": None, "line": None}


def test_chain_detects_edited_line(tmp_path: Path) -> None:
    log = _log(tmp_path)
    lines = _lines(log.path)
    lines[2] = lines[2].replace('"draft"', '"read"')
    log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = gov.verify_chain(log.path)
    assert not report["ok"] and report["line"] == 3 and "edited" in report["error"]


def test_chain_detects_deleted_middle_line(tmp_path: Path) -> None:
    log = _log(tmp_path)
    lines = _lines(log.path)
    del lines[1]
    log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    report = gov.verify_chain(log.path)
    assert not report["ok"] and report["line"] == 2


def test_chain_detects_deleted_first_and_tail_lines(tmp_path: Path) -> None:
    log = _log(tmp_path)
    lines = _lines(log.path)
    log.path.write_text("\n".join(lines[1:]) + "\n", encoding="utf-8")
    assert not gov.verify_chain(log.path)["ok"]
    log.path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    report = gov.verify_chain(log.path)
    assert not report["ok"] and "truncated" in report["error"]


def test_chain_detects_reordered_lines(tmp_path: Path) -> None:
    log = _log(tmp_path)
    lines = _lines(log.path)
    lines[1], lines[2] = lines[2], lines[1]
    log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert not gov.verify_chain(log.path)["ok"]


def test_chain_missing_file_and_garbage(tmp_path: Path) -> None:
    assert not gov.verify_chain(tmp_path / "none.jsonl")["ok"]
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n", encoding="utf-8")
    assert not gov.verify_chain(bad)["ok"]


def test_log_resumes_chain_across_instances(tmp_path: Path) -> None:
    _log(tmp_path, 2)
    gov.ProvenanceLog(tmp_path / "p.jsonl").append({"action": "read"})
    assert gov.verify_chain(tmp_path / "p.jsonl")["records"] == 3


def test_prompt_body_is_hashed_never_stored_by_default(tmp_path: Path) -> None:
    log = gov.ProvenanceLog(tmp_path / "p.jsonl")
    rec = log.append({"action": "draft"}, body="my secret prompt")
    raw = log.path.read_text(encoding="utf-8")
    assert "my secret prompt" not in raw
    assert rec["body_sha256"] == gov.body_digest("my secret prompt")
    verbose = gov.ProvenanceLog(tmp_path / "v.jsonl", verbose=True)
    verbose.append({"action": "draft"}, body="visible prompt")
    assert "visible prompt" in verbose.path.read_text(encoding="utf-8")


# --- enforce() (the MCP entry) --------------------------------------------


def test_enforce_allows_and_logs(store: gov.PolicyStore) -> None:
    decision = gov.enforce("a1", "search", tool="pager", body='{"q": 1}', store=store)
    assert decision.allowed
    rows = [json.loads(line) for line in _lines(store.root / "provenance.jsonl")]
    assert rows[0]["tool"] == "pager" and rows[0]["decision"] == "allow"
    assert gov.verify_chain(store.root / "provenance.jsonl")["ok"]


def test_enforce_denies_unknown_agent_and_high_risk(store: gov.PolicyStore) -> None:
    with pytest.raises(gov.PolicyDenied):
        gov.enforce("ghost", "read", store=store)
    with pytest.raises(gov.PolicyDenied) as err:
        gov.enforce("a1", "spend", store=store)
    assert err.value.decision.action == "spend"
    assert [json.loads(x)["decision"] for x in _lines(store.root / "provenance.jsonl")] == ["deny", "deny"]


def test_enforce_audit_logs_but_never_blocks(store: gov.PolicyStore, monkeypatch) -> None:
    monkeypatch.setenv("MIPMOE_GOVERNANCE", "audit")
    assert not gov.enforce("a1", "spend", store=store).allowed


def test_auto_mode_passes_anonymous_when_nothing_configured(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MIPMOE_GOVERNANCE_DIR", str(tmp_path))
    assert gov.enforce(None, "draft", store=gov.PolicyStore(tmp_path)).allowed
    assert not (tmp_path / "provenance.jsonl").exists()


# --- middleware over every gateway protocol ---------------------------------


def _gateway(store: gov.PolicyStore) -> TestClient:
    app = FastAPI()
    for path in ("/v1/chat/completions", "/v1/messages", "/v1/responses", "/api/chat", "/api/generate",
                 "/v1/surprise"):
        app.add_api_route(path, lambda: {"ok": True}, methods=["POST"])  # body replay checked below

    @app.post("/echo-ungoverned")
    async def echo():
        return {"ok": True}

    @app.get("/v1/models")
    async def models():
        return {"data": []}

    @app.get("/api/tags")
    async def tags():
        return {"models": []}

    gov.install(app, store)
    return TestClient(app)


AGENT = {"X-MipMoE-Agent-Id": "a1"}
PROTOCOL_PATHS = ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/api/chat", "/api/generate"]


@pytest.mark.parametrize("path", PROTOCOL_PATHS)
def test_each_protocol_allows_a_manifest_agent_and_blocks_others(store: gov.PolicyStore, path: str) -> None:
    client = _gateway(store)
    assert client.post(path, json={"x": 1}, headers=AGENT).status_code == 200
    denied = client.post(path, json={"x": 1}, headers={"X-MipMoE-Agent-Id": "ghost"})
    assert denied.status_code == 403
    assert denied.json()["error"]["type"] == "mipmoe_policy_denied"


def test_read_routes_and_unknown_governed_routes(store: gov.PolicyStore) -> None:
    client = _gateway(store)
    assert client.get("/v1/models", headers=AGENT).status_code == 200
    assert client.get("/api/tags", headers=AGENT).status_code == 200
    assert client.post("/v1/surprise", json={}, headers=AGENT).status_code == 403  # default-deny
    assert client.post("/echo-ungoverned", json={}).status_code == 200


def test_declared_action_header_cannot_escalate(store: gov.PolicyStore) -> None:
    client = _gateway(store)
    ok = client.post("/v1/chat/completions", json={}, headers={**AGENT, "X-MipMoE-Action": "search"})
    assert ok.status_code == 200
    bad = client.post("/v1/chat/completions", json={}, headers={**AGENT, "X-MipMoE-Action": "spend"})
    assert bad.status_code == 403


def test_declared_risky_tool_is_blocked_and_safe_tool_passes(store: gov.PolicyStore) -> None:
    client = _gateway(store)
    risky = {"tools": [{"type": "function", "function": {"name": "send_email", "parameters": {}}}]}
    safe = {"tools": [{"name": "read_file"}]}
    assert client.post("/v1/chat/completions", json=risky, headers=AGENT).status_code == 403
    assert client.post("/v1/messages", json=safe, headers=AGENT).status_code == 200
    assert declared_tools(json.dumps(risky).encode()) == ["send_email"]


def test_user_mismatch_is_denied(store: gov.PolicyStore) -> None:
    client = _gateway(store)
    resp = client.post("/api/chat", json={}, headers={**AGENT, "X-MipMoE-User-Id": "someone-else"})
    assert resp.status_code == 403
    assert client.post("/api/chat", json={}, headers={**AGENT, "X-MipMoE-User-Id": "u1"}).status_code == 200


def test_middleware_logs_hash_not_body_and_body_still_reaches_handler(store: gov.PolicyStore) -> None:
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        return {"echo": (await request.json())["secret"]}

    gov.install(app, store)
    resp = TestClient(app).post("/v1/chat/completions", json={"secret": "hunter2-prompt"}, headers=AGENT)
    assert resp.json() == {"echo": "hunter2-prompt"}
    raw = (store.root / "provenance.jsonl").read_text(encoding="utf-8")
    assert "hunter2-prompt" not in raw and "body_sha256" in raw


def test_real_gateway_app_is_governed(store: gov.PolicyStore, monkeypatch) -> None:
    monkeypatch.setenv("MIPMOE_BACKEND_HOLD_S", "0")
    import mipmoe.server.app as api

    client = TestClient(api.app)
    body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/chat/completions", json=body, headers={"X-MipMoE-Agent-Id": "ghost"}).status_code == 403
    assert client.post("/v1/messages", json={**body, "max_tokens": 1},
                       headers={"X-MipMoE-Agent-Id": "ghost"}).status_code == 403
    assert client.post("/api/chat", json=body, headers={"X-MipMoE-Agent-Id": "ghost"}).status_code == 403
    assert client.post("/v1/responses", json={"model": "m", "input": "hi"},
                       headers={"X-MipMoE-Agent-Id": "ghost"}).status_code == 403
    allowed = client.post("/v1/chat/completions", json=body, headers=AGENT)
    assert allowed.status_code != 403  # reached the gateway (503: no backend in tests)


# --- loopback, certification, cli ------------------------------------------


def test_only_loopback_hosts_are_accepted() -> None:
    assert gov.loopback_only("127.0.0.1") == "127.0.0.1"
    for host in ("0.0.0.0", "192.168.1.5", "::"):
        with pytest.raises(ValueError):
            gov.loopback_only(host)


def _junit(path: Path, passed: int, failed: int, skipped: int = 0) -> Path:
    cases = ([f'<testcase name="p{i}"/>' for i in range(passed)]
             + [f'<testcase name="f{i}"><failure/></testcase>' for i in range(failed)]
             + [f'<testcase name="s{i}"><skipped/></testcase>' for i in range(skipped)])
    path.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>", encoding="utf-8")
    return path


def test_certification_scores_come_from_test_results(tmp_path: Path) -> None:
    cert = gov.certify_junit("skill-a", _junit(tmp_path / "a.xml", passed=19, failed=1, skipped=5))
    assert (cert["passed"], cert["total"], cert["score"], cert["level"]) == (19, 20, 0.95, "gold")
    assert gov.certify_junit("s", _junit(tmp_path / "b.xml", 9, 1))["level"] == "silver"
    assert gov.certify_junit("s", _junit(tmp_path / "c.xml", 8, 2))["level"] == "bronze"
    assert gov.certify_junit("s", _junit(tmp_path / "d.xml", 5, 5))["level"] == "uncertified"
    assert gov.certify("s", 2, 2)["level"] == "uncertified"  # too few tests to certify
    with pytest.raises(ValueError):
        gov.certify("s", 3, 2)


def test_certificate_changes_with_evidence(tmp_path: Path) -> None:
    assert gov.certify("s", 3, 3, "a")["evidence_sha256"] != gov.certify("s", 3, 3, "b")["evidence_sha256"]
    path = gov.save_certificate(gov.certify("s", 3, 3), tmp_path)
    assert json.loads(path.read_text(encoding="utf-8"))["skill"] == "s"


def test_cli_register_policy_verify_certify(tmp_path: Path, capsys) -> None:
    parser = argparse.ArgumentParser()
    gov_cli.register(parser.add_subparsers(dest="command", required=True))
    d = str(tmp_path / "g")
    args = parser.parse_args(["governance", "--dir", d, "policy-add", "--agent", "x", "--user", "u"])
    assert args.func(args) == 0 and gov.PolicyStore(d).load("x").decide("read").allowed
    bad = parser.parse_args(["governance", "--dir", d, "policy-add", "--agent", "y", "--user", "u",
                             "--allow", "spend"])
    assert bad.func(bad) == 2
    _log = gov.ProvenanceLog(Path(d) / "provenance.jsonl")
    _log.append({"action": "read"})
    ver = parser.parse_args(["governance", "--dir", d, "verify-log"])
    assert ver.func(ver) == 0
    xml = _junit(tmp_path / "j.xml", 10, 0)
    cert = parser.parse_args(["governance", "--dir", d, "certify", "--skill", "k", "--junit", str(xml)])
    assert cert.func(cert) == 0
    assert '"gold"' in capsys.readouterr().out


def test_guard_mcp_call_maps_tools_to_actions_and_denies_unknown(store: gov.PolicyStore, monkeypatch) -> None:
    monkeypatch.setenv("MIPMOE_AGENT_ID", "a1")
    assert gov.guard_mcp_call("mipmoe_pager_1m_query", {"q": "x"}).action == "search"
    assert gov.guard_mcp_call("mipmoe_code_verify").action == "bench"
    with pytest.raises(gov.PolicyDenied):
        gov.guard_mcp_call("mipmoe_delete_everything")  # unlisted tool = unknown action
    monkeypatch.setenv("MIPMOE_AGENT_ID", "ghost")
    with pytest.raises(gov.PolicyDenied):
        gov.guard_mcp_call("mipmoe_model_status")
    assert gov.verify_chain(store.root / "provenance.jsonl")["ok"]
    assert "mipmoe_pager_1m_query" in (store.root / "provenance.jsonl").read_text(encoding="utf-8")
    assert '"q"' not in (store.root / "provenance.jsonl").read_text(encoding="utf-8")  # args hashed, not stored
