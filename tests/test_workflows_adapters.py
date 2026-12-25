"""Registry honesty (uncensored + adapters), the LoRA toggle mechanism, loopback-only serving."""
from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path

import pytest

from apex_harness.governance.middleware import (
    GovernanceMiddleware,
    loopback_only,
    peer_is_loopback,
)
from apex_harness.workflows.adapters import AdapterError, AdapterManager

ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "registry" / "models.json"
REGISTRY = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
MODEL_IDS = {m["id"] for m in REGISTRY["models"]}
HEX64 = re.compile(r"^[0-9a-f]{64}$")


# --- registry honesty -------------------------------------------------------------


def _all_files(entry: dict):
    for variant in entry.get("variants", []):
        yield from variant["files"]


@pytest.mark.parametrize("entry", REGISTRY["uncensored"]["entries"], ids=lambda e: e["id"])
def test_uncensored_entries_are_verified_with_hashes_or_explicitly_empty(entry: dict) -> None:
    status = entry["verified"]["status"]
    assert status in ("verified", "unverified")
    assert entry["base_model_id"] in MODEL_IDS
    if status == "unverified":
        assert entry["repo"] is None and entry["variants"] == []  # nothing invented
        assert entry["verified"]["source"] is None
        return
    assert entry["verified"]["source"] == f"https://huggingface.co/{entry['repo']}/tree/main"
    assert entry["verified"]["api_revision"]
    assert entry["variants"]
    for variant in entry["variants"]:
        assert variant["size_bytes"] == sum(f["size_bytes"] for f in variant["files"])
        assert variant["file"] == variant["files"][0]["path"]
        for file in variant["files"]:
            assert isinstance(file["size_bytes"], int) and file["size_bytes"] > 0
            assert HEX64.match(file["sha256"]), file["path"]


def test_the_local_qwen4_abliterated_variant_matches_the_stock_quant_layout() -> None:
    entry = next(e for e in REGISTRY["uncensored"]["entries"] if e["id"] == "huihui-qwen4-35b-a3b-abliterated")
    local = next(v for v in entry["variants"] if v["quant"] == "UD-IQ2_XXS")
    stock = next(v for v in next(m for m in REGISTRY["models"] if m["id"] == "qwen4-35b-a3b")["variants"]
                 if v["quant"] == "UD-IQ2_XXS")
    assert [Path(f["path"]).name for f in local["files"]] == [Path(f["path"]).name for f in stock["files"]]
    assert local["size_bytes"] == stock["size_bytes"]


def test_registry_keeps_the_original_model_list() -> None:
    assert REGISTRY["models"][0]["id"] == "qwen4-35b-a3b" and len(REGISTRY["models"]) == 10


@pytest.mark.parametrize("adapter", REGISTRY["adapters"]["entries"], ids=lambda a: a["id"])
def test_adapter_entries_are_quant_specific_and_not_claimed_compatible_with_the_local_base(adapter: dict) -> None:
    assert adapter["kind"] == "lora-gguf" and adapter["verified"]["status"] == "verified"
    assert HEX64.match(adapter["file"]["sha256"]) and adapter["file"]["size_bytes"] > 0
    assert adapter["compatible_with_local_base"] is False
    assert re.fullmatch(adapter["base_file_pattern"], adapter["base_files_seen"][0])
    assert not re.fullmatch(adapter["base_file_pattern"], "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")


def test_mechanism_documents_the_llama_server_toggle() -> None:
    mech = REGISTRY["adapters"]["mechanism"]
    assert "--lora-init-without-apply" in mech["launch_flags"][1] and "/lora-adapters" in mech["toggle"]


# --- toggle mechanism with a fake llama-server -----------------------------------------


class FakeLlama:
    def __init__(self, names: list[str], stuck: bool = False) -> None:
        self.scales = {i: 0.0 for i in range(len(names))}
        self.names, self.stuck, self.log = names, stuck, []

    def __call__(self, method: str, url: str, body):
        self.log.append((method, url.rsplit("/", 1)[-1], body))
        if method == "POST" and not self.stuck:
            for item in body:
                self.scales[item["id"]] = item["scale"]
            return {"success": True}
        return [{"id": i, "path": f"/models/{n}", "scale": self.scales[i]} for i, n in enumerate(self.names)]


@pytest.fixture
def setup(tmp_path: Path):
    adapter_file = tmp_path / "ad.gguf"
    adapter_file.write_bytes(b"tiny adapter bytes")
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"adapters": {"entries": [{
        "id": "a1", "name": "A1", "verified": {"status": "verified"},
        "file": {"sha256": hashlib.sha256(b"tiny adapter bytes").hexdigest()},
        "base_file_pattern": r"^Base-Q-0000\d-of-0000\d\.gguf$", "compatible_with_local_base": False},
        {"id": "u1", "name": "U", "verified": {"status": "unverified"}, "file": {"sha256": None},
         "base_file_pattern": "x"}]}}), encoding="utf-8")
    fake = FakeLlama(["other.gguf", "ad.gguf"])
    mgr = AdapterManager(tmp_path / "state", registry=reg, http=fake)
    return mgr, fake, adapter_file


BASE_OK = "D:/models/Base-Q-00001-of-00002.gguf"


def test_enable_then_disable_round_trips_and_records_state(setup) -> None:
    mgr, fake, path = setup
    assert mgr.list()[0]["enabled"] is False
    out = mgr.enable("a1", path, BASE_OK)
    assert out == {"adapter": "a1", "enabled": True, "scale": 1.0, "slot": 1}
    assert fake.scales == {0: 0.0, 1: 1.0}  # the other adapter was left alone
    state = json.loads(mgr.state_path.read_text(encoding="utf-8"))["a1"]
    assert state["enabled"] is True and state["base_file"] == BASE_OK and state["changed"]
    assert mgr.list()[0]["enabled"] is True
    mgr.disable("a1", path)
    assert fake.scales[1] == 0.0
    assert json.loads(mgr.state_path.read_text(encoding="utf-8"))["a1"]["enabled"] is False


def test_enable_is_refused_for_a_mismatched_base_and_changes_nothing(setup) -> None:
    mgr, fake, path = setup
    with pytest.raises(AdapterError, match="does not match"):
        mgr.enable("a1", path, "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
    assert fake.log == [] and not mgr.state_path.exists()
    assert mgr.check_compat("a1", BASE_OK)[0] is True
    assert mgr.check_compat("u1", BASE_OK) == (False, "adapter entry is not verified")


def test_enable_is_refused_for_a_file_with_the_wrong_hash(setup, tmp_path: Path) -> None:
    mgr, fake, _ = setup
    bad = tmp_path / "ad.gguf.evil"
    bad.write_bytes(b"something else")
    with pytest.raises(AdapterError, match="sha256"):
        mgr.enable("a1", bad, BASE_OK)
    assert fake.log == []


def test_server_that_does_not_apply_the_scale_is_reported(setup) -> None:
    mgr, fake, path = setup
    fake.stuck = True
    with pytest.raises(AdapterError, match="server reports"):
        mgr.enable("a1", path, BASE_OK)


def test_adapter_not_loaded_in_the_server_is_an_error(setup, tmp_path: Path) -> None:
    mgr, fake, path = setup
    fake.names = ["other.gguf"]
    fake.scales = {0: 0.0}
    with pytest.raises(AdapterError, match="not loaded"):
        mgr.disable("a1", path)


def test_launch_args_load_without_applying_and_unknown_ids_fail(setup) -> None:
    mgr, _, path = setup
    assert mgr.launch_args("a1", path, BASE_OK) == ["--lora", str(path), "--lora-init-without-apply"]
    with pytest.raises(AdapterError):
        mgr.launch_args("a1", path, "other-base.gguf")
    with pytest.raises(AdapterError, match="unknown adapter"):
        mgr.entry("nope")


def test_real_registry_adapter_cannot_be_enabled_on_the_local_base(tmp_path: Path) -> None:
    mgr = AdapterManager(tmp_path, http=FakeLlama(["x.gguf"]))
    adapter = REGISTRY["adapters"]["entries"][0]["id"]
    ok, why = mgr.check_compat(adapter, "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf")
    assert not ok and "does not match" in why


# --- loopback only ---------------------------------------------------------------------------


@pytest.mark.parametrize("url", ["http://0.0.0.0:8080", "http://192.168.1.4:8080", "http://example.com"])
def test_adapter_manager_refuses_a_non_loopback_server(tmp_path: Path, url: str) -> None:
    with pytest.raises(ValueError, match="127.0.0.1"):
        AdapterManager(tmp_path, base_url=url)


def test_loopback_helpers() -> None:
    assert [peer_is_loopback((h, 1)) for h in ("127.0.0.1", "::1", "::ffff:127.0.0.1", "localhost")] == [True] * 4
    assert [peer_is_loopback((h, 1)) for h in ("10.0.0.5", "8.8.8.8", "fe80::1")] == [False] * 3
    with pytest.raises(ValueError):
        loopback_only("0.0.0.0")


def test_cli_serve_commands_default_to_127_0_0_1() -> None:
    from apex_harness.cli import build_parser

    parser = build_parser()
    assert parser.parse_args(["serve-api"]).host == "127.0.0.1"
    assert parser.parse_args(["ui"]).host == "127.0.0.1"


def test_gateway_rejects_a_remote_peer_even_if_bound_wide() -> None:
    sent: list[dict] = []
    reached: list[bool] = []

    async def inner(scope, receive, send):
        reached.append(True)

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b""}

    app = GovernanceMiddleware(inner)
    base = {"type": "http", "method": "GET", "path": "/health", "headers": []}
    asyncio.run(app({**base, "client": ("203.0.113.9", 5555)}, receive, send))
    assert sent[0]["status"] == 403 and not reached
    asyncio.run(app({**base, "client": ("127.0.0.1", 5555)}, receive, send))
    assert reached == [True]


def test_adapter_cli_list_and_refusal(tmp_path: Path, capsys) -> None:
    import argparse

    from apex_harness.workflows import cli as wf_cli

    parser = argparse.ArgumentParser()
    wf_cli.register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(["workflow", "adapter", "--state-dir", str(tmp_path), "list"])
    assert args.func(args) == 0 and "enabled" in capsys.readouterr().out
    adapter = REGISTRY["adapters"]["entries"][0]["id"]
    args = parser.parse_args(["workflow", "adapter", "--state-dir", str(tmp_path), "launch-args", adapter,
                              "--file", str(tmp_path / "x.gguf"), "--base", "Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"])
    assert args.func(args) == 2
    args = parser.parse_args(["workflow", "adapter", "--state-dir", str(tmp_path), "--url", "http://0.0.0.0:1", "list"])
    with pytest.raises(ValueError):
        args.func(args)
