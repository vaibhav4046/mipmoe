"""The longer model list and "add by address". Stand-ins only: no network, no download, no engine."""
import json
import re
from pathlib import Path

import pytest

from apex_harness import advice, cli, hf, registry, setup_wizard
from apex_harness.server import models_api
from test_models import PAGE, web  # noqa: F401  (the fixture)

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT / "registry" / "models.json").read_text("utf-8"))
MORE = DATA["more"]["entries"]
SHA, OID, GIB = "a" * 40, "b" * 64, 2**30
ARCH_SOURCE = next((p for p in (ROOT / "tools/llama_src/src/llama-arch.cpp", ROOT.parents[1] / "tools/llama_src/src/llama-arch.cpp")
                    if p.is_file()), None)


def test_every_listed_model_is_complete_and_the_engine_knows_it():
    assert 40 <= len(MORE) <= 60
    ids = [e["id"] for e in DATA["models"] + DATA["uncensored"]["entries"] + MORE]
    assert len(ids) == len(set(ids))
    names = []
    for entry in MORE:
        assert entry["arch"] in hf.ARCHS, entry["id"]
        assert entry["kind"] in ("chat", "code", "reasoning", "languages")
        assert entry["why"].endswith(".") and len(entry["why"]) < 100
        assert entry["licence"] and entry["params_b"] > 0 and re.fullmatch(r"[0-9a-f]{40}", entry["revision"])
        (variant,) = entry["variants"]
        assert variant["size_bytes"] == sum(f["size_bytes"] for f in variant["files"])
        for file in variant["files"]:
            assert hf.safe_file(file["path"]) and re.fullmatch(r"[0-9a-f]{64}", file["sha256"])
            names.append(Path(file["path"]).name)
        assert "speed" not in entry and "tok_s" not in json.dumps(entry)
    assert len(names) == len(set(names))
    for entry in DATA["models"] + DATA["uncensored"]["entries"]:
        assert entry["id"] in DATA["more"]["about"] or not entry.get("variants")
    sizes = [e["variants"][0]["size_bytes"] / GIB for e in MORE]
    for low, high in ((0, 2), (2, 5), (5, 12), (12, 40), (40, 200)):
        assert any(low <= size < high for size in sizes)


@pytest.mark.skipif(ARCH_SOURCE is None, reason="the engine source is not on this machine")
def test_the_supported_list_comes_from_the_engine_source():
    assert hf.ARCHS <= set(re.findall(r'\{ LLM_ARCH_\w+,\s+"([^"]+)"', ARCH_SOURCE.read_text("utf-8")))


@pytest.mark.parametrize("address,expected", [
    ("https://huggingface.co/o/m-GGUF", ("o/m-GGUF", "main", None)),
    ("huggingface.co/o/m-GGUF/", ("o/m-GGUF", "main", None)),
    ("https://huggingface.co/o/m/tree/" + SHA, ("o/m", SHA, None)),
    ("https://huggingface.co/o/m/blob/main/Q4/x.gguf?download=true", ("o/m", "main", "Q4/x.gguf")),
])
def test_addresses(address, expected):
    assert hf.parse(address) == expected


@pytest.mark.parametrize("address", ["https://evil.example/o/m", "http://huggingface.co.evil.example/o/m", "file:///c/x",
                                     "https://user@huggingface.co/o/m", "https://huggingface.co/o", "https://huggingface.co/../m",
                                     "https://huggingface.co:8080/o/m", ""])
def test_other_addresses_are_refused(address):
    with pytest.raises(ValueError):
        hf.parse(address)


def answers(monkeypatch, arch="qwen3", gated=False, sha=OID, extra=()):
    info = {"sha": SHA, "gated": gated, "gguf": {"architecture": arch, "context_length": 4096, "total": 2_000_000_000},
            "cardData": {"license": "mit"}}
    lfs = {"oid": sha} if sha else None
    tree = [{"type": "file", "path": p, "size": s, **({"lfs": lfs} if lfs else {})}
            for p, s in [("m-Q4.gguf", GIB), ("big/x-00001-of-00002.gguf", GIB), ("big/x-00002-of-00002.gguf", GIB),
                         ("half-00001-of-00002.gguf", 5), ("mmproj-m.gguf", 5), ("README.md", 5), *extra]]
    asked = []

    def get(url):
        asked.append(url)
        assert url.startswith("https://huggingface.co/api/models/o/New-GGUF")
        return json.dumps(tree if "/tree/" in url else info)

    monkeypatch.setattr(hf, "_text", get)
    return asked


ADDRESS = "https://huggingface.co/o/New-GGUF"


def test_preview_then_add(web, monkeypatch):  # noqa: F811
    asked = answers(monkeypatch, extra=[("../evil.gguf", 5)])
    shown = web.client.post("/ui/api/models/preview", json={"address": ADDRESS}, headers=PAGE).json()
    assert (shown["repo"], shown["revision"], shown["licence"], shown["architecture"]) == ("o/New-GGUF", SHA, "mit", "qwen3")
    assert [f["file"] for f in shown["files"]] == ["big/x-00001-of-00002.gguf", "m-Q4.gguf"]
    assert shown["files"][1]["fit"] == "card" and shown["files"][1]["speed"]["kind"] == "estimate" and not web.children
    reply = web.client.post("/ui/api/models/add", json={"address": ADDRESS, "file": "m-Q4.gguf", "revision": SHA}, headers=PAGE)
    assert reply.status_code == 200, reply.json()
    ident, variant = reply.json()["id"], reply.json()["variant"]
    assert web.children[0].command[4] == ident and SHA in asked[-1]
    row = next(m for m in web.listed()["models"] if m["id"] == ident)
    assert row["variant"] == variant and row["kind"] == "chat" and not row["recommended"] and row["download"]["state"] == "running"
    saved = registry.added()
    assert saved[0]["revision"] == SHA and saved[0]["variants"][0]["files"][0]["sha256"] == OID
    assert registry.entry_dir(saved[0], [], web.models) == web.models / ident      # never over another model's file


@pytest.mark.parametrize("change,word", [({"arch": "brandnew"}, "engine"), ({"gated": "auto"}, "sign"), ({"sha": None}, "SHA-256")])
def test_add_refuses_what_it_cannot_check(web, monkeypatch, change, word):  # noqa: F811
    answers(monkeypatch, **change)
    reply = web.client.post("/ui/api/models/add", json={"address": ADDRESS, "file": "m-Q4.gguf", "revision": SHA}, headers=PAGE)
    assert reply.status_code == 400 and word in reply.json()["error"], reply.json()
    assert not web.children and not registry.added()


def test_add_refuses_without_disk_space(web, monkeypatch):  # noqa: F811
    answers(monkeypatch)
    monkeypatch.setattr(setup_wizard, "look", lambda *a, **k: setup_wizard.Machine(16, 1.0))
    reply = web.client.post("/ui/api/models/add", json={"address": ADDRESS, "file": "m-Q4.gguf", "revision": SHA}, headers=PAGE)
    assert reply.status_code == 409 and not web.children and not registry.added()


@pytest.mark.parametrize("url", ["/ui/api/models/preview", "/ui/api/models/add"])
def test_the_new_routes_are_closed_to_others(web, monkeypatch, url):  # noqa: F811
    asked = answers(monkeypatch)
    body = {"address": ADDRESS, "file": "m-Q4.gguf", "revision": SHA}
    assert web.client.post(url, json=body, headers={**PAGE, "authorization": "Bearer x"}).status_code == 401
    assert web.client.post(url, json=body, headers={"sec-fetch-site": "cross-site"}).status_code == 403
    monkeypatch.setenv("APEX_AUTH", "off")
    assert web.client.post(url, json=body, headers=PAGE).status_code == 403
    assert not asked and not web.children


def test_order_is_recommended_then_fit_then_size(web, monkeypatch):  # noqa: F811
    data = json.loads(models_api.REGISTRY.read_text("utf-8"))
    def entry(ident, gib, **more):
        return {"id": ident, "name": ident, "repo": "o/x", "kind": "code", "params_b": 1.0, "why": "For tests.",
                "variants": [{"name": "Q", "files": [{"path": ident + ".gguf", "size_bytes": int(gib * GIB)}], "size_bytes": int(gib * GIB)}], **more}
    data["more"] = {"about": {"m": {"kind": "reasoning", "why": "The test model."}},
                    "entries": [entry("huge", 60), entry("mid", 8), entry("small", 1, recommend=False), entry("free", 1, uncensored=True)]}
    models_api.REGISTRY.write_text(json.dumps(data), "utf-8")
    rows = web.listed()["models"]
    assert rows[0]["recommended"] and rows[0]["kind"] == "reasoning" and rows[0]["about"] == "The test model."
    order = [(advice.FIT_ORDER[r["fit"]], r["size_gib"]) for r in rows[1:]]
    assert order == sorted(order) and rows[-1]["id"] == "huge"
    by = {r["id"]: r for r in rows}
    assert by["free"]["uncensored"] and not by["small"]["recommended"] and by["u"]["kind"] == "chat"


def test_a_model_from_the_list_is_started_with_general_options(tmp_path):
    other = tmp_path / Path(MORE[0]["variants"][0]["files"][0]["path"]).name
    assert setup_wizard.serve_args(other, 6.0) == ["--ctx", "16384", "--model", str(other)]
    assert setup_wizard.serve_args(cli.DEFAULT_MODEL, 6.0) == ["--mode", "resident-full"]


def test_pull_takes_a_listed_model_at_its_pinned_revision(tmp_path, monkeypatch):
    import sys
    import types

    reg = tmp_path / "models.json"
    reg.write_text(json.dumps({"models": [], "more": {"entries": [
        {"id": "n", "repo": "o/n", "revision": SHA, "variants": [{"name": "Q", "files": [{"path": "n.gguf", "size_bytes": 1}]}]}]}}), "utf-8")
    monkeypatch.setattr(cli, "REGISTRY", reg)
    monkeypatch.setenv("APEX_HOME", str(tmp_path))
    seen = {}

    def download(repo_id, filename, local_dir, **more):
        seen.update(more)
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=download))
    assert cli.main(["pull", "n", "--dir", str(tmp_path / "out")]) == 0 and seen == {"revision": SHA}
