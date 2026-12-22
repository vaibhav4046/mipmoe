"""Control Center (mipmoe/server/ui_pages.py): page render, panel contracts, safety gates, asset hygiene.

Every store is redirected to tmp_path through the same environment variables
the real code reads, so no test touches real configs, vaults or logs.
"""
from __future__ import annotations

import json
import os
import re
import socket
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mipmoe.server.app as api
from mipmoe.connectors import core as conn_core
from mipmoe.governance import Manifest, PolicyDenied, PolicyStore, enforce
from mipmoe.mcp_tools.jobs.tracker import Tracker
from mipmoe.server import ui_pages
from mipmoe.tokenomics import routes as tokenomics_routes
from mipmoe.tokenomics.tracker import Tracker as RateTracker
from mipmoe.vault.store import Vault

HUMAN = {"Sec-Fetch-Site": "same-origin"}
PAGES = ("/ui/", "/ui/models", "/ui/telemetry", "/ui/provenance", "/ui/vault", "/ui/jobs", "/ui/connectors")
TOKENOMICS_KEYS = ("single", "swarm", "ttft", "abt", "cache", "vram", "spill", "ram", "pagefile", "temp", "saved")
ALLOWED_HOSTS = ("127.0.0.1", "localhost", "[::1]", "www.w3.org")
URL = re.compile(r"https?://([^/\s\"'<>)\]:]+|\[[^\]]+\])")
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\u2190-\u21FF\u2300-\u23FF]")


@pytest.fixture
def stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("home", "governance", "vault", "work"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("MIPMOE_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("MIPMOE_GOVERNANCE_DIR", str(tmp_path / "governance"))
    monkeypatch.setenv("MIPMOE_VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("MIPMOE_WORK_DIR", str(tmp_path / "work"))
    return tmp_path


@pytest.fixture
def client(stores: Path) -> TestClient:
    return TestClient(api.app, base_url="http://127.0.0.1")


class Scan(HTMLParser):
    """Collects what the icon and asset rules need from one served page."""

    def __init__(self) -> None:
        super().__init__()
        self.svgs: list[dict] = []
        self.uses: list[str] = []
        self.symbols: set[str] = set()
        self.tags: list[tuple[str, dict]] = []
        self.stack: list[tuple[str, list[str]]] = []
        self.empty_controls: list[str] = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.tags.append((tag, attrs))
        if tag == "svg":
            self.svgs.append(attrs)
        if tag == "use":
            self.uses.append(attrs.get("href", ""))
        if tag == "symbol":
            self.symbols.add(attrs.get("id", ""))
        if tag in ("button", "a", "h2", "h3"):
            self.stack.append((tag, []))

    def handle_data(self, data):
        if self.stack and data.strip():
            self.stack[-1][1].append(data.strip())

    def handle_endtag(self, tag):
        if self.stack and self.stack[-1][0] == tag:
            _, text = self.stack.pop()
            if not text:
                self.empty_controls.append(tag)


def scan(markup: str) -> Scan:
    parser = Scan()
    parser.feed(markup)
    return parser


def page(client: TestClient, path: str) -> str:
    response = client.get(path)
    assert response.status_code == 200, path
    assert response.headers["content-type"].startswith("text/html")
    return response.text


# --- render and asset hygiene -------------------------------------------------


@pytest.mark.parametrize("path", PAGES)
def test_page_renders_with_nav_sprite_and_csp(client: TestClient, path: str) -> None:
    markup = page(client, path)
    assert "Content-Security-Policy" in markup and "default-src 'none'" in markup
    assert '<a class="skip" href="#main">' in markup and '<main id="main" data-home=' in markup
    for _, href, _, _ in ui_pages.NAV:
        assert f'href="{href}"' in markup
    assert 'aria-current="page"' in markup
    assert 'class="sprite"' in markup


@pytest.mark.parametrize("path", PAGES)
def test_no_external_references_or_scripts(client: TestClient, path: str) -> None:
    markup = page(client, path)
    for host in URL.findall(markup):
        assert host in ALLOWED_HOSTS, f"external URL host {host!r} on {path}"
    parsed = scan(markup)
    for tag, attrs in parsed.tags:
        if tag == "script":
            assert attrs.get("src", "").startswith("/ui/static/") and "onload" not in attrs
        if tag == "link":
            assert attrs.get("href", "").startswith(("/ui/static/", "data:"))
        assert tag not in ("img", "iframe", "object", "embed", "picture", "video", "audio", "source"), tag
        assert not any(name.startswith("on") for name in attrs), f"inline handler on <{tag}>"
        assert "style" not in attrs, f"inline style on <{tag}>"
    assert "<style" not in markup.lower() and "@import" not in markup


def test_static_assets_are_self_contained(client: TestClient) -> None:
    for name, kind in ui_pages.STATIC_TYPES.items():
        response = client.get(f"/ui/static/{name}")
        assert response.status_code == 200 and response.headers["content-type"].startswith(kind)
        for host in URL.findall(response.text):
            assert host in ALLOWED_HOSTS or host == "www.w3.org", f"{name}: {host}"
        assert "@font-face" not in response.text and "@import" not in response.text
        assert "innerHTML" not in response.text and "eval(" not in response.text
    assert client.get("/ui/static/icons.json").status_code == 404
    assert client.get("/ui/static/..%2fapp.py").status_code in (404, 422)


@pytest.mark.parametrize("path", PAGES)
def test_no_emoji_and_no_icon_fonts(client: TestClient, path: str) -> None:
    markup = page(client, path)
    assert not EMOJI.search(markup), EMOJI.search(markup)
    for sheet in ("control.css", "control.js"):
        assert not EMOJI.search(client.get(f"/ui/static/{sheet}").text)
    assert not EMOJI.search((ui_pages.STATIC_DIR / "icons.json").read_text(encoding="utf-8"))
    assert not re.search(r"\b(fa-|fas |material-icons|bi-|glyphicon|icon-font)", markup)


@pytest.mark.parametrize("path", PAGES)
def test_every_icon_is_inline_decorative_svg_beside_text(client: TestClient, path: str) -> None:
    parsed = scan(page(client, path))
    visible = [a for a in parsed.svgs if a.get("class") != "sprite"]
    assert visible, "page has no icons"
    for attrs in visible:
        assert attrs.get("class") == "ic" and attrs.get("aria-hidden") == "true" and attrs.get("focusable") == "false"
    assert parsed.uses and all(ref.startswith("#i-") and ref[1:] in parsed.symbols for ref in parsed.uses), "icon points outside the inline sprite"
    assert not parsed.empty_controls, f"icon-only control without text: {parsed.empty_controls}"


def test_icon_set_is_consistent_and_covers_every_app() -> None:
    assert set(conn_core.app_ids()) <= set(ui_pages.APP_ICONS)
    assert set(ui_pages.APP_ICONS.values()) <= set(ui_pages.ICONS)
    assert {ico for *_, ico in ui_pages.NAV} <= set(ui_pages.ICONS)
    for name, body in ui_pages.ICONS.items():
        assert re.fullmatch(r"(<(path|circle|rect)\b[^<>]*/>)+", body), name
        assert "fill=" not in body and "stroke" not in body and "#" not in body, f"{name} hard-codes paint"
    assert "<symbol" in ui_pages.sprite() and len(re.findall(r"<symbol", ui_pages.sprite())) == len(ui_pages.ICONS)
    assert "app-claude" in ui_pages.ICONS and ui_pages.icon("check").startswith("<svg")


# --- (a) tokenomics -------------------------------------------------------------


def test_tokenomics_panel_hooks_match_endpoint_and_client(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tokenomics_routes, "TRACKER", RateTracker())
    markup = page(client, "/ui/")
    js = client.get("/ui/static/control.js").text
    hooks = set(re.findall(r'data-f="(\w+)"', markup))
    assert hooks == set(TOKENOMICS_KEYS)
    for key in TOKENOMICS_KEYS:
        assert f"{key}: [" in js, key
    assert 'data-endpoint="/metrics/tokenomics"' in markup and 'data-estimate-label' in markup and "ESTIMATE ONLY" in markup
    data = client.get("/metrics/tokenomics").json()
    for key in ("single_stream_tok_s", "swarm_aggregate_tok_s", "ttft_s", "active_bytes_per_token", "prefix_cache_hit_pct", "gpu", "memory", "estimated_cloud_savings"):
        assert key in data
    # no traffic: nothing is invented, the client renders these as a dash plus "no data yet"
    assert data["single_stream_tok_s"]["median"] is None and data["swarm_aggregate_tok_s"]["value"] is None and data["ttft_s"]["median"] is None
    assert data["estimated_cloud_savings"]["label"].startswith("ESTIMATE ONLY")
    assert 'NODATA = "-"' in js and "no data yet: " in js


# --- (c) model hub -----------------------------------------------------------------


def test_fit_badges_follow_the_registry_rule_on_stated_sizes() -> None:
    rule = {"headroom": 1.15, "ram_for_weights_gib": 12}
    gib = 2**30
    assert ui_pages.fit_for({"size_bytes": 2 * gib}, rule, 4) == ("full-gpu", "estimate")
    assert ui_pages.fit_for({"size_bytes": 10 * gib}, rule, 6) == ("gpu+ram", "estimate")
    assert ui_pages.fit_for({"size_bytes": 20 * gib}, rule, 6) == ("ssd-paged", "estimate")
    assert ui_pages.fit_for({}, rule, 6) == ("unknown", "no size stated")
    stated = {"size_bytes": 20 * gib, "fit": {"6gb": {"class": "ssd-paged", "basis": "benchmark"}}}
    assert ui_pages.fit_for(stated, rule, 6) == ("ssd-paged", "benchmark")


def test_model_hub_lists_standard_uncensored_and_adapters(client: TestClient, stores: Path) -> None:
    registry = json.loads((ROOT / "registry" / "models.json").read_text(encoding="utf-8"))
    markup = page(client, "/ui/models")
    for entry in registry["models"] + registry["uncensored"]["entries"]:
        assert entry["id"] in markup and entry["name"] in markup
    assert "Uncensored builds" in markup and "Safety filtering is reduced" in markup
    for adapter in registry["adapters"]["entries"]:
        assert adapter["name"] in markup
    assert "does not match local base" in markup and ">off<" in markup
    for text in ("4 GB VRAM", "6 GB VRAM", "ssd-paged", "gpu+ram"):
        assert text in markup
    data = client.get("/ui/api/modelhub").json()
    assert {m["id"] for m in data["models"]} == {m["id"] for m in registry["models"]}
    assert all(not a["enabled"] for a in data["adapters"])
    # a recorded toggle state is shown, not guessed
    adapter_id = registry["adapters"]["entries"][0]["id"]
    state = stores / "work" / "adapters"
    state.mkdir()
    (state / "state.json").write_text(json.dumps({adapter_id: {"enabled": True}}), encoding="utf-8")
    assert ">on<" in page(client, "/ui/models")
    assert {a["id"]: a["enabled"] for a in client.get("/ui/api/modelhub").json()["adapters"]}[adapter_id] is True


# --- (b) provenance and permissions ---------------------------------------------------


def seed_governance() -> None:
    PolicyStore().save(Manifest.from_dict({"agent_id": "reader", "delegating_user_id": "owner", "task": "read and search", "allow": ["read", "search"], "deny": ["bench"]}))
    for action in ("read", "bench", "submit_external"):
        try:
            enforce("reader", action, tool="t", endpoint="test", force=True)
        except PolicyDenied:
            pass


def test_provenance_empty_state_is_explicit(client: TestClient) -> None:
    markup = page(client, "/ui/provenance")
    assert "NO LOG" in markup and "No agent manifests" in markup and "No records yet" in markup
    assert client.get("/ui/api/provenance").json()["chain"]["ok"] is None


def test_provenance_verifies_chain_and_shows_manifests(client: TestClient, stores: Path) -> None:
    seed_governance()
    view = client.get("/ui/api/provenance").json()
    assert view["chain"]["ok"] is True and view["chain"]["records"] == 3
    manifest = view["manifests"][0]
    assert manifest["decisions"] == {"read": True, "search": True, "bench": False, "draft": False, "delete_weights": False, "submit_external": False, "spend": False}
    markup = page(client, "/ui/provenance")
    assert "CHAIN INTACT" in markup and "reader" in markup and "default-deny" in markup or "deny wins" in markup
    assert markup.count(">allow<") >= 2 and ">deny<" in markup
    # tamper with a middle record: the page must say so
    log = stores / "governance" / "provenance.jsonl"
    lines = log.read_text(encoding="utf-8").splitlines()
    lines[1] = lines[1].replace('"action":"bench"', '"action":"read"')
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    broken = page(client, "/ui/provenance")
    assert "CHAIN BROKEN" in broken and "CHAIN INTACT" not in broken
    assert client.get("/ui/api/provenance").json()["chain"]["ok"] is False


# --- (d) vault -------------------------------------------------------------------------


def test_vault_empty_then_populated_and_view_never_creates_files(client: TestClient, stores: Path) -> None:
    markup = page(client, "/ui/vault")
    assert "No vault yet" in markup and not (stores / "vault" / "vault.db").exists()
    note = stores / "note.md"
    note.write_text("# Skills\n\nWrote a CUDA kernel reaching 153 GB/s on an RTX 3050.\n", encoding="utf-8")
    vault = Vault(stores / "vault")
    vault.ingest_path(note)
    expected = vault.stats()
    vault.close()
    data = client.get("/ui/api/vault").json()
    assert data["present"] and data["counts"]["docs"] == 1 == expected["docs"]
    assert data["docs"][0]["path"].endswith("note.md") and data["counts"]["facts"] == expected["facts"]
    filled = page(client, "/ui/vault")
    assert "note.md" in filled and "local only" in filled


# --- (e) jobs ---------------------------------------------------------------------------


@pytest.fixture
def job(stores: Path) -> tuple[int, str]:
    tracker = Tracker(stores / "vault" / "jobs.db")
    job_id = tracker.add_job("Acme Ltd", "Inference Engineer", "Optimise kernels.")
    tracker.set_score(job_id, 0.5)
    digest = tracker.save_cv(job_id, "\\documentclass{article}\\begin{document}cv\\end{document}")
    tracker.close()
    return job_id, digest


def test_jobs_queue_lists_pending_cv(client: TestClient, job: tuple[int, str]) -> None:
    job_id, digest = job
    markup = page(client, "/ui/jobs")
    assert f'data-job="{job_id}"' in markup and f'data-cv="{digest}"' in markup and "Approve CV" in markup
    assert client.get("/ui/api/jobs").json()["jobs"][0]["queue"] == "pending"


def test_jobs_empty_state(client: TestClient) -> None:
    assert "No job database yet" in page(client, "/ui/jobs")


def test_approval_is_gated_recorded_and_sends_nothing(client: TestClient, stores: Path, job: tuple[int, str], monkeypatch: pytest.MonkeyPatch) -> None:
    job_id, digest = job
    url = f"/ui/api/jobs/{job_id}/approve"
    body = {"approved_by": "Pat Reviewer", "cv_sha256": digest}
    assert client.post(url, json=body).status_code == 403  # not from the page
    assert client.post(url, json=body, headers={**HUMAN, "X-MipMoE-Agent-Id": "bot"}).status_code == 403
    assert client.post(url, json=body, headers={**HUMAN, "Host": "evil.example"}).status_code == 403
    assert client.post(url, json={**body, "approved_by": " "}, headers=HUMAN).status_code == 400
    assert client.post(url, json={**body, "cv_sha256": "0" * 64}, headers=HUMAN).status_code == 409

    real_connect = socket.socket.connect

    def loopback_only(sock, address, *args, **kwargs):  # asyncio's own self-pipe uses loopback
        if str(address[0]) not in ("127.0.0.1", "::1"):
            raise AssertionError(f"approval must not leave the machine: {address}")
        return real_connect(sock, address, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(socket.socket, "connect", loopback_only)
        reply = client.post(url, json=body, headers=HUMAN)
    assert reply.status_code == 200 and reply.json()["ok"] is True and reply.json()["sent"] is False
    tracker = Tracker(stores / "vault" / "jobs.db")
    try:
        assert tracker.find_approval(job_id, "submit", digest) is not None
        assert tracker.get_job(job_id)["status"] == "approved"  # approved, never submitted
    finally:
        tracker.close()
    assert not (stores / "vault" / "outbox").exists() and not list(stores.rglob("*.dryrun.json"))
    assert "approved by Pat Reviewer" in page(client, "/ui/jobs")


# --- (f) connectors -----------------------------------------------------------------------


def test_connectors_page_lists_every_app_with_actions(client: TestClient, stores: Path) -> None:
    markup = page(client, "/ui/connectors")
    apps = client.get("/ui/api/apps").json()["apps"]
    assert {a["app"] for a in apps} == set(conn_core.app_ids())
    for name in ("Claude Code", "Codex CLI", "Hermes", "OpenClaw", "OpenCode", "Antigravity", "Cursor", "Cline", "Ollama"):
        assert name in markup
    for app in conn_core.app_ids():
        assert f'data-app="{app}"' in markup
    for action in ("connect", "test", "disconnect", "restore"):
        assert f'data-action="{action}"' in markup
    assert "no .bak yet" in markup


def test_paths_render_home_relative_and_never_absolute(client: TestClient, stores: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = stores / "home"
    monkeypatch.setenv("MIPMOE_GOVERNANCE_DIR", str(home / ".mipmoe" / "governance"))  # stores under HOME render as ~
    monkeypatch.setenv("MIPMOE_VAULT_DIR", str(home / ".mipmoe" / "vault"))
    config = home / ".codex" / "config.toml"
    config.parent.mkdir(parents=True)
    config.write_text('model = "x"\n', encoding="utf-8")
    done = client.post("/ui/api/apps/codex/connect", json={"mode": "profile", "confirm": True}, headers=HUMAN)
    assert done.status_code == 200 and str(home) in done.json()["backup_path"]  # the API keeps the real path
    markup = page(client, "/ui/connectors")
    shown = markup.replace(f'data-home="{ui_pages._e(str(home))}"', "")  # the only place the real home may appear
    assert str(home) not in shown and str(stores) not in shown
    assert "~" + os.sep + ".codex" + os.sep + "config.toml" in shown
    assert re.search(r"newest \.bak: ~[\\/]\.codex[\\/]config\.toml\.bak\.\d{8}-\d{6}", shown)
    for path in ("/ui/", "/ui/telemetry", "/ui/provenance", "/ui/vault", "/ui/jobs"):
        body = page(client, path).replace(f'data-home="{ui_pages._e(str(home))}"', "")
        assert str(home) not in body and str(stores) not in body, path
    js = client.get("/ui/static/control.js").text
    assert "function tilde(" in js and "dataset.home" in js


def test_display_path_unit(stores: Path) -> None:
    home = stores / "home"
    assert ui_pages.display_path(home) == "~"
    assert ui_pages.display_path(home / ".claude.json") == "~" + os.sep + ".claude.json"
    assert ui_pages.display_path(str(home / "a" / "b.toml")).startswith("~")
    assert ui_pages.display_path(str(home).replace("\\", "/") + "/x") == "~/x"
    assert ui_pages.display_path("--- " + str(home / "f") + " (current)").startswith("--- ~")
    assert ui_pages.display_path(ui_pages.ROOT / "registry" / "models.json").startswith("<repo>")
    assert ui_pages.display_path("relative/path.txt") == "relative/path.txt"


def test_connector_actions_need_the_page_and_a_confirm(client: TestClient, stores: Path) -> None:
    config = stores / "home" / ".config" / "opencode" / "opencode.json"
    config.parent.mkdir(parents=True)
    original = '{"theme": "dark"}'
    config.write_text(original, encoding="utf-8")
    url = "/ui/api/apps/opencode/{}"
    assert client.post(url.format("connect"), json={"confirm": True}).status_code == 403  # no browser provenance
    assert client.post(url.format("connect"), json={"confirm": True}, headers={**HUMAN, "X-MipMoE-Agent-Id": "bot"}).status_code == 403
    assert config.read_text(encoding="utf-8") == original

    preview = client.post(url.format("connect"), json={"mode": "provider"}, headers=HUMAN)
    assert preview.status_code == 409 and preview.json()["confirm_required"] is True and preview.json()["dry_run"] is True
    assert config.read_text(encoding="utf-8") == original and not list(config.parent.glob("*.bak*"))

    done = client.post(url.format("connect"), json={"mode": "provider", "confirm": True}, headers=HUMAN)
    assert done.status_code == 200 and done.json()["status"]["connected"] is True
    backup = Path(done.json()["backup_path"])
    assert backup.is_file() and backup.read_text(encoding="utf-8") == original and backup.is_relative_to(stores / "home")
    connected_text = config.read_text(encoding="utf-8")
    assert connected_text != original

    # restore: first call previews and changes nothing; only confirm=true writes
    first = client.post(url.format("restore"), json={"mode": "provider"}, headers=HUMAN)
    assert first.status_code == 409 and first.json()["backup_path"] == str(backup)
    assert config.read_text(encoding="utf-8") == connected_text
    final = client.post(url.format("restore"), json={"mode": "provider", "confirm": "yes"}, headers=HUMAN)
    assert final.status_code == 409  # truthy but not literal true: still no write
    assert config.read_text(encoding="utf-8") == connected_text
    restored = client.post(url.format("restore"), json={"mode": "provider", "confirm": True}, headers=HUMAN)
    assert restored.status_code == 200 and restored.json()["verified"] is True
    assert config.read_bytes() == original.encode("utf-8")


def test_connector_errors_and_test_action(client: TestClient, stores: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert client.post("/ui/api/apps/nope/connect", headers=HUMAN, json={}).status_code == 404
    assert client.post("/ui/api/apps/opencode/explode", headers=HUMAN, json={}).status_code == 404
    no_backup = client.post("/ui/api/apps/opencode/restore", headers=HUMAN, json={"confirm": True})
    assert no_backup.status_code == 400 and no_backup.json()["ok"] is False
    seen = {}

    def fake_probe(app, mode=None, **_k):
        seen.update(app=app, mode=mode)
        return {"app": app, "mode": mode, "protocol": "openai-chat", "url": None, "reachable": False, "protocol_ok": False, "status": None, "error": "refused"}

    monkeypatch.setattr(conn_core, "probe", fake_probe)
    reply = client.post("/ui/api/apps/opencode/test", headers=HUMAN, json={"mode": "provider"})
    assert reply.status_code == 200 and reply.json()["reachable"] is False and seen == {"app": "opencode", "mode": "provider"}


def test_legacy_connector_endpoint_still_works(client: TestClient) -> None:
    assert client.post("/ui/connectors/nope/connect").status_code == 404
