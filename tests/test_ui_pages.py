"""Control Center (apex_harness/server/ui_pages.py): page render, panel contracts, safety gates, asset hygiene.

Every store is redirected to tmp_path through the same environment variables
the real code reads, so no test touches real configs, vaults or logs.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import apex_harness.server.app as api
from apex_harness.connectors import core as conn_core
from apex_harness.governance import Manifest, PolicyDenied, PolicyStore, enforce
from apex_harness.mcp_tools.jobs.tracker import Tracker
from apex_harness.server import ui_pages
from apex_harness.tokenomics import routes as tokenomics_routes
from apex_harness.tokenomics.tracker import Tracker as RateTracker
from apex_harness.vault.store import Vault

HUMAN = {"Sec-Fetch-Site": "same-origin"}
PAGES = ("/ui/chat", "/ui/swarm", "/ui/", "/ui/models", "/ui/telemetry", "/ui/provenance", "/ui/vault", "/ui/jobs", "/ui/connectors")
TOKENOMICS_KEYS = ("single", "swarm", "ttft", "abt", "cache", "vram", "spill", "ram", "pagefile", "temp", "saved")
ALLOWED_HOSTS = ("127.0.0.1", "localhost", "[::1]", "www.w3.org")
URL = re.compile(r"https?://([^/\s\"'<>)\]:]+|\[[^\]]+\])")
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\u2190-\u21FF\u2300-\u23FF]")


@pytest.fixture
def stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("home", "governance", "vault", "work"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("APEX_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("APEX_GOVERNANCE_DIR", str(tmp_path / "governance"))
    monkeypatch.setenv("APEX_VAULT_DIR", str(tmp_path / "vault"))
    monkeypatch.setenv("APEX_WORK_DIR", str(tmp_path / "work"))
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
        for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
            assert sink not in response.text, f"{name}: {sink}"
    assert client.get("/ui/static/icons.json").status_code == 404
    assert client.get("/ui/static/..%2fapp.py").status_code in (404, 422)


@pytest.mark.parametrize("path", PAGES)
def test_no_emoji_and_no_icon_fonts(client: TestClient, path: str) -> None:
    markup = page(client, path)
    assert not EMOJI.search(markup), EMOJI.search(markup)
    for sheet in ui_pages.STATIC_TYPES:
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
    assert client.post(url, json=body, headers={**HUMAN, "X-Apex-Agent-Id": "bot"}).status_code == 403
    assert client.post(url, json=body, headers={**HUMAN, "Host": "evil.example"}).status_code == 400  # refused before any route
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
    monkeypatch.setenv("APEX_GOVERNANCE_DIR", str(home / ".apex" / "governance"))  # stores under HOME render as ~
    monkeypatch.setenv("APEX_VAULT_DIR", str(home / ".apex" / "vault"))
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
    assert client.post(url.format("connect"), json={"confirm": True}, headers={**HUMAN, "X-Apex-Agent-Id": "bot"}).status_code == 403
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


# --- design tokens --------------------------------------------------------------------------


def css_tokens() -> dict[str, str]:
    css = (ui_pages.STATIC_DIR / "control.css").read_text(encoding="utf-8")
    return dict(re.findall(r"--([\w-]+):\s*(#[0-9A-Fa-f]{6});", css))


def contrast(one: str, two: str) -> float:
    def luminance(colour: str) -> float:
        channels = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    high, low = sorted((luminance(one), luminance(two)), reverse=True)
    return (high + 0.05) / (low + 0.05)


def test_palette_is_defined_once_as_tokens() -> None:
    tokens = {value.upper() for value in css_tokens().values()}
    assert {"#080A0D", "#11151A", "#1B2027", "#343E49", "#8D211B", "#C34A35", "#167C87", "#D6D8DE", "#D89A55", "#7774A8"} <= tokens
    css = (ui_pages.STATIC_DIR / "control.css").read_text(encoding="utf-8")
    rules = css.split("/* end of tokens */", 1)[1]
    assert not re.search(r"(?<!%23)#[0-9A-Fa-f]{3,8}\b", rules), "a rule hard-codes a colour; add a token"


def test_text_tokens_reach_wcag_aa_on_every_surface() -> None:
    tokens = css_tokens()
    for text in (name for name in tokens if name.startswith("text")):
        for surface in ("obsidian", "charcoal", "graphite", "lift"):
            assert contrast(tokens[text], tokens[surface]) >= 4.5, f"--{text} on --{surface}"
    assert contrast(tokens["on-danger"], tokens["blood"]) >= 4.5 and contrast(tokens["on-danger"], tokens["blood-lit"]) >= 4.5
    assert contrast(tokens["obsidian"], tokens["text"]) >= 4.5  # the primary button
    for surface in ("obsidian", "charcoal", "graphite"):
        assert contrast(tokens["edge"], tokens[surface]) >= 3, "field borders need 3:1"


def test_motion_stops_when_the_user_asks_for_less() -> None:
    css = (ui_pages.STATIC_DIR / "control.css").read_text(encoding="utf-8")
    reduced = css.split("@media (prefers-reduced-motion: reduce)", 1)[1]
    assert "animation: none !important" in reduced and "transition: none !important" in reduced


# --- the page scripts, run in node ------------------------------------------------------------

NODE = shutil.which("node")


def run_js(expression: str):
    """Load the page scripts with an inert document and return one expression as JSON."""
    files = [str(ui_pages.STATIC_DIR / name) for name in ("control.js", "markdown.js", "chat.js", "swarm.js")]
    program = (
        "const fs=require('fs'),vm=require('vm');"
        "globalThis.document={addEventListener(){},getElementById(){return null}};"
        f"for(const f of {json.dumps(files)})vm.runInThisContext(fs.readFileSync(f,'utf8'),f);"
        f"process.stdout.write(JSON.stringify(vm.runInThisContext({json.dumps('(' + expression + ')')})))"
    )
    done = subprocess.run([NODE, "-e", program], capture_output=True, text=True, encoding="utf-8", timeout=30, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


@needs_node
def test_markdown_subset_is_parsed_and_html_stays_text() -> None:
    source = "# Plan\n\nUse **bold** and `code`.\nNext <img src=x onerror=alert(1)> line\n\n- one\n  - two\n3. three\n\n```py\nprint('**x**')\n```\ntail"
    blocks = run_js(f"parseMarkdown({json.dumps(source)})")
    assert [b["type"] for b in blocks] == ["heading", "text", "list", "code", "text"]
    assert blocks[0] == {"type": "heading", "level": 1, "text": "Plan"}
    assert "<img src=x onerror=alert(1)>" in blocks[1]["text"]
    assert [(i["depth"], i["ordered"], i["text"]) for i in blocks[2]["items"]] == [(0, False, "one"), (1, False, "two"), (0, True, "three")]
    assert blocks[2]["items"][2]["number"] == 3
    assert blocks[3] == {"type": "code", "lang": "py", "text": "print('**x**')"}
    assert run_js(f"parseInline({json.dumps('a **b `c`** `**d**` *e*')})") == [
        ["text", "a "], ["bold", [["text", "b "], ["code", "c"]]], ["text", " "], ["code", "**d**"], ["text", " *e*"]]


@needs_node
def test_markdown_accepts_unfinished_and_odd_input() -> None:
    assert run_js("parseMarkdown('```js\\nlet a')") == [{"type": "code", "lang": "js", "text": "let a"}]  # still streaming
    assert run_js("parseMarkdown('')") == []
    assert run_js("parseMarkdown('**open')") == [{"type": "text", "text": "**open"}]
    assert run_js("parseMarkdown('````\\n```\\n````')")[0]["text"] == "```"
    assert run_js("parseMarkdown('x\\r\\n\\r\\ny').length") == 2


@needs_node
def test_chat_stream_is_split_on_lines_not_on_chunks() -> None:
    chunks = ['data: {"choices":[{"delta":{"con', 'tent":"hi"}}]}\r\n\r\n: ping\ndata: [DO', "NE]\n", "data: broken\n"]
    code = f"(() => {{ const r = sseReader(); return {json.dumps(chunks)}.map((c) => r(c)); }})()"
    assert run_js(code) == [[], [{"choices": [{"delta": {"content": "hi"}}]}], [], []]


@needs_node
def test_chat_shows_only_numbers_that_the_engine_reported() -> None:
    assert run_js("statsText({predicted_per_second: 48.123, predicted_n: 212}, {completion_tokens: 212})") == "48.1 tok/s, 212 tokens"
    assert run_js("statsText(null, {completion_tokens: 9})") == "9 tokens"
    assert run_js("statsText(null, {completion_tokens: 1})") == "1 token"
    assert run_js("statsText(null, null)") == ""
    assert run_js("statsText({predicted_per_second: 1000000, predicted_n: 1}, null)") == "1 token"  # one token has no rate


@needs_node
def test_chat_failure_text_names_the_command() -> None:
    down = run_js("failureText(503, {error: {type: 'apex_backend_unreachable', message: 'No inference backend reachable'}})")
    assert down["command"] == "apex serve --mode fast --run" and "No engine runs" in down["text"]
    loading = run_js("failureText(503, {error: {type: 'unavailable_error', message: 'Loading model'}})")
    assert loading["command"] is None and "loads the model" in loading["text"]
    signed_out = run_js("failureText(401, {error: {type: 'authentication_error', message: 'Missing or wrong key.'}})")
    assert "session ended" in signed_out["text"] and "auth login-link" in signed_out["text"] and signed_out["command"] is None
    refused = run_js("failureText(403, {error: {type: 'apex_policy_denied', message: 'draft: default-deny'}})")
    assert "draft: default-deny" in refused["text"] and "governance policy-add" in refused["text"] and "anonymous" in refused["text"]
    assert "context is full" in run_js("failureText(400, {error: {message: 'context is full'}})")["text"]
    assert "HTTP 500" in run_js("failureText(500, null)")["text"]


@needs_node
def test_swarm_polls_only_while_it_runs_and_the_tab_is_visible() -> None:
    states = ("idle", "planning", "working", "reviewing", "done", "failed", "stopped", "constructor")
    assert [s for s in states if run_js(f"shouldPoll('{s}', false)")] == ["planning", "working", "reviewing"]
    assert not any(run_js(f"shouldPoll('{s}', true)") for s in ("planning", "working", "reviewing"))
    assert run_js("[9, 75.4, 3700].map(elapsed)") == ["0:09", "1:15", "1:01:40"]


@needs_node
def test_swarm_diff_lines_are_classified() -> None:
    diff = "--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-old\n+new\n same\n--- a/y.py\n+++ /dev/null"
    assert run_js(f"diffLines({json.dumps(diff)}).map((l) => l.kind)") == ["file", "file", "hunk", "del", "add", "", "file", "file"]
    assert run_js(f"diffFileCount({json.dumps(diff)})") == 2
    # a removed line that starts with two dashes is not a file header
    tricky = "--- a/q.sql\n+++ b/q.sql\n@@ -1,2 +1,2 @@\n--- note\n+++ note\n same"
    assert run_js(f"diffLines({json.dumps(tricky)}).map((l) => l.kind)") == ["file", "file", "hunk", "del", "add", ""]
    assert run_js(f"diffFileCount({json.dumps(tricky)})") == 1


# --- chat ---------------------------------------------------------------------------------------


def test_navigation_starts_with_chat_then_swarm(client: TestClient) -> None:
    assert [item[:2] for item in ui_pages.NAV[:2]] == [("Chat", "/ui/chat"), ("Swarm", "/ui/swarm")]
    markup = page(client, "/ui/chat")
    assert 'popovertarget="nav"' in markup and '<nav id="nav" popover' in markup and "Menu" in markup


def test_chat_page_contract(client: TestClient) -> None:
    markup = page(client, "/ui/chat")
    for hook in ("chat", "chat-log", "chat-form", "chat-input", "chat-send", "chat-stop", "chat-new", "chat-clear", "chat-saved", "chat-status"):
        assert f'id="{hook}"' in markup, hook
    assert '<label for="chat-input"' in markup and 'data-endpoint="/v1/chat/completions"' in markup
    assert "/ui/static/chat.js" in markup and "/ui/static/markdown.js" in markup and "/ui/static/swarm.js" not in markup
    assert "/ui/static/chat.js" not in page(client, "/ui/")
    js = client.get("/ui/static/chat.js").text
    assert "stream: true" in js and "reasoning_content" in js and "AbortController" in js and "localStorage" in js
    assert "sessionStorage" not in js and "document.cookie" not in js


def test_chat_endpoint_answers_503_when_no_engine_runs(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "BACKEND_URL", "http://127.0.0.1:9")
    reply = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "stream": True})
    assert reply.status_code == 503 and reply.json()["error"]["type"] == "apex_backend_unreachable"


@needs_node
def test_error_objects_become_words_for_every_page() -> None:
    def reply(status: int, body: str) -> str:
        return run_js(f"errorWords({status}, {body}).error")

    assert reply(400, "{error: 'no such folder'}") == "no such folder"
    assert reply(403, "{error: {type: 'permission_error', message: 'not from this page'}}") == "not from this page"
    assert "auth login-link" in reply(401, "{error: {type: 'authentication_error', message: 'wrong key'}}")


# --- swarm --------------------------------------------------------------------------------------


def test_swarm_page_contract(client: TestClient) -> None:
    markup = page(client, "/ui/swarm")
    for hook in ("swarm", "swarm-form", "swarm-goal", "swarm-folder", "swarm-check", "swarm-check-help", "swarm-planner-mode", "swarm-worker-mode", "swarm-start", "swarm-stop", "swarm-planner", "swarm-lanes", "swarm-tasks",
                 "swarm-log", "swarm-report", "swarm-diff", "swarm-apply", "swarm-notice", "swarm-status"):
        assert f'id="{hook}"' in markup, hook
    for field in ("goal", "folder", "check", "planner-mode", "worker-mode"):
        assert f'<label for="swarm-{field}"' in markup, field
    assert "runs on this computer" in markup and 'aria-describedby="swarm-check-help"' in markup
    assert markup.count('<option value="fast" selected>') == 2
    assert 'data-endpoint="/ui/api/swarm"' in markup and "/ui/static/swarm.js" in markup and "/ui/static/chat.js" not in markup
    js = client.get("/ui/static/swarm.js").text
    for path in ("/start", "/stop", "/apply", "/check"):
        assert f'"{path}"' in js
    assert "POLL_MS = 1500" in js and "404" in js and "Confirm apply" in js


@needs_node
def test_swarm_apply_is_offered_only_for_a_finished_unapplied_diff() -> None:
    def offered(**state) -> bool:
        return run_js(f"canApply({json.dumps(state)})")

    assert offered(state="done", diff="+x", applied=False) and offered(state="failed", diff="+x", applied=False)
    assert not offered(state="done", diff="+x", applied=True) and not offered(state="done", diff=None) and not offered(state="done", diff="")
    assert not offered(state="reviewing", diff="+x") and not offered(state="stopped", diff="+x")
    doubts = run_js("applyDoubts({state: 'failed', check: 'pytest -q', check_ok: false})")
    assert len(doubts) == 2 and "pytest -q" in doubts[1]
    assert run_js("applyDoubts({state: 'done', check: 'pytest -q', check_ok: true})") == []
    assert "No check command" in run_js("applyDoubts({state: 'done', check: '', check_ok: null})")[0]


@needs_node
def test_swarm_never_mixes_the_planner_and_the_team_speed() -> None:
    assert run_js("speedLabel('planning')") == "Planner speed, one stream" == run_js("speedLabel('reviewing')")
    assert run_js("speedLabel('working')") == "Swarm aggregate" == run_js("speedLabel('done')")


def test_swarm_api_serves_the_fields_that_the_page_reads(client: TestClient) -> None:
    state = client.get("/ui/api/swarm").json()
    assert {"state", "goal", "folder", "check", "phase_model", "elapsed_s", "tok_s", "tasks", "log", "report", "diff"} <= set(state)
    assert client.post("/ui/api/swarm/check", json={"folder": "."}).status_code == 403  # the page sends the browser header
