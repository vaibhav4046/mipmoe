"""The app frame: every page, the themes, and what the page promises."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apex_harness import auth
from apex_harness.server import app as api
from apex_harness.server import shell

STATIC = Path(shell.__file__).parent / "ui_static"
CSS = (STATIC / "app.css").read_text("utf-8")
SURFACES, TEXTS = ("bg", "side", "panel", "raise"), ("text", "text-2", "text-3", "accent-text", "good", "warn", "bad")


@pytest.fixture
def client(tmp_path, monkeypatch):
    for name in ("APEX_HOME", "HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.setenv("APEX_WORKSPACE", str(tmp_path))
    return TestClient(api.app, base_url="http://127.0.0.1", follow_redirects=False)


@pytest.mark.parametrize("view", sorted(shell.VIEWS))
def test_each_page_has_the_sidebar_and_loads_only_its_own_files(client, view):
    page = client.get(f"/app/{view}")
    assert page.status_code == 200 and page.headers["x-frame-options"] == "DENY"
    assert "default-src 'none'" in page.text and "style=" not in page.text and not re.search(r'(?:src|href)="https?:', page.text)
    for link in ("/app/chat", "/app/code", "/app/scheduled", "/app/models", "/app/settings"):
        assert f'href="{link}"' in page.text
    for name in re.findall(r'/ui/static/([\w.]+)', page.text):
        assert client.get(f"/ui/static/{name}").status_code == 200, name
    assert set(re.findall(r'href="#i-([\w-]+)"', page.text)) <= set(re.findall(r'<symbol id="i-([\w-]+)"', page.text))


def test_an_unknown_page_is_not_found_and_the_key_is_asked_for(client, monkeypatch):
    assert client.get("/app/nothing").status_code == 404
    monkeypatch.delenv("APEX_AUTH", raising=False)
    auth._failures["token"].clear()
    assert client.get("/app/code").status_code == 401


@pytest.mark.parametrize(("ready", "goal"), [(True, "/app/code"), (False, "/app/setup")])
def test_the_first_page_depends_on_what_is_missing(client, monkeypatch, ready, goal):
    monkeypatch.setattr(shell, "_ready", lambda: ready)
    assert client.get("/app").headers["location"] == goal


def test_without_a_folder_code_says_how_to_choose_one(client, monkeypatch):
    monkeypatch.setattr(shell, "workspace", lambda: None)
    page = client.get("/app/code").text
    assert "Choose a folder first" in page and 'id="chat-input"' not in page


def _light(colour: str) -> float:
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in parts)
    return .2126 * r + .7152 * g + .0722 * b


def _contrast(a: str, b: str) -> float:
    high, low = sorted((_light(a), _light(b)), reverse=True)
    return (high + .05) / (low + .05)


@pytest.mark.parametrize("theme", [key for key, _ in shell.THEMES if key != "system"])
def test_every_theme_is_readable(theme):
    block = re.search(rf'\[data-theme="{theme}"\][^{{]*\{{([^}}]*)\}}', CSS)
    colours = dict(re.findall(r"--([\w-]+): (#[0-9A-Fa-f]{6})", block[1]))
    low = [(t, s) for t in TEXTS for s in SURFACES if _contrast(colours[t], colours[s]) < 4.5]
    assert not low and _contrast(colours["on-accent"], colours["accent"]) >= 4.5


def test_the_page_never_writes_html_and_reads_no_remote_address():
    script = (STATIC / "app.js").read_text("utf-8") + (STATIC / "theme.js").read_text("utf-8")
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(|https?://", script)
    assert "prefers-reduced-motion" in CSS and not re.search(r"@import|url\(", CSS)


def test_each_page_has_the_parts_that_its_script_looks_for(client):
    """A script that does not find its page stops without an error, and the page stays empty."""
    script = (Path(shell.__file__).parent / "ui_static" / "hub.js").read_text("utf-8")
    pages = "".join(client.get(f"/app/{view}").text for view in ("library", "memory", "phone"))
    wanted = set(re.findall(r'(?:field|say)\("([\w-]+)"', script)) | set(re.findall(r'call\("([\w-]+)"', script))
    made = set(re.findall(r'id: "([\w-]+)"', script))      # parts that the script itself creates, such as the line in a dialog
    assert not {name for name in wanted - made if f'id="{name}"' not in pages}


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_a_double_click_does_not_confirm():
    source = (STATIC / "app.js").read_text("utf-8")
    start, end = source.index("const button = "), source.index("/* ---------- pure parts")
    program = """
    const el=()=>{const on={};return {dataset:{},disabled:false,addEventListener:(k,f)=>{(on[k]=on[k]||[]).push(f);},fire:(k)=>(on[k]||[]).forEach((f)=>f()),replaceChildren(){},setAttribute(){},removeAttribute(){}};};
    const labelled=()=>null;let now=1000;Date.now=()=>now;let done=0;
    """ + source[start:end] + """
    const node=sure("Delete","trash","Sure?",()=>{done++;});
    node.fire("click");now+=80;node.fire("click");const fast=done;now+=500;node.fire("click");const slow=done;
    node.fire("blur");node.fire("click");console.log(fast,slow,done);
    """
    out = subprocess.run([shutil.which("node"), "-"], input=program, capture_output=True, text=True, timeout=30, check=False)
    assert out.stdout.split() == ["0", "1", "1"], out.stderr
