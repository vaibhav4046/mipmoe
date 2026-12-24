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


# -- what a person does on the page: the real scripts in node, with a small stand-in for the browser --------------------

DOM = r"""
const vm = require("vm"), fs = require("fs");
const flush = async () => { for (let i = 0; i < 50; i++) await new Promise((r) => setImmediate(r)); };
const made = new Map(), timers = [], media = [];
class El {
  constructor(tag) { Object.assign(this, { tagName: String(tag).toUpperCase(), children: [], attrs: {}, dataset: {}, on: {}, value: "", text: "", hidden: false, checked: false, off: false, style: {}, inert: false }); const names = new Set();
    this.classList = { add: (n) => names.add(n), remove: (n) => names.delete(n), contains: (n) => names.has(n), toggle: (n, f) => { (f === undefined ? !names.has(n) : f) ? names.add(n) : names.delete(n); } }; }
  get disabled() { return this.off; }
  set disabled(v) { this.off = v; if (v && document.activeElement === this) document.activeElement = document.body; }      // a browser drops the focus
  get textContent() { return this.text + this.children.map((c) => (typeof c === "string" ? c : c.textContent)).join(""); }
  set textContent(v) { this.text = String(v ?? ""); this.children = []; }
  addEventListener(k, f) { (this.on[k] = this.on[k] || []).push(f); }
  dispatchEvent(e) { (this.on[e.type] || []).forEach((f) => f(e)); return !e.defaultPrevented; }
  fire(type, extra) { const e = { type, target: this, preventDefault() { this.defaultPrevented = true; }, ...extra }; return Promise.all((this.on[type] || []).map((f) => f(e))); }
  setAttribute(k, v) { this.attrs[k] = String(v); } getAttribute(k) { return this.attrs[k] ?? null; } removeAttribute(k) { delete this.attrs[k]; }
  append(...k) { this.children.push(...k); } prepend(...k) { this.children.unshift(...k); } before() {} after() {}
  replaceChildren(...k) { if (this.all().includes(document.activeElement)) document.activeElement = document.body; this.text = ""; this.children = k; }
  all() { return this.children.filter((c) => c instanceof El).flatMap((c) => [c, ...c.all()]); }
  querySelectorAll(q) { const tags = q.split(",").map((t) => t.trim().toUpperCase()); return this.all().filter((c) => tags.includes(c.tagName)); }
  querySelector(q) { this.kept = this.kept || {}; return this.kept[q] || (this.kept[q] = new El("div")); }
  click() { this.fire("click"); }
  focus() { document.activeElement = this; } contains(n) { return n === this || this.all().includes(n); } matches() { return false; } closest() { return null; }
  get isConnected() { return true; } get lastElementChild() { return this.children[this.children.length - 1] || null; }
}
const byid = (id) => { if (!made.has(id)) made.set(id, new El("div")); return made.get(id); };
const document = Object.assign(new El("#document"), { getElementById: byid, createElement: (t) => new El(t), createElementNS: (_, t) => new El(t), createTextNode: (t) => String(t),
  createDocumentFragment: () => new El("fragment"), querySelector: () => null, querySelectorAll: () => [], hidden: false });
document.body = new El("body"); document.documentElement = new El("html"); document.activeElement = document.body;
const window = Object.assign(new El("window"), { innerWidth: 1200, innerHeight: 800, scrollY: 0, scrollTo() {},
  matchMedia: (q) => { const m = Object.assign(new El("media"), { media: q, matches: false }); media.push(m); return m; } });
const store = {};
Object.assign(globalThis, { document, window, El, byid, flush, media, location: { search: "", pathname: "/app/x", reload() {} }, history: { replaceState() {} },
  localStorage: { getItem: (k) => store[k] ?? null, setItem: (k, v) => { store[k] = String(v); } }, MutationObserver: class { observe() {} },
  CustomEvent: class { constructor(type, init) { Object.assign(this, { type }, init); } preventDefault() { if (this.cancelable) this.defaultPrevented = true; } },
  setTimeout: (f, ms) => timers.push({ f, ms }), clearTimeout: (id) => { if (timers[id - 1]) timers[id - 1].f = null; }, setInterval() {}, addEventListener() {} });
globalThis.tick = async () => { for (const t of timers.splice(0)) if (t.f) t.f(); await flush(); };
globalThis.server = (answer) => { globalThis.fetch = async (url, init) => { const found = await answer(String(url), init && init.body && JSON.parse(init.body));
  if (!found) throw new TypeError("down"); return { status: found.status || 200, json: async () => found.body ?? found }; }; };
"""


def run_page(scripts, program):
    """Load the scripts as the page does, run ``program`` and give back what it printed."""
    load = "".join(f'vm.runInThisContext(fs.readFileSync({str(STATIC / name)!r}, "utf8"));\n' for name in scripts)
    source = f"{DOM}{load}(async () => {{ {program} }})().catch((e) => {{ console.error(e); process.exit(1); }});"
    out = subprocess.run([shutil.which("node"), "-"], input=source, capture_output=True, text=True, encoding="utf-8", timeout=30, check=False)
    assert out.returncode == 0, out.stderr
    return out.stdout.split()


node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def test_the_quick_switch_cannot_be_taken_for_send(client):
    page = client.get("/app/chat").text
    icons = {name: re.search(rf'id="chat-{name}"[^>]*>\s*<svg[^>]*><use href="#i-([\w-]+)"', page)[1] for name in ("quick", "send")}
    assert icons["quick"] != icons["send"]
    assert re.search(r"#chat-quick span[^{]*\{ font-size: 0", CSS), "on a phone its word goes too, or Send drops to its own row"


@node
def test_a_wider_window_does_not_leave_the_page_dead():
    out = run_page(("control.js", "app.js"), """
    window.innerWidth = 375; initSide(); await byid("side-open").fire("click"); const held = byid("main").inert;
    window.innerWidth = 1024; for (const m of media) await m.fire("change");
    console.log(held, byid("main").inert);""")
    assert out == ["true", "false"]


@node
def test_a_memory_switch_that_was_not_saved_goes_back():
    out = run_page(("control.js", "app.js", "hub.js"), """
    server(async (url, body) => (body ? null : { on: true, entries: [], text: "" })); initMemory(); await flush();
    const box = byid("memory-on"); box.checked = false; await box.fire("change"); await flush(); console.log(box.checked);""")
    assert out == ["true"]


@node
def test_a_late_reply_does_not_replace_what_is_newer():
    out = run_page(("control.js", "app.js", "hub.js"), """
    let release; const row = (text) => ({ id: text, text, scope: "user" });
    server(async (url) => { if (url.includes("instructions")) await new Promise((r) => { release = r; }), 0; if (url.includes("instructions")) return { text: "saved" };
      if (url.endsWith("q=a")) await new Promise((r) => setImmediate(() => setImmediate(() => setImmediate(r))));
      return { on: true, entries: [row(url.endsWith("q=a") ? "old" : url.endsWith("q=ab") ? "new" : "all")] }; });
    initMemory(); await flush(); byid("instructions-text").value = "typed"; release(); await flush();
    const find = byid("memory-find"); find.value = "a"; await find.fire("input"); const first = tick(); find.value = "ab"; await find.fire("input"); await tick(); await first; await flush();
    console.log(byid("memory").textContent.includes("new"), byid("memory").textContent.includes("old"), byid("instructions-text").value);""")
    assert out == ["true", "false", "typed"]


@node
def test_the_phone_list_stays_still_while_a_code_shows():
    out = run_page(("control.js", "app.js", "hub.js"), """
    server(async () => ({ on: true, problems: [], devices: [{ id: "1", name: "p", added: "2026-01-01" }], pairing: { qr_svg: "<svg/>", expires_s: 100 } }));
    initPhone(); await flush(); const first = byid("devices").children[0]; await tick(); console.log(byid("devices").children[0] === first);""")
    assert out == ["true"]


@node
def test_the_no_answer_message_goes_when_apex_answers_again():
    out = run_page(("control.js", "markdown.js", "chat.js"), """
    let up = true; const root = byid("chat"); root.dataset = { agent: "/a", kind: "chat" };
    server(async () => (up ? { chat: "1", state: "idle", events: [], next: 0, kind: "chat", todos: [], partial: "", thinking: "", mode: "default", chats: [] } : null));
    initAgent(root); await flush(); up = false; await tick(); const down = byid("chat-status").textContent.includes("does not answer");
    up = true; await tick(); console.log(down, byid("chat-status").textContent.includes("does not answer"));""")
    assert out == ["true", "false"]


@node
def test_text_typed_while_a_message_is_on_its_way_stays():
    out = run_page(("control.js", "markdown.js", "chat.js"), """
    let release; const root = byid("chat"); root.dataset = { agent: "/a", kind: "chat" };
    server(async (url) => { if (url.endsWith("/send")) await new Promise((r) => { release = r; }); return { chat: "1", state: "idle", events: [], next: 0, kind: "chat", todos: [], partial: "", thinking: "", chats: [] }; });
    initAgent(root); await flush(); const box = byid("chat-input"); box.value = "one"; await byid("chat-form").fire("submit"); await flush();
    box.value = "one two"; release(); await flush(); console.log(box.value);""")
    assert out == ["two"]


@node
def test_a_button_at_work_keeps_the_keyboard_focus_and_runs_once():
    out = run_page(("control.js", "app.js"), """
    let release, runs = 0, paused = false;
    server(async (url, body) => { if (body) { runs++; await new Promise((r) => { release = r; }); paused = true; return { ok: true }; }
      return { tasks: [{ id: "1", title: "t", prompt: "p", paused }] }; });
    const form = byid("schedule-form"); form.every = new El("select"); initSchedule(); await flush();
    const list = byid("schedule"); const find = (word) => list.all().find((n) => n.tagName === "BUTTON" && n.textContent === word);
    const pause = find("Pause"); pause.focus(); pause.fire("click"); pause.fire("click"); await flush(); release(); await flush();
    console.log(runs, document.activeElement === find("Resume"));""")
    assert out == ["1", "true"]


@node
def test_nothing_is_claimed_when_apex_does_not_answer():
    out = run_page(("control.js", "app.js"), """
    server(async () => null); byid("sealed").textContent = "Looking."; initSettings(); initModels(); await flush();
    console.log(byid("sealed").textContent.includes("not encrypted"), byid("machine").textContent.includes("does not answer"));""")
    assert out == ["false", "true"]


@node
def test_after_a_confirmed_action_the_button_asks_again():
    """An action that fails leaves the button on the page: one more press must not run it without the question."""
    out = run_page(("control.js", "app.js"), """
    let runs = 0, now = 1000; Date.now = () => now;
    const bin = sure("Delete", "trash", "Sure?", async () => { runs++; }); bin.focus();
    await bin.fire("click"); now += 500; await bin.fire("click"); now += 500; await bin.fire("click"); console.log(runs, bin.textContent);""")
    assert out == ["1", "Sure?"]


@node
def test_enter_twice_starts_one_swarm_and_new_text_stays():
    out = run_page(("control.js", "app.js"), """
    let starts = 0, release;
    server(async (url) => { if (url.endsWith("/start")) { starts++; await new Promise((r) => { release = r; }); return { ok: true }; } return { state: "idle" }; });
    initSwarmButton(); const chat = byid("chat"), box = byid("chat-input"); byid("swarm-toggle").setAttribute("aria-pressed", "true");
    const send = () => chat.fire("apex:send", { detail: { text: "job", files: [] } });
    box.value = "job"; send(); send(); await flush(); box.value = "the next job"; release(); await flush(); console.log(starts, box.value.replace(/ /g, "_"));""")
    assert out == ["1", "the_next_job"]
