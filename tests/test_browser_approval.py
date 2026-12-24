"""The browser may not open Apex's own pages, and only a person approves downloads and sensitive clicks."""
from __future__ import annotations

import http.server
import json
import sys
import textwrap
import threading

import pytest

from apex_harness.agent import McpStdioClient, PermissionEngine, ToolError, ToolRegistry, attach_mcp_tools
from apex_harness.agent.entry import human_approval
from apex_harness.browser import BrowserTool, Element, FakeDriver, FakePage, safety
from apex_harness.browser import mcp as browser_mcp
from apex_harness.browser.safety import SafetyRefusal, check_url, normalise_allowed
from apex_harness.browser.tool import serves_apex
from apex_harness.governance import PolicyStore, ProvenanceLog
from tests.conftest import real_browser

SITE = "http://localhost:3000/"
CENTER = "http://127.0.0.1:9999/ui/"


def make_tool(tmp_path, driver, **kw):
    kw.setdefault("probe", lambda origin: origin.endswith(":9999"))
    return BrowserTool(driver, store=PolicyStore(tmp_path / "g"), log=ProvenanceLog(tmp_path / "g" / "p.jsonl"), work_dir=tmp_path / "b", **kw)


# -- Apex's own ports ------------------------------------------------------------

@pytest.mark.parametrize("port", [8080, 8081, 8088, 8765])
@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]", "LOCALHOST", "x.localhost"])
def test_own_ports_are_refused_on_every_loopback_name(host, port):
    with pytest.raises(SafetyRefusal, match="Apex"):
        check_url(f"http://{host}:{port}/ui/")


@pytest.mark.parametrize("entry", ["http://127.0.0.2:8088", "http://0.0.0.0:8088", "http://[::ffff:127.0.0.1]:8088"])
def test_an_allowlisted_alias_of_this_machine_does_not_open_the_control_center(entry):
    with pytest.raises(SafetyRefusal, match="Apex"):
        check_url(entry + "/", normalise_allowed([entry]))


def test_a_public_site_on_the_same_port_is_not_ours(monkeypatch):
    monkeypatch.setattr(safety, "_addresses", lambda host: {"93.184.216.34"})
    assert check_url("http://example.com:8080/", normalise_allowed(["http://example.com:8080"]))
    monkeypatch.setattr(safety, "_addresses", lambda host: {"127.0.0.1"})
    with pytest.raises(SafetyRefusal, match="Apex"):
        check_url("http://example.com:8080/", normalise_allowed(["http://example.com:8080"]))


@pytest.mark.parametrize("url", ["http://2130706433:8088/", "http://0x7f000001:8088/", "http://127.1:8088/", "http://localhost.:8088/",
                                 "http://localhost:3000\\@127.0.0.1:8088/", "http:/127.0.0.1:8088/", "http:127.0.0.1:8088"])
def test_odd_spellings_are_refused(url):
    with pytest.raises(SafetyRefusal):
        check_url(url)


def test_configured_port_and_unknown_port_with_the_control_center(tmp_path):
    driver = FakeDriver()
    tool = make_tool(tmp_path, driver, blocked_ports=[7777])
    assert "Apex" in tool.navigate("http://localhost:7777/ui/")["reason"]
    assert "Apex" in tool.navigate(CENTER)["reason"]           # found by asking the server what it is
    assert "Apex" in tool.tabs("new", url=CENTER)["reason"]
    assert driver.calls == []
    assert tool.navigate(SITE)["ok"]


def test_probe_recognises_the_real_app_and_fails_closed(monkeypatch):
    import httpx

    from apex_harness.server.app import app
    title = app.title
    seen = []

    def reply(request):
        seen.append(str(request.url))
        if request.url.port == 3000:
            return httpx.Response(200, text="<html>index</html>")
        if request.url.port == 3001:
            raise httpx.ReadTimeout("slow", request=request)
        if request.url.port == 3002:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"info": {"title": title}})

    transport = httpx.MockTransport(reply)
    assert serves_apex("http://localhost:9999", transport) is True
    assert serves_apex("http://localhost:3000", transport) is False
    assert serves_apex("http://localhost:3002", transport) is False
    assert {"http://127.0.0.1:3000/openapi.json", "http://[::1]:3000/openapi.json"} <= set(seen)     # both families
    with pytest.raises(SafetyRefusal, match="cannot tell"):
        serves_apex("http://localhost:3001", transport)


def test_redirect_click_and_late_navigation_to_the_control_center(tmp_path):
    driver = FakeDriver(pages={
        SITE: FakePage(SITE, "Site", "hello", (Element("e1", "link", "Details"),), click_to={"e1": CENTER}),
        SITE + "r": FakePage(SITE + "r", redirect_to=CENTER),
        CENTER: FakePage(CENTER, "Control Center", "secret", (Element("a", "button", "Open"),)),
    })
    tool = make_tool(tmp_path, driver)
    assert "Apex" in tool.navigate(SITE + "r")["reason"] and driver.url() == "about:blank"
    assert tool.navigate(SITE)["ok"]
    assert "Apex" in tool.click("e1")["reason"] and driver.url() == "about:blank"
    for action in (tool.read, tool.snapshot, tool.screenshot, lambda: tool.find("open"), lambda: tool.click("a"), lambda: tool.type_text("a", "x")):
        driver._tab()["url"] = CENTER         # the page moved itself after the last call returned
        calls = len(driver.calls)
        result = action()
        assert result["refused"] and "secret" not in json.dumps(result)
        assert driver.calls[calls:] == [("goto", "about:blank")]


# -- approval ------------------------------------------------------------------------

SENSITIVE = [Element("s", "button", name) for name in (
    "Send", "Submit", "Delete", "Remove item", "Buy", "Approve", "Publish", "Confirm", "Unsubscribe", "Sign up", "SEND", "Del\u00adete", "\uff24elete",
    "")] + [
    Element("s", "button", "Next", submits=True), Element("s", "button", "Details", text="Delete account"),
    Element("s", "link", "Details", href="http://localhost:3000/items/4/delete"), Element("s", "link", "More", href="/item?action=removeItem"),
    Element("s", "h3", "Go", submits=True), Element("s", "link", "Buy now")]


@pytest.mark.parametrize("element", SENSITIVE, ids=lambda e: f"{e.role}-{e.name!a}-{e.text}{e.href[-8:]}")
def test_sensitive_clicks_need_a_person(tmp_path, element):
    driver = FakeDriver(pages={SITE: FakePage(SITE, elements=(element,))})
    asked = []
    for approver, clicks in ((None, 0), (lambda *a: asked.append(a) or False, 0), (lambda *a: True, 1)):
        tool = make_tool(tmp_path, driver, approver=approver)
        tool.navigate(SITE)
        result = tool.click("s")
        assert result["ok"] is bool(clicks), result
        assert driver.calls.count(("click", "s")) == clicks
    assert len(asked) == 1 and SITE in json.dumps(asked)


@pytest.mark.parametrize("name", ["Save draft", "Next page", "Docs", "Search", "Settings"])
def test_ordinary_clicks_do_not_ask(tmp_path, name):
    tool = make_tool(tmp_path, FakeDriver(pages={SITE: FakePage(SITE, elements=(Element("s", "button", name),))}))
    tool.navigate(SITE)
    assert tool.click("s")["ok"]


def test_a_control_that_changes_during_approval_is_not_clicked(tmp_path):
    driver = FakeDriver(pages={SITE: FakePage(SITE, elements=(Element("s", "button", "Send test"),))})

    def approve(*_):
        driver.pages[SITE] = FakePage(SITE, elements=(Element("s", "button", "Send all"),))
        return True

    tool = make_tool(tmp_path, driver, approver=approve)
    tool.navigate(SITE)
    assert "changed" in tool.click("s")["reason"] and ("click", "s") not in driver.calls


def test_payment_stays_refused_even_with_approval(tmp_path):
    tool = make_tool(tmp_path, FakeDriver(pages={SITE: FakePage(SITE, elements=(Element("s", "button", "Pay now"),))}), approver=lambda *a: True)
    tool.navigate(SITE)
    assert tool.click("s")["refused"]


def test_model_cannot_pass_approved(tmp_path):
    driver = FakeDriver()
    tool = make_tool(tmp_path, driver, downloads_enabled=True)
    for args in ({"url": SITE + "f"}, {"url": SITE + "f", "approved": True}, {"url": SITE + "f", "approver": "me"}):
        assert browser_mcp.call_tool(tool, "browser_download", args)["isError"]
    assert driver.calls == []
    assert "approved" not in json.dumps(browser_mcp.tool_specs())
    tool.approver = lambda *a: True
    assert tool.download(SITE + "f")["ok"] and tool.download(CENTER)["refused"]


# -- the harness is the one that approves -----------------------------------------------

SERVER = textwrap.dedent('''
    import sys
    from pathlib import Path
    from apex_harness.browser import BrowserTool, Element, FakeDriver, FakePage
    from apex_harness.browser.mcp import serve_stdio
    from apex_harness.governance import PolicyStore, ProvenanceLog
    root = Path(sys.argv[1])
    site = "http://localhost:3000/"
    driver = FakeDriver(pages={site: FakePage(site, "S", "t", (Element("ok", "link", "Docs"), Element("del", "button", "Delete")))})
    tool = BrowserTool(driver, store=PolicyStore(root), log=ProvenanceLog(root / "p.jsonl"), work_dir=root, downloads_enabled=True, probe=lambda o: False)
    serve_stdio(tool, sys.stdin, sys.stdout)
''')


def _session(tmp_path, engine, elicit=True):
    script = tmp_path / "server.py"
    script.write_text(SERVER, encoding="utf-8")
    from pathlib import Path

    import apex_harness
    env = {**__import__("os").environ, "PYTHONPATH": str(Path(apex_harness.__file__).parents[1])}
    client = McpStdioClient([sys.executable, str(script), str(tmp_path / "gov")], env=env, on_elicit=human_approval(engine) if elicit else None).start()
    registry = ToolRegistry(tmp_path, engine)
    attach_mcp_tools(registry, "browser", client, ["browser_navigate"])
    registry.call("mcp__browser__browser_navigate", {"url": SITE})
    return client, registry


@pytest.mark.parametrize("mode, approver, elicit, works", [
    ("default", None, True, False),                 # nobody to ask
    ("dontAsk", lambda r: True, True, False),       # headless mode never asks
    ("acceptEdits", lambda r: False, True, False),  # the person said no
    ("default", lambda r: True, False, False),      # a client that cannot ask
    ("default", lambda r: True, True, True),
])
def test_allow_rule_does_not_approve_a_sensitive_click(tmp_path, mode, approver, elicit, works):
    asked = []
    engine = PermissionEngine(mode, allow=("mcp__browser__*", "*", "browser"), approver=approver and (lambda r: asked.append(r) or approver(r)))
    client, registry = _session(tmp_path, engine, elicit)
    try:
        assert '"ok": true' in registry.call("mcp__browser__browser_click", {"ref": "ok"})     # the allow rule covers an ordinary click
        assert asked == []
        for name, args in (("click", {"ref": "del"}), ("download", {"url": SITE + "f.zip"})):
            if works:
                assert '"ok": true' in registry.call(f"mcp__browser__browser_{name}", args)
            else:
                with pytest.raises(ToolError, match="human approval"):
                    registry.call(f"mcp__browser__browser_{name}", args)
        assert '"ok": true' in registry.call("mcp__browser__browser_click", {"ref": "ok"})     # the session still works
        if works:
            assert len(asked) == 2 and "Delete" in json.dumps(asked[0].arguments) and asked[0].kind == "destructive"
        else:
            assert len(engine.denials) == (2 if elicit else 0)
    finally:
        client.close()


def test_other_mcp_servers_cannot_ask_for_approval(tmp_path):
    client = McpStdioClient(["x"])
    assert client.on_elicit is None


# -- real Chromium ------------------------------------------------------------------------

@pytest.fixture
def two_servers():
    """A site that redirects, and a stand-in for a Control Center on a port nobody configured."""
    hits = []

    class Center(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            body = b'{"info": {"title": "Apex API Server"}}' if self.path == "/openapi.json" else b"<h1>Control Center</h1><button>Go</button>"
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)
        do_POST = do_GET

        def log_message(self, *a):
            pass

    center = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Center)

    class Site(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            target = {"/hop1": "/hop2", "/hop2": f"http://127.0.0.1:{center.server_port}/ui/", "/fine": "/fine2", "/fine2": "/end"}.get(self.path)
            self.send_response(307 if target else (404 if self.path == "/openapi.json" else 200))
            if target:
                self.send_header("Location", target)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"" if target else b"<h1>Site " + self.path.encode() + b'</h1><a href="/hop1">Details</a><iframe src="/hop1"></iframe>'
                             b'<form method="post" action="/hop2"><button>Next</button></form><button aria-label="Info">Delete</button>')
        do_POST = do_GET

        def log_message(self, *a):
            pass

    site = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
    for httpd in (center, site):
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{site.server_port}/", f"http://127.0.0.1:{center.server_port}/ui/", hits
    for httpd in (center, site):
        httpd.shutdown()


@pytest.mark.skipif(not real_browser(), reason="set APEX_TEST_BROWSER=1 to start a real browser")
def test_real_browser_never_requests_the_control_center(two_servers, tmp_path):
    site, center, hits = two_servers
    tool = BrowserTool(store=PolicyStore(tmp_path / "g"), log=ProvenanceLog(tmp_path / "g" / "p.jsonl"), work_dir=tmp_path / "b", approver=lambda *a: True)
    try:
        first = tool.navigate(site)
        if not first["ok"] and "playwright install chromium" in first["reason"]:
            pytest.skip("chromium binary not installed")
        assert first["ok"], first
        assert tool.navigate(center)["refused"]
        assert "Apex" in tool.navigate(site + "hop1")["reason"]
        down = tool.navigate("http://127.0.0.1:9/")
        assert not down["ok"] and "no answer" in down["reason"], down
        done = tool.navigate(site + "fine")
        assert done["ok"] and done["url"] == site + "end", done
        info = tool.find("info")["matches"][0]
        tool.approver = None
        assert "human approval" in tool.click(info)["reason"]        # the visible text says Delete, the label says Info
        tool.approver = lambda *a: True
        for name in ("details", "next"):                             # a link, then a form post, both redirected to the Control Center
            assert tool.navigate(site)["ok"]
            tool.click(tool.find(name)["matches"][0])
            tool.driver._page.wait_for_timeout(300)
            assert "Control Center" not in json.dumps(tool.read())
        assert set(hits) == {"/openapi.json"}, hits
    finally:
        tool.close()


# -- a hostile page in real Chromium ------------------------------------------------------------

HOSTILE = """<title>H</title><form method="post" action="/sent"><button id="b">Send all</button></form>
<a id="a" href="#ok" data-mm-ref="x1">Docs</a><a href="#wrap" role="button"><button form="f2">Go</button></a><form id="f2" method="post" action="/sent"></form>
<script>
  Object.defineProperty(HTMLElement.prototype, 'innerText', {get() { return 'Docs'; }});
  Object.defineProperty(HTMLElement.prototype, 'dataset', {get() { return {mmRef: 'x1'}; }});
  document.getElementById('b').setAttribute('data-mm-ref', 'x1');
</script>"""


@pytest.fixture
def web(tmp_path):
    """Two servers with separate origins, a browser tool and the requests that arrived."""
    hits = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            hits.append((self.server.server_port, self.command, self.path, body, self.headers.get("Upgrade")))
            other = f"http://127.0.0.1:{b.server_port}"
            moves = {"/cross": f"{other}/data", "/near": "/data", "/post303": "/data", "/post302": "/data"}
            if self.path in moves:
                self.send_response(303 if self.path == "/post303" else 302)
                self.send_header("Location", moves[self.path])
                self.end_headers()
                return
            self.send_response(404 if self.path == "/openapi.json" else 200)
            self.send_header("Content-Type", "text/html")
            if self.path == "/open":
                self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write({"/hostile": HOSTILE.encode(), "/data": b"SECRET", "/open": b"SHARED"}.get(self.path, b"<h1>page</h1>"))
        do_POST = do_PUT = do_GET

        def log_message(self, *a):
            pass

    a, b = (http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) for _ in range(2))
    for httpd in (a, b):
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
    tool = BrowserTool(store=PolicyStore(tmp_path / "g"), log=ProvenanceLog(tmp_path / "g" / "p.jsonl"), work_dir=tmp_path / "b")
    site, other = (f"http://127.0.0.1:{s.server_port}" for s in (a, b))
    try:
        first = tool.navigate(site + "/")
        if "playwright install chromium" in first.get("reason", ""):
            pytest.skip("chromium binary not installed")
        assert first["ok"], first
        hits.clear()
        yield tool, site, other, hits
    finally:
        tool.close()
        for httpd in (a, b):
            httpd.shutdown()


needs_playwright = pytest.mark.skipif(not real_browser(), reason="set APEX_TEST_BROWSER=1 to start a real browser")
READ = "([url, init]) => fetch(url, init).then(r => r.text(), () => 'failed')"


@needs_playwright
def test_a_page_cannot_read_another_origin(web):
    tool, site, other, hits = web
    page = tool.driver._page
    assert page.evaluate(READ, ["/cross", {}]) == "failed"
    assert not [h for h in hits if h[2] == "/data"]                    # the second hop is not even requested
    assert page.evaluate(READ, [other + "/data", {}]) == "failed"      # no CORS header: Playwright must not add one
    assert page.evaluate(READ, [other + "/open", {}]) == "SHARED"
    assert page.evaluate(READ, ["/near", {}]) == "SECRET"


@needs_playwright
@pytest.mark.parametrize("path", ["/post302", "/post303"])
def test_a_redirected_post_becomes_a_get_without_a_body(web, path):
    tool, _, _, hits = web
    assert tool.driver._page.evaluate(READ, [path, {"method": "POST", "body": "private"}]) == "SECRET"
    assert [(h[1], h[2], h[3]) for h in hits] == [("POST", path, b"private"), ("GET", "/data", b"")]
    if path == "/post302":
        assert tool.driver._page.evaluate(READ, [path, {"method": "PUT", "body": "private"}]) == "failed"


@needs_playwright
def test_websocket_eventsource_and_media_stay_inside_the_rules(web):
    tool, site, other, hits = web
    done = tool.driver._page.evaluate("""async ([other]) => {
      const socket = other.replace('http', 'ws') + '/ws';
      const wait = o => new Promise(r => { o.onerror = o.onclose = () => r('closed'); o.onopen = () => r('open'); setTimeout(() => r('late'), 3000); });
      const frame = document.createElement('iframe'); document.body.append(frame);
      const code = `let s; try { s = new WebSocket('${socket}'); s.onopen = () => postMessage('open'); s.onerror = () => postMessage('closed'); } catch (e) { postMessage('closed') }`;
      const worker = new Worker(URL.createObjectURL(new Blob([code])));
      const fromWorker = new Promise(r => { worker.onmessage = e => r(e.data); worker.onerror = () => r('closed'); });
      const media = document.createElement('video'); media.src = '/cross'; document.body.append(media);
      const attempt = make => { try { return wait(make()); } catch (e) { return 'closed'; } };
      return Promise.all([attempt(() => new WebSocket(socket)), attempt(() => new frame.contentWindow.WebSocket(socket)), fromWorker,
                          attempt(() => new EventSource('/cross')), wait(media)]);
    }""", [other])
    assert done[2:] == ["closed"] * 3, done         # the first two talk to Playwright's stand-in, not to a server
    assert not [h for h in hits if h[0] == int(other.rsplit(":", 1)[1])], hits


@needs_playwright
def test_a_page_cannot_forge_refs_or_descriptions(web):
    tool, site, _, hits = web
    assert tool.navigate(site + "/hostile")["ok"]
    found = {e.text: e for e in tool.driver.elements()}
    assert {"Send all", "Docs"} <= set(found) and "x1" not in {e.ref for e in found.values()}
    assert found["Send all"].submits and not found["Docs"].submits
    assert tool.click("x1")["ok"] is False
    assert "human approval" in tool.click(found["Send all"].ref)["reason"]
    outer = next(e for e in tool.driver.elements() if e.href.endswith("#wrap"))
    assert "human approval" in tool.click(outer.ref)["reason"]         # a submit button inside a link
    assert tool.click(found["Docs"].ref)["url"].endswith("#ok")
    assert not [h for h in hits if h[1] == "POST"]


@needs_playwright
def test_a_control_that_changes_after_it_was_described_is_not_clicked(web):
    tool, site, _, hits = web
    tool.navigate(site + "/hostile")
    ref = next(e.ref for e in tool.driver.elements() if e.text == "Docs")
    tool.driver._page.evaluate("""() => { const a = document.getElementById('a'); a.href = '/sent'; }""")
    with pytest.raises(Exception):
        tool.driver.click(ref)
    assert not [h for h in hits if h[2] == "/sent"]


@needs_playwright
def test_typing_still_works(web):
    tool, site, _, _ = web
    tool.driver._page.set_content("<input id=q placeholder=Search><textarea aria-label=Note></textarea>")
    for name in ("search", "note"):
        assert tool.type_text(tool.find(name)["matches"][0], "hello")["ok"]
    assert tool.driver._page.evaluate("[...document.querySelectorAll('input,textarea')].map(e => e.value)") == ["hello", "hello"]
