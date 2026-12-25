"""The Apex app: one frame with a sidebar around Chat, Code, Models, Scheduled, Settings and the first-run check.

The desktop window and the browser both open ``/app``. The chat parts keep the ids that ``chat.js`` works with, so the
agent, the approvals and the attachments are the same code as before.
"""
from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, RedirectResponse

from .ui_pages import CSP, _e, _page, display_path, home_dir, icon, sprite, workspace

router = APIRouter()

THEMES = (("system", "Follow Windows"), ("harbour", "Harbour"), ("night", "Night"), ("graphite", "Graphite"), ("dusk", "Dusk"),
          ("pine", "Pine"), ("ice", "Ice"), ("sand", "Sand"), ("contrast", "High contrast"))
PLACES = (("scheduled", "/app/scheduled", "clock", "Scheduled"), ("library", "/app/library", "library", "Library"),
          ("memory", "/app/memory", "memory", "Memory"), ("models", "/app/models", "models", "Models"))
ENGINE_ROOM = (("/ui/", "Overview"), ("/ui/telemetry", "Telemetry"), ("/ui/connectors", "Connectors"), ("/ui/vault", "Vault"),
               ("/ui/jobs", "Jobs"), ("/ui/provenance", "Provenance"))
STARTERS = {
    "code": ("Explain what is in this folder", "Run the tests and fix what fails", "Summarise the PDF files here, with page numbers"),
    "chat": ("Explain a difficult idea in simple words", "Rewrite my text so that it is shorter and clear", "Help me plan my week"),
}


def _nav(active: str) -> str:
    def link(key: str, href: str, ico: str, label: str) -> str:
        return f'<a href="{href}"{" aria-current=page" if key == active else ""}>{icon(ico)}<span>{label}</span></a>'

    modes = "".join(link(key, f"/app/{key}", ico, label) for key, ico, label in (("chat", "chat", "Chat"), ("code", "code", "Code")))
    new = (f'<button type="button" class="item" id="chat-new">{icon("plus")}<span>New</span></button>' if active in ("chat", "code")
           else f'<a class="item" href="/app/{"code" if workspace() else "chat"}?new=1">{icon("plus")}<span>New</span></a>')
    return (
        f'<nav class="modes" aria-label="Mode">{modes}</nav><div class="places">{new}'
        f'<label class="item find">{icon("search")}<input type="search" id="find" placeholder="Search chats" aria-label="Search chats"></label>'
        f'<nav aria-label="Places">{"".join(link(*place) for place in PLACES)}</nav></div>'
    )


def frame(title: str, active: str, body: str, scripts: tuple[str, ...] = (), bar: str = "") -> str:
    tags = "\n".join(f'<script src="/ui/static/{name}" defer></script>' for name in ("control.js", *scripts, "app.js"))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="{CSP}">
<title>{_e(title)} | Apex</title>
<link rel="icon" href="data:,">
<link rel="stylesheet" href="/ui/static/app.css">
<script src="/ui/static/theme.js"></script>
{tags}
</head>
<body data-view="{active}">
{sprite()}
<a class="skip" href="#main">Skip to content</a>
<aside class="side" id="side">
  <header><b class="brand">Apex</b><button type="button" class="bare" id="side-toggle" aria-expanded="true" aria-controls="side">{icon("panel")}<span class="sr">Hide the sidebar</span></button></header>
  {_nav(active)}
  <p class="note side-note" id="side-note" role="alert" hidden></p>
  <div class="lists"><section id="pinned" hidden><h2>Pinned</h2><ol></ol></section>
  <section id="recent"><h2>Recent</h2><ol></ol><p class="quiet" id="recent-none">Your chats appear here.</p></section>
  <details class="saved" id="chat-saved" open><summary>Recent</summary><ol></ol><button type="button" class="bare" id="chat-clear">{icon("trash")}Clear all chats</button><div class="out"></div></details></div>
  <footer><div class="load" id="load" hidden><p><span>Card</span><meter id="load-card" min="0" max="100" aria-label="Graphics card memory in use"></meter><b id="load-card-text"></b></p>
  <p><span>RAM</span><meter id="load-ram" min="0" max="100" aria-label="RAM in use"></meter><b id="load-ram-text"></b></p></div>
  <a href="/app/phone"{" aria-current=page" if active == "phone" else ""}>{icon("phone")}<span>Phone</span></a>
  <a href="/app/settings"{" aria-current=page" if active == "settings" else ""}>{icon("sliders")}<span>Settings</span></a></footer>
</aside>
<main id="main" data-home="{_e(home_dir())}">
<header class="bar"><button type="button" class="bare" id="side-open" hidden>{icon("panel")}<span class="sr">Show the sidebar</span></button><h1>{_e(title)}</h1>{bar}</header>
{body}
</main>
</body>
</html>"""


MODE_WORDS = (("default", "Ask", "Each change and each command asks first"), ("acceptEdits", "Accept edits", "Edits files without a question; asks before a command"),
              ("plan", "Plan", "Reads only, then shows a plan"), ("auto", "Auto", "Edits, tests, builds and local Git pass; the rest asks"),
              ("yolo", "YOLO", "Everything on this computer passes, deletes too"))


def _agent_tools() -> str:
    rows = "".join(f'<button type="button" data-mode="{key}"><span>{label}<small>{what}</small></span></button>' for key, label, what in MODE_WORDS)
    return (f'<button type="button" class="pill" id="mode-pill" popovertarget="mode-menu">{icon("shield")}<span class="sr">Permission mode: </span><span id="mode-name">Ask</span></button>'
            f'<div id="mode-menu" popover aria-label="What the agent may do without asking">{rows}<p class="fine" id="mode-note" role="status">What leaves this computer or this folder always asks.</p>'
            '<label class="check">Work is done when this passes<input type="text" id="chat-check" placeholder="python -m pytest -q" autocomplete="off" spellcheck="false"></label></div>'
            f'<button type="button" class="pill" id="swarm-toggle" aria-pressed="false" title="Several agents share the work">{icon("swarm")}<span>Swarm</span></button>')


def _reach_tools(code: bool) -> str:
    """The switches of browser.js: both are off in a new chat."""
    browser = (f'<button type="button" class="pill" id="browser-toggle" aria-pressed="false" title="The agent uses a browser of its own. You see it here">{icon("overview")}<span>Browser</span></button>' if code else "")
    return browser + f'<button type="button" class="pill" id="web-toggle" aria-pressed="false" title="Search the web and read pages">{icon("search")}<span>Web</span></button>'


def _composer(placeholder: str, label: str, code: bool) -> str:
    files = (f'<button type="button" class="bare" id="chat-attach" title="Attach files, or drop them on this page">{icon("plus")}<span class="sr">Attach files</span></button>'
             '<input type="file" id="chat-file" multiple hidden>')
    return (
        f'<form class="composer" id="chat-form"><ul class="chips" id="chat-files" aria-label="Attached files"></ul>'
        f'<label class="sr" for="chat-input">{label}</label>'
        f'<textarea id="chat-input" rows="1" placeholder="{placeholder}" autocomplete="off"></textarea>'
        f'<div class="tools">{files}<button type="button" class="pill" id="model-pill" popovertarget="model-menu"><span id="model-name">Choose a model</span>{icon("chevron")}</button>'
        f'<div id="model-menu" popover aria-label="Models on this computer"></div>{_agent_tools() if code else ""}{_reach_tools(code)}'
        f'<button type="button" class="pill" id="chat-quick" aria-pressed="false" title="Answer at once, without thinking first. For simple questions">{icon("bolt")}<span>Quick</span></button><span class="grow"></span>'
        '<span class="context" id="context" hidden title="How much of the context window this chat uses"><meter aria-label="Context window in use" min="0" max="100" optimum="0" low="75" high="90"></meter><span></span></span>'
        f'<button type="button" class="stop" id="chat-stop" hidden>{icon("stop")}Stop</button>'
        f'<button type="submit" class="primary" id="chat-send">{icon("send")}Send</button></div></form>'
    )


def _welcome(kind: str, title: str, line: str) -> str:
    starters = "".join(f'<li><button type="button" class="starter">{_e(text)}</button></li>' for text in STARTERS[kind])
    return f'<section class="welcome" id="welcome"><h2>{title}</h2><p>{line}</p><ul>{starters}</ul></section>'


def render_code() -> str:
    folder = workspace()
    if folder is None:
        body = ('<section class="welcome"><h2>Choose a folder first</h2><p>Code works inside one folder on this computer. '
                'In the Apex window, press Open folder in the tray menu. Without the window, drag a folder onto Start-Apex.cmd.</p></section>')
        return frame("Code", "code", body)
    body = (
        '<div class="chat" id="chat" data-agent="/ui/api/agent" data-kind="code"><div class="stage">'
        + _welcome("code", "What do you want done?", "Each change and each command waits for your approval.")
        + '<div class="transcript" id="chat-log" role="region" aria-label="Conversation"></div><div id="swarm-card"></div><div id="chat-approve"></div>'
        '<p class="note" id="chat-status" role="status"></p>'
        + _composer("Describe the work, or send a message while it runs", "Goal, or a message to the agent while it works", True)
        + '<p class="fine">Apex can be wrong. Check the changes and the test results.</p></div>'
        '<aside class="tasks" id="tasks" aria-label="Tasks" hidden><h2>Tasks</h2><ol id="chat-tasks"></ol></aside></div>'
    )
    bar = f'<span class="where" title="The folder that the agent works in">{icon("folder")}{_e(display_path(folder))}</span>'
    return frame("Code", "code", body, ("markdown.js", "chat.js", "browser.js"), bar)


def render_chat() -> str:
    body = (
        '<div class="chat" id="chat" data-agent="/ui/api/agent" data-kind="chat"><div class="stage">'
        + _welcome("chat", "Ask anything. It stays on this computer.", "The answer comes from the model on your own card and memory.")
        + '<div class="transcript" id="chat-log" role="region" aria-label="Conversation"></div><div id="chat-approve"></div><p class="note" id="chat-status" role="status"></p>'
        + _composer("Write a message", "Message to the local model", False)
        + '<p class="fine">Apex can be wrong. Check what matters.</p></div><aside class="tasks" hidden><ol id="chat-tasks"></ol></aside></div>'
    )
    return frame("Chat", "chat", body, ("markdown.js", "chat.js", "browser.js"))


def render_models() -> str:
    body = ('<div class="page"><p class="lede" id="machine" role="status">Looking at this computer.</p><div id="advice"></div>'
            '<div class="filter" role="group" aria-label="Show"><button type="button" aria-pressed="true" data-show="fits">Fits this computer</button>'
            '<button type="button" aria-pressed="false" data-show="local">Downloaded</button><button type="button" aria-pressed="false" data-show="all">All</button></div>'
            '<label class="kind"><span class="sr">Kind</span><select id="kind"><option value="">All kinds</option><option value="chat">Chat</option>'
            '<option value="code">Code</option><option value="reasoning">Reasoning</option><option value="languages">Languages</option>'
            '<option value="uncensored">Uncensored</option></select></label>'
            '<ol class="models" id="models"></ol>'
            '<p class="fine">Bars show where a model is while it works: on the card, in RAM, or on the disk. An estimate is calculated from the size of the model and the '
            'speed of your memory. Real speed also depends on heat and on what else runs.</p>'
            '<section><h2>Add from Hugging Face</h2><form class="line" id="add-model"><label class="sr" for="add-address">Address of a GGUF model on huggingface.co</label>'
            f'<input id="add-address" type="url" required placeholder="https://huggingface.co/owner/name-GGUF"><button type="submit">{icon("file")}Look at it</button></form>'
            '<p class="note" id="add-status" role="status"></p><ol class="models" id="add-files"></ol></section></div>')
    return frame("Models", "models", body)


def render_library() -> str:
    body = ('<div class="page" id="library"><p class="lede">Skills teach the model how to do a job. Connectors give the agent tools, with MCP. You read each one before it is added.</p>'
            '<label class="find wide"><span class="sr">Search the library</span><input type="search" id="library-find" placeholder="Search skills and connectors"></label>'
            '<div class="filter" id="library-groups" role="group" aria-label="Show"></div><p class="note" id="library-status" role="status"></p>'
            '<section id="suggested" hidden><h2>For your projects</h2><ol class="rows" id="suggestions"></ol></section>'
            '<section><h2>Skills</h2><ol class="rows" id="skills"></ol><button type="button" id="skills-more" hidden>Show more skills</button></section><section><h2>Connectors</h2><ol class="rows" id="connectors"></ol></section>'
            '<section><h2>Add from a link</h2><form class="line" id="add-link"><label class="sr" for="add-source">GitHub address of a skill</label>'
            f'<input id="add-source" name="source" type="url" required placeholder="https://github.com/..."><button type="submit">{icon("file")}Look at it</button></form><p class="note" id="link-status" role="status"></p></section>'
            '<section><h2>Learn a new skill</h2><p>Give a page, a repository or a video. The model on this computer writes a draft. You read it and keep it or drop it.</p>'
            '<form class="line" id="learn"><label class="sr" for="learn-source">Address to learn from</label><textarea id="learn-source" name="source" rows="2" required placeholder="https://... For a video: its address, then paste the transcript on the next line."></textarea>'
            '<label class="sr" for="learn-topic">What to learn</label><input id="learn-topic" name="topic" required maxlength="120" placeholder="What the skill is for">'
            f'<button type="submit">{icon("download")}Learn it</button></form><p class="note" id="learn-status" role="status"></p><ol class="rows" id="drafts"></ol>'
            '</section><section><h2>Let Apex look for new skills</h2><p>Once a week, Apex searches GitHub and arXiv for these words, and reads the YouTube channels that you follow. Only the words are sent. Change them if you want.</p>'
            '<div class="line"><label class="sr" for="scout-words">Search words</label><input id="scout-words" maxlength="200">'
            f'<button type="button" id="scout-on">{icon("search")}Search for these words</button><button type="button" id="scout-off" hidden>{icon("stop")}Stop the weekly search</button></div>'
            '<div class="line"><label class="sr" for="scout-channels">YouTube channels to follow</label>'
            '<input id="scout-channels" placeholder="YouTube channels: addresses or IDs, with a space between them"></div></section>'
            '<dialog id="preview" aria-label="What this skill says"></dialog></div>')
    return frame("Library", "library", body, ("hub.js",))


def render_memory() -> str:
    body = ('<div class="page"><section><h2>Instructions</h2><p>Apex follows these in every new chat: who you are, how you like answers, what to avoid.</p>'
            '<form id="instructions"><label class="sr" for="instructions-text">Your instructions</label>'
            '<textarea id="instructions-text" rows="6" maxlength="8000" placeholder="I am a lawyer. Answer with the clause and the page first."></textarea>'
            f'<div class="controls"><button type="submit" class="primary">{icon("check")}Save</button><p class="note" id="instructions-status" role="status"></p></div></form></section>'
            '<section><h2>What Apex remembers</h2><p>Facts and decisions from your chats. They stay on this computer. Correct or forget each one.</p>'
            '<label class="switch"><input type="checkbox" id="memory-on">Remember things from my chats</label>'
            '<label class="find wide"><span class="sr">Search memory</span><input type="search" id="memory-find" placeholder="Search what Apex remembers"></label>'
            '<p class="note" id="memory-status" role="status"></p><p class="quiet" id="memory-none">Nothing yet. Apex learns when you leave a chat.</p><ol class="rows" id="memory"></ol></section></div>')
    return frame("Memory", "memory", body, ("hub.js",))


def render_phone() -> str:
    body = ('<div class="page" id="phone"><p class="lede">Use Apex from your phone: read and write chats, and answer approvals. The model and your files stay on this computer.</p>'
            '<p class="note" id="phone-status" role="status"></p><ul id="phone-problems"></ul>'
            f'<section id="phone-ways" hidden><h2>Turn it on</h2><ul class="ways"><li><button type="button" data-way="wifi">{icon("phone")}<span>On my Wi-Fi<small>Works at home. No account.</small></span></button></li>'
            f'<li id="way-tailscale"><button type="button" data-way="tailscale">{icon("phone")}<span>From anywhere<small>Uses your own Tailscale network. The phone needs the Tailscale app.</small></span></button></li></ul></section>'
            f'<section id="pairing" hidden><h2>Scan this with the phone camera</h2><img id="qr" alt="Pairing code" width="240" height="240"><p id="pair-left"></p><button type="button" id="pair-cancel">{icon("x")}Cancel</button></section>'
            f'<section id="phone-on" hidden><h2>On</h2><p class="mono" id="phone-address"></p><div class="controls"><button type="button" class="primary" id="pair">{icon("plus")}Add a phone</button>'
            f'<button type="button" id="phone-off">{icon("stop")}Turn off</button></div></section>'
            '<section><h2>Your phones</h2><p class="quiet" id="devices-none">No phone yet.</p><ol class="rows" id="devices"></ol>'
            '<p class="fine" id="fingerprint"></p><p class="fine">A phone that is paired and not locked can approve commands on this computer. It cannot turn on YOLO, add skills or connectors, or change models and these settings. A phone stays paired until you remove it.</p></section></div>')
    return frame("Phone", "phone", body, ("hub.js",))


def render_scheduled() -> str:
    body = ('<div class="page"><p class="lede">Apex sends these prompts to the agent at the time you set, while Apex runs. A step that needs approval waits for you.</p>'
            '<form class="card" id="schedule-form"><label>Name<input name="title" required maxlength="80" placeholder="Morning summary"></label>'
            '<label class="wide">What to do<textarea name="prompt" rows="3" required placeholder="Summarise the new files in this folder"></textarea></label>'
            '<label>Repeat<select name="every"><option value="daily">Every day</option><option value="weekdays">Monday to Friday</option>'
            '<option value="weekly">Every week</option><option value="once">Once</option></select></label>'
            '<label>Time<input type="time" name="at" value="08:00" required></label><label id="day-week" hidden>Day<select name="weekday"><option value="mon">Monday</option><option value="tue">Tuesday</option><option value="wed">Wednesday</option><option value="thu">Thursday</option><option value="fri">Friday</option><option value="sat">Saturday</option><option value="sun">Sunday</option></select></label><label id="day-once" hidden>Date<input type="date" name="date"></label>'
            f'<button type="submit" class="primary">{icon("plus")}Add</button><p class="note" id="schedule-status" role="status"></p></form>'
            '<ol class="schedule" id="schedule"></ol></div>')
    return frame("Scheduled", "scheduled", body)


def render_settings() -> str:
    themes = "".join(f'<li><button type="button" class="swatch" data-theme-choice="{key}" data-theme="{key}"><i></i><i></i><i></i><span>{_e(label)}</span></button></li>' for key, label in THEMES)
    rooms = "".join(f'<li><a href="{href}">{label}</a></li>' for href, label in ENGINE_ROOM)
    body = (f'<div class="page"><section><h2>Theme</h2><ul class="swatches">{themes}</ul></section>'
            '<section id="usage"><h2>Usage</h2><p>There is no limit. These are the tokens that your own computer read and wrote.</p><dl id="usage-facts"></dl><div class="bars" id="usage-days" role="img" aria-label="Tokens written on each of the last 30 days"></div></section>'
            '<section><h2>Look</h2><div class="filter" role="group" aria-label="Look"><button type="button" data-look="glass">Liquid glass</button>'
            '<button type="button" data-look="solid">Solid, lighter on the computer</button></div></section>'
            '<section><h2>Text size</h2><div class="filter" role="group" aria-label="Text size"><button type="button" data-size="small">Small</button>'
            '<button type="button" data-size="normal">Normal</button><button type="button" data-size="large">Large</button></div></section>'
            '<section><h2>Keys</h2><div id="keys"></div></section>'
            '<section><h2>Privacy</h2><ul class="facts"><li>Only this computer can open Apex, and the phones that you pair. Each one needs its own key.</li>'
            '<li id="sealed">Looking at how chats are saved.</li>'
            '<li>Web search and phone control send data out. Both are off until you turn them on.</li></ul></section>'
            '<section id="web-search"><h2>Web search</h2><p>For the Web switch in a chat. Choose who gets the search words.</p>'
            '<form class="line" id="web-source"><select name="source" aria-label="Search source"><option value="browser">Apex browser with DuckDuckGo (no key)</option>'
            '<option value="searxng">My SearXNG server</option><option value="brave">Brave Search, with my key</option><option value="tavily">Tavily, with my key</option></select>'
            '<input name="address" type="url" placeholder="http://127.0.0.1:8888" aria-label="Address of your SearXNG server" hidden>'
            '<input name="key" type="password" autocomplete="off" placeholder="Your key" aria-label="Your key" hidden>'
            f'<button type="submit">{icon("check")}Save</button></form><p class="note" id="web-source-note" role="status"></p></section>'
            '<section id="sites"><h2>Websites</h2><p>Let a website use the model on this computer in place of a paid key. It gets a key that works only from its own address. '
            'It cannot see your chats, files, memory or tools. When you use the model, its answer stops.</p>'
            '<form class="line" id="site-form"><label class="sr" for="site-address">Address of the website</label>'
            '<input id="site-address" required maxlength="300" placeholder="https://example.com" autocomplete="off" autocapitalize="none" spellcheck="false">'
            f'<button type="submit">{icon("plus")}Allow it</button></form><p class="note" id="site-status" role="status"></p>'
            '<div id="site-key" hidden><label>Provider URL<input class="mono" id="site-url" readonly></label><label>Key<input class="mono" id="site-secret" readonly autocomplete="off"></label>'
            '<label>Model<input class="mono" id="site-model" readonly></label></div>'
            '<p class="quiet" id="site-none">No website may use the model.</p><ol class="rows" id="site-list"></ol></section>'
            f'<section><h2>Engine room</h2><ul class="rooms">{rooms}</ul></section></div>')
    return frame("Settings", "settings", body, ("browser.js", "sites.js"))


def render_setup() -> str:
    body = ('<div class="page setup"><h2 class="big">Let us see what this computer can run.</h2><ol class="checks" id="checks"></ol><div id="advice"></div>'
            '<p><a class="primary" id="setup-done" href="/app/chat" hidden>Open Apex</a></p></div>')
    return frame("Setup", "setup", body)


def _ready() -> bool:
    from ..setup_wizard import _missing

    return not _missing()


@router.get("/app")
async def app_home() -> RedirectResponse:
    return RedirectResponse(("/app/code" if workspace() else "/app/chat") if _ready() else "/app/setup", status_code=303)


VIEWS = {"chat": render_chat, "code": render_code, "models": render_models, "scheduled": render_scheduled, "library": render_library, "memory": render_memory,
         "phone": render_phone, "settings": render_settings, "setup": render_setup}


@router.get("/app/{view}", response_class=HTMLResponse)
async def app_view(view: str) -> HTMLResponse:
    render = VIEWS.get(view)
    return _page(render()) if render else HTMLResponse("<p>No such page. <a href=\"/app\">Open Apex</a></p>", status_code=404)
