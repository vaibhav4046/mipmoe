/* The Web and Browser switches of a chat, the live view of the agent's browser, and the source of the web search.
   Page titles and addresses come from the internet: they go in as text, and the picture is a picture. */
"use strict";

const LIVE_MS = 500;
const LIVE_RETRY_MS = 3000;
const BROWSER_NOTE = "Browser: sites see what the agent opens and types there. Sending and downloading always ask you. It never pays or signs in.";
const NARROW = "(max-width: 820px)";

/* ---------- pure parts ---------- */

// What the live view says under the picture.
function liveText(state) {
  if (state.person) return "You act in the browser window on the computer. The agent waits. Apex takes no picture now.";
  if (state.note) return state.note;
  if (state.asks) return "The agent waits for your answer.";
  if (state.busy) return state.doing + ".";
  return state.running ? "The agent thinks." : "The agent is done here.";
}

const showsLive = (state) => Boolean(state.open || state.person);
const looksAgain = (state) => showsLive(state) || (state.running && (state.web || state.browser));
const reachNote = (state) => [state.web ? state.leaves : "", state.browser ? BROWSER_NOTE : ""].filter(Boolean).join(" ");

/* ---------- the chat ---------- */

function liveView(act) {
  const picture = el("img", { alt: "The page that the agent sees" });
  const title = el("b");
  const address = el("small", { class: "mono" });
  const text = el("p", { role: "status" });
  const press = (icon, words, action, kind) => { const node = el("button", { type: "button", class: kind || "" }, labelled(icon, words)); node.addEventListener("click", () => act(action)); return node; };
  const stop = press("stop", "Stop", "stop", "stop");
  const take = press("pencil", "I do it", "take", "take");
  const give = press("check", "Go on", "give", "primary");
  const close = el("button", { type: "button", class: "bare", "aria-label": "Close the live view" }, svg("x"));
  const node = el("aside", { class: "live", "aria-label": "The agent's browser", hidden: "" }, el("header", {}, el("div", {}, title, address), close), picture, text, el("div", { class: "controls" }, stop, take, give));
  return {
    node, close,
    paint(state) {
      title.textContent = state.title || "Browser";
      address.textContent = state.address === "about:blank" ? "" : state.address || "";
      text.textContent = liveText(state);
      if (state.picture) picture.src = state.picture;
      picture.hidden = state.person || !picture.getAttribute("src");
      if (state.person) picture.removeAttribute("src");
      stop.hidden = !state.running;
      take.hidden = state.person || !state.open;
      give.hidden = !state.person;
    },
  };
}

function initReach() {
  const chat = document.getElementById("chat");
  const toggles = { web: document.getElementById("web-toggle"), browser: document.getElementById("browser-toggle") };
  if (!chat || !toggles.web) return;
  const form = document.getElementById("chat-form");
  const note = el("p", { class: "note", id: "reach-note", role: "status" });
  const view = liveView(act);
  const narrow = window.matchMedia(NARROW);
  let number = -1;
  let current = "";
  let closed = false;
  let timer = null;
  let seen = "";
  form.after(note);

  const place = () => { if (narrow.matches) form.before(view.node); else chat.append(view.node); };
  narrow.addEventListener("change", place);
  place();
  view.close.addEventListener("click", () => { closed = true; view.node.hidden = true; });

  async function post(url, body) {
    const { status, data } = await api("POST", url, body);
    await look();
    if (status !== 200) note.textContent = data.error;
    return status === 200;
  }

  function act(action) {
    return action === "stop" ? post("/ui/api/agent/stop", {}) : post("/ui/api/browser/" + action, {});
  }

  function paint(state) {
    if (state.chat !== current) { current = state.chat; closed = false; }
    for (const [what, node] of Object.entries(toggles)) if (node) { node.setAttribute("aria-pressed", String(state[what])); node.disabled = state.private; if (state.private) node.title = "Private mode is on: nothing leaves this computer"; }
    note.textContent = reachNote(state);
    number = state.number;
    view.paint(state);
    view.node.hidden = closed || !showsLive(state);
  }

  async function look() {
    clearTimeout(timer);
    timer = null;
    if (document.hidden) return;
    try {
      const { status, data } = await api("GET", "/ui/api/browser?after=" + (view.node.hidden ? -1 : number));
      if (status !== 200) return;
      paint(data);
      if (looksAgain(data)) { clearTimeout(timer); timer = setTimeout(look, closed ? LIVE_RETRY_MS : LIVE_MS); }
    } catch (_) { timer = setTimeout(look, LIVE_RETRY_MS); }
  }

  for (const [what, node] of Object.entries(toggles)) if (node) node.addEventListener("click", () => {
    closed = false;
    return post("/ui/api/browser/switch", { what, on: node.getAttribute("aria-pressed") !== "true" });
  });
  chat.addEventListener("apex:context", (event) => {      // another chat, or a run began or ended
    const now = event.detail.chat + " " + event.detail.state;
    if (now !== seen) { seen = now; look(); }
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden) look(); });
  look();
}

/* ---------- settings ---------- */

function initSearchSource() {
  const form = document.getElementById("web-source");
  if (!form) return;
  const note = document.getElementById("web-source-note");
  let saved = [];
  const fields = () => {
    const source = form.source.value;
    form.address.hidden = source !== "searxng";
    form.key.hidden = !["brave", "tavily"].includes(source);
    form.key.placeholder = saved.includes(source) ? "A key is saved. Paste a new one to change it" : "Your key";
  };
  async function load() {
    const { status, data } = await api("GET", "/ui/api/browser/source");
    if (status !== 200) { note.textContent = data.error; return; }
    saved = data.saved_keys;
    form.source.value = data.source;
    form.address.value = data.address;
    note.textContent = data.leaves;
    fields();
  }
  form.source.addEventListener("change", fields);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const { status, data } = await api("POST", "/ui/api/browser/source", { source: form.source.value, address: form.address.value, key: form.key.value });
    form.key.value = "";
    if (status === 200) await load(); else note.textContent = data.error;
  });
  load();
}

if (typeof document !== "undefined") document.addEventListener("DOMContentLoaded", () => { initReach(); initSearchSource(); });
