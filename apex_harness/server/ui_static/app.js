/* The Apex app around the chat: sidebar, past chats, model picker, setup check, schedule and settings.
   Everything from a server, a model or a file goes in as text, never as HTML. */
"use strict";

const LOAD_MS = 10000;
const DOWNLOAD_MS = 1500;
const byId = (id) => document.getElementById(id);
const keep = (key, value) => { try { localStorage.setItem(key, value); } catch (_) { /* the page works without it */ } };
const gib = (value) => (value >= 100 ? Math.round(value) : Math.round(value * 10) / 10) + " GB";
const button = (text, icon, run, kind) => {
  const node = el("button", { type: "button", class: kind || "" }, icon ? labelled(icon, text) : text);
  node.addEventListener("click", async () => {      // it shows that the work goes on, and cannot be pressed twice
    if (node.dataset.busy) return;      // not `disabled`: that drops the keyboard focus to the top of the page
    const work = run(node);
    if (!(work instanceof Promise)) return;
    node.dataset.busy = "1";
    node.setAttribute("aria-busy", "true");
    node.setAttribute("aria-disabled", "true");
    try { await work; } finally { delete node.dataset.busy; node.removeAttribute("aria-busy"); node.removeAttribute("aria-disabled"); }
  });
  return node;
};

// A second press counts only after a moment, so that a double click cannot confirm. Leaving the button ends the question.
const SURE_MS = 400;
const isSure = (node) => Boolean(node.dataset.sure) && Date.now() - Number(node.dataset.sure) > SURE_MS;

function sure(label, icon, question, act) {
  const reset = () => { if (node.dataset.sure) { delete node.dataset.sure; node.replaceChildren(labelled(icon, label)); } };
  const node = button(label, icon, () => {
    if (isSure(node)) { reset(); return act(); }
    if (node.dataset.sure) return undefined;
    node.dataset.sure = String(Date.now());
    node.replaceChildren(labelled(icon, question));
    return undefined;
  }, "danger");
  node.addEventListener("blur", reset);
  return node;
}

// New content in the same place, without losing the button that has the focus.
function repaint(box, ...kids) {
  const parts = () => [...box.querySelectorAll("button, summary, input, a")];
  const at = parts().indexOf(document.activeElement);
  box.replaceChildren(...kids);
  const now = parts();
  if (at >= 0 && now.length) now[Math.min(at, now.length - 1)].focus({ preventScroll: true });
}

/* ---------- pure parts ---------- */

function speedText(speed) {
  if (!speed) return { value: "Unknown", note: "not measured" };
  const [low, high] = [Math.round(speed.low), Math.round(speed.high)];
  return { value: low === high ? String(low) : low + " to " + high, note: "tokens a second, " + (speed.kind === "measured" ? "measured" : "estimate") };
}

// Shares of a model in percent: on the card, in RAM, on the disk. They always add up to 100.
function splitShares(model) {
  const card = Math.round(100 * Math.min(1, Math.max(0, model.card_share || 0)));
  if (model.fit === "card") return [100, 0, 0];
  return model.fit === "card+ram" ? [card, 100 - card, 0] : [card, 0, 100 - card];
}

const windowText = (tokens) => (tokens >= 1048576 ? Math.round(tokens / 1048576) + "M" : Math.round(tokens / 1024) + "K");
const FIT = { card: "Runs on the card", "card+ram": "Card and RAM", disk: "Needs the disk: slow", no: "Too large for this computer" };
// Uncensored models show only when asked for, or when they are on this computer.
const visibleModels = (models, show, kind) => models.filter((m) =>
  (show === "all" || (show === "local" ? m.local : m.local || m.fit === "card" || m.fit === "card+ram")) &&
  (kind === "uncensored" ? m.uncensored : (!kind || m.kind === kind) && (!m.uncensored || m.local)));

/* ---------- sidebar ---------- */

function initSide() {
  const set = (open) => {
    document.body.classList.toggle("side-closed", !open);
    byId("main").inert = open && window.innerWidth <= 820;
    byId("side-open").hidden = open;
    byId("side-toggle").setAttribute("aria-expanded", String(open));
    if (window.innerWidth > 820) keep("apex.side", open ? "open" : "closed");
  };
  const narrowOpen = () => window.innerWidth <= 820 && !document.body.classList.contains("side-closed");
  document.addEventListener("click", (event) => { if (narrowOpen() && !event.target.closest("#side-open, #chat-new, [popover]") ? !event.target.closest("#side") : narrowOpen() && event.target.closest("#chat-new")) set(false); });
  byId("side-toggle").addEventListener("click", () => { set(false); byId("side-open").focus(); });
  byId("side-open").addEventListener("click", () => { set(true); byId("side-toggle").focus(); });
  set(window.innerWidth > 820 && !document.documentElement.classList.contains("side-was-closed"));
  window.matchMedia("(max-width: 820px)").addEventListener("change", () => {      // or an open sidebar leaves a wide page dead
    let was = null;
    try { was = localStorage.getItem("apex.side"); } catch (_) { /* storage is off */ }
    set(window.innerWidth > 820 && was !== "closed");
  });
  document.addEventListener("keydown", (event) => {
    const stop = byId("chat-stop");
    const typing = /^(INPUT|TEXTAREA)$/.test(event.target.tagName) && event.target.id !== "chat-input";
    if (event.key === "Escape" && !event.isComposing && stop && !stop.hidden && !typing && !event.defaultPrevented && !document.querySelector("[popover]:popover-open, dialog[open]")) { stop.click(); return; }
    if (event.key === "Escape" && narrowOpen()) { set(false); byId("side-open").focus(); return; }
    if (!(event.ctrlKey || event.metaKey) || event.altKey) return;
    const act = { b: () => set(document.body.classList.contains("side-closed")), k: () => { set(true); byId("find").focus(); }, j: () => { const fresh = byId("chat-new") || document.querySelector(".places a.item"); if (fresh) fresh.click(); } }[event.key.toLowerCase()];
    if (act) { event.preventDefault(); act(); }
  });
}

async function openChat(id, kind) {
  const { status, data } = await api("POST", "/ui/api/agent/open", { id });
  if (status === 200) location.href = kind === "chat" ? "/app/chat" : "/app/code";
  else tell(data.error);
}

// A message about the sidebar, on every page.
function tell(text) {
  const note = byId("side-note");
  note.textContent = text || "";
  note.hidden = !text;
}

function chatRow(chat, current, again) {
  const act = async (action, title) => {
    const { status, data } = await api("POST", "/ui/api/agent/chat", { id: chat.id, action, title });
    if (status !== 200) tell(data.error);
    else if (action === "delete" && chat.id === current && byId("chat")) byId("chat").dispatchEvent(new CustomEvent("apex:look"));
    again();
  };
  const open = el("button", { type: "button", class: "open", title: chat.title || "Untitled" }, svg(chat.kind === "chat" ? "chat" : "code"), el("span", { text: chat.title || "Untitled" }));
  if (chat.id === current) { open.setAttribute("aria-current", "true"); if (byId("chat")) { document.body.dataset.title = (chat.title || "Untitled") + " | Apex"; document.title = (document.body.dataset.need || "") + document.body.dataset.title; } }
  open.addEventListener("click", () => openChat(chat.id, chat.kind));
  const row = el("li", {}, open);
  const pin = button(chat.pinned ? "Unpin" : "Pin", "pin", () => act(chat.pinned ? "unpin" : "pin"));
  const rename = button("Rename", "pencil", () => {
    const field = el("input", { value: chat.title || "", "aria-label": "New name", maxlength: "80" });
    const done = (save) => { if (save && field.value.trim()) act("rename", field.value.trim()); else again(); };
    field.addEventListener("keydown", (event) => { if (event.key === "Enter") done(true); if (event.key === "Escape") done(false); });
    field.addEventListener("blur", () => done(false));
    row.replaceChildren(field);
    field.focus();
  });
  const remove = sure("Delete", "trash", "Press again to delete", () => act("delete"));
  const menu = el("div", { popover: "", id: "more-" + chat.id }, pin, rename, remove);
  const more = el("button", { type: "button", class: "bare more", popovertarget: menu.id, "aria-label": "More for " + (chat.title || "this chat") }, "\u22ef");
  more.addEventListener("click", () => { const at = more.getBoundingClientRect(); menu.style.position = "fixed"; menu.style.left = Math.max(8, Math.min(Math.round(at.left), innerWidth - 262)) + "px"; menu.style.top = Math.round(Math.min(at.bottom + 4, innerHeight - 150)) + "px"; });
  row.append(more, menu);
  return row;
}

function initChats() {
  let current = "";
  let asked = 0;
  const find = byId("find");
  async function list() {
    const mine = ++asked;
    try {
      const { status, data } = await api("GET", "/ui/api/agent/chats?q=" + encodeURIComponent(find.value.trim()));
      if (status !== 200 || mine !== asked) return;
      for (const [id, chats] of [["pinned", data.chats.filter((c) => c.pinned)], ["recent", data.chats.filter((c) => !c.pinned)]]) {
        byId(id).querySelector("ol").replaceChildren(...chats.map((chat) => chatRow(chat, current, list)));
        if (id === "pinned") byId(id).hidden = !chats.length;
      }
      if (data.problems && data.problems.length && byId("chat-status")) byId("chat-status").textContent = data.problems.join(" ");
      byId("recent-none").hidden = data.chats.length > 0;
      byId("recent-none").textContent = find.value.trim() ? "No chat has these words." : "Your chats appear here.";
    } catch (_) { /* the next change asks again */ }
  }
  let wait = null;
  find.addEventListener("input", () => { clearTimeout(wait); wait = setTimeout(list, 200); });
  document.addEventListener("apex:chat", (event) => { current = event.detail; if (!document.querySelector("#side .lists input, #side [popover]:popover-open")) list(); });
  list();
}

function initWelcome() {
  const welcome = byId("welcome");
  const log = byId("chat-log");
  if (!welcome || !log) return;
  const look = () => { welcome.hidden = Boolean(log.querySelector(".turn, .step")); };
  new MutationObserver(look).observe(log, { childList: true });
  welcome.querySelectorAll(".starter").forEach((node) => node.addEventListener("click", () => { byId("chat-input").value = node.textContent; byId("chat-input").focus(); }));
  look();
  const tasks = byId("chat-tasks");
  if (tasks) new MutationObserver(() => { byId("tasks").hidden = !tasks.children.length; }).observe(tasks, { childList: true });
}

function initLatest() {      // back to the newest text after a look at older text
  const composer = document.querySelector(".composer");
  if (!composer || !byId("chat-log")) return;
  const jump = button("Newest", "chevron", () => window.scrollTo({ top: document.documentElement.scrollHeight }), "jump");
  jump.hidden = true;
  composer.prepend(jump);
  const look = () => {
    jump.hidden = innerHeight + scrollY > document.documentElement.scrollHeight - 200;
    const words = byId("chat-approve") && byId("chat-approve").children.length ? "Apex waits for your answer" : "Newest";
    if (jump.textContent !== words) jump.replaceChildren(labelled("chevron", words));
  };
  for (const id of ["chat-log", "chat-approve"]) if (byId(id)) new MutationObserver(look).observe(byId(id), { childList: true });
  addEventListener("scroll", look, { passive: true });
  addEventListener("resize", look);
}

const short = (n) => (n >= 1e6 ? (n / 1048576).toFixed(n % 1048576 ? 1 : 0) + "M" : n >= 1000 ? Math.round(n / 1024) + "K" : String(n));

function initContext() {
  const node = byId("context");
  if (!node) return;
  byId("chat").addEventListener("apex:context", (event) => {
    const { used, window: size } = event.detail;
    node.hidden = !(used && size);
    if (node.hidden) return;
    const share = Math.min(100, 100 * used / size);
    node.querySelector("meter").value = share;
    node.querySelector("span").textContent = short(used) + " of " + short(size) + (share >= 90 ? ", nearly full" : "");
  });
}

// On a paired phone the server refuses some actions: their buttons go away. The server decides, this is only for the eye.
async function initOnPhone() {
  try {
    const { data } = await api("GET", "/ui/api/remote");
    if (data && data.phone) document.body.classList.add("on-phone");
  } catch (_) { /* the next page asks again */ }
}

const count = (n) => n >= 1e6 ? (n / 1e6).toFixed(1) + " million" : Math.round(n || 0).toLocaleString("en");

async function initUsage() {
  const facts = byId("usage-facts");
  if (!facts) return;
  const { status, data } = await api("GET", "/ui/api/usage");
  if (status !== 200) return;
  const line = (label, row) => [el("dt", { text: label }), el("dd", { text: count(row.written) + " written, " + count(row.read) + " read, " + count(row.reused) + " reused" + (row.tok_s ? ", " + row.tok_s + " tok/s" : "") })];
  facts.replaceChildren(...line("Today", data.today), ...line("Last 30 days", data.recent), ...line("In all", data.all));
  const most = Math.max(...data.days.map((day) => day.written), 1);
  byId("usage-days").replaceChildren(...data.days.map((day) => { const bar = el("i", { title: day.day + ": " + count(day.written) + " tokens" }); bar.style.height = Math.max(3, 100 * day.written / most) + "%"; return bar; }));
}

const KEYS = [["Enter", "Send"], ["Shift+Enter", "New line"], ["Arrow Up", "Your last message again, in an empty box"], ["Esc", "Stop"], ["Ctrl+J", "New chat"], ["Ctrl+K", "Search chats"], ["Ctrl+B", "Show or hide the sidebar"], ["?", "This list"]];

function initKeys() {
  const list = () => el("dl", { class: "keys" }, ...KEYS.flatMap(([key, what]) => [el("dt", {}, el("kbd", { text: key })), el("dd", { text: what })]));
  if (byId("keys")) byId("keys").replaceChildren(list());
  document.addEventListener("keydown", (event) => {
    if (event.key !== "?" || /^(INPUT|TEXTAREA|SELECT)$/.test(event.target.tagName) || document.querySelector("dialog[open]")) return;
    const box = el("dialog", { "aria-label": "Keys" }, el("h2", { text: "Keys" }), list());
    box.append(button("Close", "x", () => box.close()));
    box.addEventListener("close", () => box.remove());
    document.body.append(box);
    box.showModal();
  });
}

/* ---------- what the agent may do, and the swarm ---------- */

function initMode() {
  const menu = byId("mode-menu");
  if (!menu) return;
  const chat = byId("chat");
  const note = byId("mode-note");
  const usual = note.textContent;
  chat.addEventListener("apex:mode", (event) => {
    const row = menu.querySelector('[data-mode="' + event.detail + '"]');
    if (!row) return;
    byId("mode-name").textContent = row.querySelector("span").firstChild.textContent;
    byId("mode-pill").dataset.mode = event.detail;
    menu.querySelectorAll("[data-mode]").forEach((other) => other.setAttribute("aria-pressed", String(other === row)));
  });
  menu.addEventListener("toggle", () => { note.textContent = usual; menu.querySelectorAll("[data-sure]").forEach((row) => delete row.dataset.sure); });
  menu.querySelectorAll("[data-mode]").forEach((row) => row.addEventListener("click", async () => {
    const mode = row.dataset.mode;
    if (mode === "yolo" && !isSure(row)) {     // the second press turns it on
      if (row.dataset.sure) return;
      row.dataset.sure = String(Date.now());
      note.textContent = "Press YOLO again to turn it on for this chat. A wrong step, or text in a file that tricks the model, can then delete or change files here. Use a folder with a backup or Git.";
      return;
    }
    const { status, data } = await api("POST", "/ui/api/agent/mode", { mode, sure: mode === "yolo" });
    if (status !== 200) { note.textContent = data.error; return; }
    menu.hidePopover();
    chat.dispatchEvent(new CustomEvent("apex:look"));
    byId("chat-input").focus();
  }));
}

const SWARM_WORK = ["planning", "working", "reviewing"];
const SWARM_WORDS = { planning: "Planning the parts", working: "Working on the parts", reviewing: "Reviewing the result", done: "Done", failed: "Finished with problems", stopped: "Stopped" };

function swarmCard(s, act) {
  const minutes = Math.floor(s.elapsed_s / 60) + " min " + Math.floor(s.elapsed_s % 60) + " s";
  const head = el("p", {}, el("b", { text: "Swarm: " + (SWARM_WORDS[s.state] || s.state) }), el("small", { class: "quiet", text: "  " + [minutes, s.written ? s.written.toLocaleString("en") + " tokens in this step" : "", s.tok_s ? s.tok_s.toFixed(0) + " tok/s together" : ""].filter(Boolean).join(", ") }));
  const parts = el("ol", { class: "parts" }, ...s.tasks.map((task) => el("li", {}, el("span", { class: "badge", "data-state": { done: "completed", running: "in_progress", checking: "in_progress", failed: "failed" }[task.state] || "pending", text: task.state }), el("span", { text: task.title }), el("small", { class: "quiet", title: task.summary || "", text: (task.summary || "").replace(/[*`#]+/g, "") || (task.files || []).join(", ") }))));
  const card = el("section", { class: "confirm swarm", "aria-label": "Swarm" }, head, el("p", { class: "quiet", text: s.goal }), parts);
  if (SWARM_WORK.includes(s.state)) card.append(el("div", { class: "controls" }, button("Stop the swarm", "stop", () => act("stop"), "stop")));
  else {
    if (s.report) card.append(el("p", { text: s.report }));
    if (s.diff && !s.applied && s.state !== "done") card.append(el("p", { class: "bad", text: s.state === "stopped" ? "Nobody has reviewed these changes. Read them first." : "The review did not accept this result. Read the changes first." }));
    if (s.diff && !s.check) card.append(el("p", { class: "quiet", text: "No tests ran. In Auto mode the swarm runs the tests of your project." }));
    if (s.check) card.append(el("p", { class: "quiet", text: "Check " + (s.check_ok === true ? "passed: " : s.check_ok === false ? "failed: " : "did not run: ") + s.check }));
    if (s.diff) card.append(el("details", {}, el("summary", { text: "See every change" }), el("pre", { text: s.diff })));
    if (s.applied) card.append(el("p", { text: "The changes are in your folder." }));
    else if (s.diff) card.append(el("div", { class: "controls" }, button("Put the changes in my folder", "approve", () => act("apply"), "primary"), button("Leave my folder as it is", "x", () => act("hide"))));
    else card.append(el("div", { class: "controls" }, button("Close", "x", () => act("hide"))));
  }
  return card;
}

function initSwarmButton() {
  const toggle = byId("swarm-toggle");
  if (!toggle) return;
  const chat = byId("chat");
  const out = byId("swarm-card");
  const status = byId("chat-status");
  let timer = null;
  let last = "";
  let shown = "";
  const hidden = () => { try { return sessionStorage.getItem("apex.swarm.hidden"); } catch (_) { return null; } };
  async function act(action) {
    if (action === "hide") { try { sessionStorage.setItem("apex.swarm.hidden", last); } catch (_) { /* shows again after a reload */ } out.replaceChildren(); return; }
    const { status: code, data } = await api("POST", "/ui/api/swarm/" + action, {});
    status.textContent = code === 200 ? "" : data.error;
    look();
  }
  async function look() {
    clearTimeout(timer);
    try {
      const { status: code, data } = await api("GET", "/ui/api/swarm");
      if (code !== 200 || data.state === "idle") return;
      last = data.id || "";
      const open = Boolean(out.querySelector("details[open]"));
      if (hidden() !== last) repaint(out, swarmCard(data, act));
      if (data.state !== shown) { shown = data.state; status.textContent = "Swarm: " + (SWARM_WORDS[shown] || shown); }
      if (open && out.querySelector("details")) out.querySelector("details").open = true;
      const welcome = byId("welcome");
      if (welcome && out.children.length) welcome.hidden = true;
      if (SWARM_WORK.includes(data.state)) timer = setTimeout(look, 1500);
    } catch (_) { timer = setTimeout(look, 4000); }
  }
  toggle.addEventListener("click", () => {
    const on = toggle.getAttribute("aria-pressed") !== "true";
    toggle.setAttribute("aria-pressed", String(on));
    byId("chat-input").placeholder = on ? "Describe a larger job. Several agents share it." : "Describe the work, or send a message while it runs";
    byId("chat-input").focus();
  });
  let starting = false;      // Enter pressed twice must not start two swarms
  chat.addEventListener("apex:send", async (event) => {
    if (toggle.getAttribute("aria-pressed") !== "true") return;
    event.preventDefault();
    if (starting) return;
    starting = true;
    const { text, files } = event.detail;
    // the swarm runs the tests of the project by itself only when the person chose a mode that allows it
    const alone = ["auto", "yolo"].includes(byId("mode-pill").dataset.mode);
    const check = alone ? (await api("POST", "/ui/api/swarm/check", {})).data.check || "" : "";
    const { status: code, data } = await api("POST", "/ui/api/swarm/start", { goal: files.length ? text + "\n\nAttached files: " + files.join(", ") : text, check });
    starting = false;
    status.textContent = code === 200 ? "" : data.error;
    if (code !== 200) return;
    if (byId("chat-input").value.trim() === text) byId("chat-input").value = "";
    chat.dispatchEvent(new CustomEvent("apex:sent"));
    toggle.click();
    look();
  });
  look();
}

/* ---------- this computer ---------- */

async function showLoad() {
  if (document.hidden) return;
  try {
    const { status, data } = await api("GET", "/ui/api/telemetry");
    const now = status === 200 && data.hardware;
    byId("load").hidden = !now;
    if (!now) return;
    const show = (id, used, total, unit) => { byId(id).value = total ? 100 * used / total : 0; byId(id + "-text").textContent = total ? (used / unit).toFixed(1) + "/" + (total / unit).toFixed(0) + " GB" : "none"; };
    show("load-card", (now.vram_total_mb || 0) - (now.vram_free_mb || 0), now.vram_total_mb || 0, 1024);
    show("load-ram", now.ram_total_gb - now.ram_available_gb, now.ram_total_gb, 1);
  } catch (_) { byId("load").hidden = true; }
}

/* ---------- models ---------- */

let models = null;
async function getModels() {
  const { status, data } = await api("GET", "/ui/api/models");
  if (status !== 200) throw new Error(data.error);
  models = data;
  return data;
}

const isActive = (model) => Boolean(models.active) && models.active.id === model.id && models.active.variant === model.variant;

async function modelAct(action, model, out, again) {
  out.textContent = action === "use" ? "Loading. This can take a minute." : "";
  const pill = byId("model-name");      // the menu can be closed while the model loads
  const before = pill && pill.textContent;
  if (pill && action === "use") pill.textContent = "Loading " + model.name;
  const { status, data } = await api("POST", "/ui/api/models/" + action, { id: model.id, variant: model.variant });
  const kept = status === 200 && !data.note;      // a note: another engine runs, so the old model still answers
  if (pill && action === "use") pill.textContent = kept ? model.name : before;
  out.textContent = status === 200 ? data.note || "" : data.error;
  if (status === 200) again();
}

function modelButtons(model, out, again) {
  if (model.download && model.download.state === "running") {
    const share = model.download.total ? model.download.done / model.download.total : 0;
    return el("div", {}, el("progress", { max: "1", value: String(share), "aria-label": "Download of " + model.name }), button("Stop (" + Math.floor(100 * share) + "% done)", "stop", () => modelAct("cancel", model, out, again)));
  }
  if (isActive(model)) return el("span", { class: "quiet" }, labelled("check", "In use"));
  if (model.local) return button("Use", "check", () => modelAct("use", model, out, again));
  if (model.fit === "no") return el("span", { class: "quiet", text: "Does not fit" });
  return button("Get " + gib(model.size_gib), "download", () => modelAct("get", model, out, again));
}

function splitBar(model) {
  const bar = el("div", { class: "split", role: "img", "aria-label": FIT[model.fit] });
  splitShares(model).forEach((share, i) => { const part = el("i", { class: ["on-card", "in-ram", "on-disk"][i] }); part.style.width = share + "%"; bar.append(part); });
  return bar;
}

function modelRow(model, again) {
  const out = el("small", { role: "status", text: model.download && model.download.error || "" });
  const speed = speedText(model.speed);
  return el("li", {},
    el("div", {}, el("h3", { text: model.name + (model.uncensored ? " (uncensored)" : "") }), el("small", { text: model.variant + ", " + gib(model.size_gib) + (model.context ? ", window up to " + windowText(model.context) : "") }), el("div", { text: model.about }), el("div", {}, out)),
    el("div", { class: "where-it-runs" }, splitBar(model), el("small", { text: FIT[model.fit] })),
    el("div", { class: "speed" }, el("b", { text: speed.value }), el("small", { text: speed.note })),
    modelButtons(model, out, again));
}

function advice(data, again) {
  const best = data.models.find((m) => m.recommended);
  if (!best) return [];
  const out = el("p", { role: "status", text: (best.download && best.download.error) || "" });
  const speed = speedText(best.speed);
  return [el("section", { class: "advice" }, el("h2", { text: "Best for this computer: " + best.name }), modelButtons(best, out, again), el("p", { text: best.why + " Expected: " + speed.value + " " + speed.note + "." }), out)];
}

function machineText(m) {
  return [m.gpu ? m.gpu + " with " + gib(m.vram_gib) : "No NVIDIA card", gib(m.ram_gib) + " of RAM", gib(m.disk_free_gib) + " free on the disk"].join(", ") + ".";
}

function initModels() {
  const list = byId("models");
  if (!list) return;
  let show = "fits";
  let timer = null;
  async function paint() {
    clearTimeout(timer);
    try {
      const data = await getModels();
      const rows = visibleModels(data.models, show, byId("kind").value).map((model) => modelRow(model, paint));
      repaint(list, ...(rows.length ? rows : [el("li", { text: "No model matches. Choose All, or another kind." })]));
      byId("advice").replaceChildren(...advice(data, paint));
      if (data.models.some((m) => m.download && m.download.state === "running")) timer = setTimeout(paint, DOWNLOAD_MS);
    } catch (error) { list.replaceChildren(el("li", { text: error.message || "Apex does not answer. Start it again." })); }
  }
  document.querySelectorAll("[data-show]").forEach((node) => node.addEventListener("click", () => {
    show = node.dataset.show;
    document.querySelectorAll("[data-show]").forEach((other) => other.setAttribute("aria-pressed", String(other === node)));
    paint();
  }));
  byId("kind").addEventListener("change", paint);
  initAddModel(paint);
  api("GET", "/ui/api/machine").then(({ status, data }) => { byId("machine").textContent = status === 200 ? [machineText(data), ...data.problems].join(" ") : data.error; });
  paint();
}

function initAddModel(again) {
  const status = byId("add-status");
  const list = byId("add-files");
  byId("add-model").addEventListener("submit", async (event) => {
    event.preventDefault();
    const address = byId("add-address").value.trim();
    status.textContent = "Looking.";
    list.replaceChildren();
    const { status: code, data } = await api("POST", "/ui/api/models/preview", { address });
    if (code !== 200) { status.textContent = data.error; return; }
    status.textContent = data.repo + ". Licence: " + data.licence + ". Architecture: " + data.architecture + ". Apex has not tested this model.";
    list.replaceChildren(...data.files.map((file) => {
      const speed = speedText(file.speed);
      const get = button("Get " + gib(file.size_gib), "download", async () => {
        const reply = await api("POST", "/ui/api/models/add", { address, revision: data.revision, file: file.file });
        status.textContent = reply.status === 200 ? "The download started. The model is in the list above." : reply.data.error;
        if (reply.status === 200) { list.replaceChildren(); again(); }
      });
      return el("li", {},
        el("div", {}, el("h3", { text: file.file }), el("small", { text: file.why })),
        el("div", { class: "where-it-runs" }, splitBar(file), el("small", { text: FIT[file.fit] })),
        el("div", { class: "speed" }, el("b", { text: speed.value }), el("small", { text: speed.note })),
        file.fit === "no" ? el("span", { class: "quiet", text: "Does not fit" }) : get);
    }));
  });
}

function initPill() {
  const menu = byId("model-menu");
  if (!menu) return;
  const note = el("small", { role: "status" });
  const name = () => {
    const now = models.active && models.models.find(isActive);
    byId("model-name").textContent = now ? now.name : "Choose a model";
    // an engine that Apex did not start itself, for example by `apex serve`
    if (!now) api("GET", "/ui/api/telemetry").then(({ data }) => { if (data && data.backend && data.backend.reachable) byId("model-name").textContent = "Model is running"; }).catch(() => {});
  };
  async function fill() {
    try {
      const data = await getModels();
      name();
      menu.replaceChildren(...data.models.filter((m) => m.local).map((model) => {
        const row = button("", null, () => modelAct("use", model, note, fill));
        const speed = speedText(model.speed);
        row.append(el("span", { text: model.name }), el("small", { text: isActive(model) ? "in use" : speed.value + " tok/s" }));
        return row;
      }), el("a", { href: "/app/models" }, el("span", { text: "Get more models" }), el("small", { text: "with speed advice" })), note);
    } catch (_) { menu.replaceChildren(el("p", { text: "The model list is not available now." })); }
  }
  menu.addEventListener("toggle", (event) => { if (event.newState === "open") fill(); });
  fill();
}

/* ---------- first run ---------- */

function initSetup() {
  const checks = byId("checks");
  if (!checks) return;
  const line = (ok, name, text) => el("li", {}, el("span", { class: ok ? "ok" : "no" }, svg(ok ? "check" : "x"), el("span", { class: "sr", text: ok ? "Passed. " : "Needs attention. " })), el("b", { text: name }), el("span", { text }));
  let timer = null;
  async function look() {
    clearTimeout(timer);
    try {
      const [{ data: m }, data] = await Promise.all([api("GET", "/ui/api/machine"), getModels()]);
      const local = data.models.some((model) => model.local);
      checks.replaceChildren(
        line(Boolean(m.gpu), "Graphics card", m.gpu ? m.gpu + ", " + gib(m.vram_gib) : "No NVIDIA card found. The processor does the work, which is slow."),
        line(m.ram_gib >= 15, "Memory", gib(m.ram_gib) + (m.ram_gib >= 15 ? "" : ". The larger models need 16 GB.")),
        line(m.disk_free_gib >= 12, "Disk", gib(m.disk_free_gib) + " free"),
        ...m.problems.map((text) => line(false, "To fix", text)),
        line(local, "Model", local ? "Ready" : "None yet. Get the recommended one below, or choose another in Models."));
      repaint(byId("advice"), ...advice(data, look));
      byId("setup-done").hidden = !local;
      if (data.models.some((model) => model.download && model.download.state === "running")) timer = setTimeout(look, DOWNLOAD_MS);
    } catch (error) { checks.replaceChildren(line(false, "Apex", error.message || "Apex does not answer. Start it again.")); }
  }
  look();
}

/* ---------- schedule ---------- */

function initSchedule() {
  const form = byId("schedule-form");
  if (!form) return;
  const status = byId("schedule-status");
  const post = async (action, body) => { const { status: code, data } = await api("POST", "/ui/api/schedule/" + action, body); status.textContent = code === 200 ? "" : data.error; paint(); return code === 200; };
  const when = (iso) => (iso ? new Date(iso).toLocaleString([], { weekday: "short", hour: "2-digit", minute: "2-digit", day: "numeric", month: "short" }) : "not planned");
  async function paint() {
    const { status: code, data } = await api("GET", "/ui/api/schedule");
    if (code !== 200) { status.textContent = data.error; return; }
    repaint(byId("schedule"), ...(data.tasks.length ? [] : [el("li", { class: "quiet", text: "No tasks yet." })]), ...data.tasks.map((task) => el("li", {},
      el("div", {}, el("b", { text: task.title }), el("div", { class: "quiet", text: task.paused ? "Paused" : "Next: " + when(task.next) }), el("div", { text: task.prompt })),
      el("div", { class: "controls" }, button("Run now", "send", async () => { if (await post("run", { id: task.id })) status.textContent = "It starts when Apex is free. You find it under Code, and it waits there for your approval."; }), button(task.paused ? "Resume" : "Pause", task.paused ? "restore" : "stop", () => post(task.paused ? "resume" : "pause", { id: task.id })), sure("Delete", "trash", "Press again to delete", () => post("delete", { id: task.id }))))));
  }
  form.addEventListener("submit", async (event) => { event.preventDefault();
    const add = form.querySelector("[type=submit]");
    if (add.dataset.busy) return;      // a double click must not make two tasks
    add.dataset.busy = "1";
    setTimeout(() => { delete add.dataset.busy; }, 1500);
    const { weekday, date, ...task } = Object.fromEntries(new FormData(form));
    if (await post("add", { ...task, day: task.every === "weekly" ? weekday : task.every === "once" ? date : "" })) { form.reset(); days(); }
  });
  const days = () => { byId("day-week").hidden = form.every.value !== "weekly"; byId("day-once").hidden = form.every.value !== "once"; };
  form.every.addEventListener("change", days);
  days();
  paint();
}

/* ---------- settings ---------- */

function initSettings() {
  const root = document.documentElement;
  const mark = () => {
    document.querySelectorAll("[data-theme-choice]").forEach((node) => node.setAttribute("aria-pressed", String(node.dataset.themeChoice === (root.dataset.theme || "system"))));
    document.querySelectorAll("button[data-size]").forEach((node) => node.setAttribute("aria-pressed", String(node.dataset.size === (root.dataset.size || "normal"))));
    document.querySelectorAll("button[data-look]").forEach((node) => node.setAttribute("aria-pressed", String(node.dataset.look === (root.dataset.look || "glass"))));
  };
  document.querySelectorAll("button[data-look]").forEach((node) => node.addEventListener("click", () => { if (node.dataset.look === "solid") root.dataset.look = "solid"; else delete root.dataset.look; keep("apex.look", node.dataset.look); mark(); }));
  document.querySelectorAll("[data-theme-choice]").forEach((node) => node.addEventListener("click", () => {
    if (node.dataset.themeChoice === "system") delete root.dataset.theme; else root.dataset.theme = node.dataset.themeChoice;
    keep("apex.theme", node.dataset.themeChoice);
    mark();
  }));
  document.querySelectorAll("button[data-size]").forEach((node) => node.addEventListener("click", () => { root.dataset.size = node.dataset.size; keep("apex.size", node.dataset.size); mark(); }));
  mark();
  if (byId("sealed")) api("GET", "/ui/api/agent/chats").then(({ status, data }) => {
    byId("sealed").textContent = status !== 200 ? "Apex cannot check now how chats are saved." : data.sealed ? "Code chats are encrypted on this disk for your Windows account." : "Code chats are saved as normal files that only your account can read. They are not encrypted.";
  });
}

document.addEventListener("DOMContentLoaded", () => {
  for (const start of [initSide, initKeys, initContext, initOnPhone, initLatest, initUsage, initMode, initSwarmButton, initWelcome, initChats, initModels, initPill, initSetup, initSchedule, initSettings]) start();
  showLoad();
  setInterval(showLoad, LOAD_MS);
});
