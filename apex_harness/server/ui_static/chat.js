/* Chat with the local model through the gateway on this machine. The history stays in this browser. */
"use strict";

const CHAT_KEY = "apex_harness.chats";
const MAX_CHATS = 40;
const PAINT_MS = 60;
const NEAR_BOTTOM_PX = 140;
const START_COMMAND = "apex serve --mode fast --run";

/* ---------- pure parts ---------- */

// Feed it text chunks as they arrive; it returns the JSON events of the lines that are complete.
function sseReader() {
  let rest = "";
  return (chunk) => {
    const lines = (rest + chunk).split("\n");
    rest = lines.pop();
    const events = [];
    for (const line of lines) {
      if (!line.startsWith("data:")) continue;
      try { events.push(JSON.parse(line.slice(5))); } catch (_) { /* [DONE], or a line that is not JSON */ }
    }
    return events.filter((event) => event && typeof event === "object");
  };
}

// Only numbers that the engine reported. The page never times anything itself.
function statsText(timings, usage) {
  const count = (timings && timings.predicted_n) || (usage && usage.completion_tokens) || 0;
  const rate = timings && count > 1 ? timings.predicted_per_second : 0;
  const parts = [];
  if (Number.isFinite(rate) && rate > 0) parts.push(rate.toFixed(1) + " tok/s");
  if (count) parts.push(count.toLocaleString("en-US") + (count === 1 ? " token" : " tokens"));
  return parts.join(", ");
}

function failureText(status, data) {
  const error = (data && data.error) || {};
  const message = typeof error === "string" ? error : error.message;
  if (status === 0) return { text: "The Apex server does not answer. Check that `apex ui` still runs, then try again.", command: null };
  if (status === 401) return { text: SIGNED_OUT, command: null };
  if (status === 503 && error.type === "unavailable_error") return { text: "The engine loads the model now. Wait a moment, then try again.", command: null };
  if (status === 503 && error.type !== "apex_backend_self_referential") return { text: "No engine runs, so nothing can answer. Start one in a terminal, then try again.", command: START_COMMAND };
  if (error.type === "apex_policy_denied") return { text: "Your agent policy refused this request: " + message + ". This page has no agent name, so the policy treats it as `anonymous`. To allow it, add a manifest for that name with `apex governance policy-add`.", command: null };
  return { text: message || "The request failed with HTTP " + status + ".", command: null };
}

// What the engine reads: finished text only. Questions without an answer join the next question.
function promptMessages(messages) {
  const sent = [];
  for (const { role, content } of messages) {
    const last = sent[sent.length - 1];
    if (!content) continue;
    if (last && last.role === role) sent[sent.length - 1] = { role, content: last.content + "\n\n" + content };
    else sent.push({ role, content });
  }
  return sent;
}

/* ---------- storage ---------- */

function readChats() {
  try {
    const chats = JSON.parse(localStorage.getItem(CHAT_KEY) || "[]");
    return Array.isArray(chats) ? chats.filter((chat) => chat && chat.id && Array.isArray(chat.messages)) : [];
  } catch (_) { return []; }
}

// Reads first, so that a second tab does not lose its chats. False when the browser refuses to store.
function saveChat(chat) {
  const chats = [chat, ...readChats().filter((other) => other.id !== chat.id)].slice(0, MAX_CHATS);
  try { localStorage.setItem(CHAT_KEY, JSON.stringify(chats)); return true; } catch (_) { return false; }
}

const newChat = () => ({ id: String(Date.now()) + Math.random().toString(36).slice(2, 7), title: "", messages: [] });

/* ---------- views ---------- */

function failureNotice(failure, retry) {
  const body = el("div", {}, el("p", { text: failure.text }));
  if (failure.command) body.append(commandLine(failure.command));
  if (retry) {
    const again = el("button", { type: "button" }, labelled("restore", "Try again"));
    again.addEventListener("click", retry);
    body.append(el("div", { class: "controls" }, again));
  }
  return el("div", { class: "notice bad", role: "alert" }, svg("alert"), body);
}

function reasoningView() {
  const text = el("div", { tabindex: "0" });
  const label = el("summary", { text: "Reasoning" });
  const node = el("details", { class: "reasoning", hidden: "" }, label, text);
  let touched = false;
  label.addEventListener("click", () => { touched = true; });
  return {
    node,
    paint(reply, running) {
      if (!reply.reasoning) return;
      const thinking = running && !reply.content;
      const follow = text.scrollHeight - text.scrollTop - text.clientHeight < 40;
      node.hidden = false;
      if (!touched) node.open = thinking; // open while the model reasons, closed when the answer starts
      label.textContent = thinking ? "Reasoning, in progress" : "Reasoning";
      if (text.textContent !== reply.reasoning) text.textContent = reply.reasoning;
      if (thinking && follow) text.scrollTop = text.scrollHeight;
    },
  };
}

function userTurn(message) {
  return el("article", { class: "turn user" }, el("h2", { class: "who", text: "You" }), el("div", { class: "body" }, el("div", { class: "said", text: message.content })));
}

function modelTurn(reply, retry) {
  const reasoning = reasoningView();
  const waiting = el("p", { class: "waiting", text: "Waiting for the model" });
  const prose = el("div", { class: "prose" });
  const foot = el("div", { class: "foot" });
  const failed = el("div");
  const paintProse = proseView(prose);
  const node = el("article", { class: "turn model" }, el("h2", { class: "who", text: "Model" }), el("div", { class: "body" }, reasoning.node, waiting, prose, foot, failed));
  const paint = (running) => {
    node.setAttribute("aria-busy", String(running));
    waiting.hidden = !running || Boolean(reply.content || reply.reasoning);
    reasoning.paint(reply, running);
    paintProse(reply.content || "");
    foot.replaceChildren(...[reply.stats, reply.note].filter(Boolean).map((text) => el("span", { text })));
    failed.replaceChildren(...(reply.failure ? [failureNotice(reply.failure, retry)] : []));
  };
  return { node, paint };
}

/* ---------- the page ---------- */

async function readAnswer(response, reply, changed) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const feed = sseReader();
  let timings = null;
  let usage = null;
  let finish = null;
  for (let step = await reader.read(); !step.done; step = await reader.read()) {
    for (const event of feed(decoder.decode(step.value, { stream: true }))) {
      if (event.error) reply.failure = failureText(200, event);
      timings = event.timings || timings;
      usage = event.usage || usage;
      const choice = (event.choices || [])[0] || {};
      const delta = choice.delta || {};
      finish = choice.finish_reason || finish;
      reply.reasoning += delta.reasoning_content || "";
      reply.content += delta.content || "";
    }
    changed();
  }
  reply.stats = statsText(timings, usage);
  if (finish === "length") reply.note = "The answer reached the token limit.";
  else if (!reply.content && !reply.failure) reply.note = "The model sent no answer text.";
}

function initChat() {
  const root = document.getElementById("chat");
  if (!root) return;
  const at = (id) => document.getElementById("chat-" + id);
  const log = at("log");
  const input = at("input");
  const touch = window.matchMedia("(pointer: coarse)").matches;
  let chat = readChats()[0] || newChat();
  let run = null; // the one answer in progress: { controller, chat }

  const say = (text, visible) => { at("status").textContent = text; at("status").classList.toggle("sr", !visible); };
  const store = (changed) => { if (!saveChat(changed)) say("This chat is not saved: the browser storage is full or blocked.", true); };
  const toEnd = () => window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "instant" });
  const nearEnd = () => window.innerHeight + window.scrollY > document.documentElement.scrollHeight - NEAR_BOTTOM_PX;

  function showRunning() {
    at("send").hidden = Boolean(run);
    at("stop").hidden = !run;
  }

  function showSaved() {
    const chats = readChats();
    at("saved").querySelector("summary").textContent = chats.length ? "Saved chats (" + chats.length + ")" : "Saved chats";
    at("clear").hidden = !chats.length;
    at("saved").querySelector("ol").replaceChildren(...chats.map((saved) => {
      const button = el("button", { type: "button", class: "quiet" }, el("span", { text: saved.title || "Untitled" }));
      if (saved.id === chat.id) button.setAttribute("aria-current", "true");
      button.addEventListener("click", () => { if (saved.id !== chat.id) open(saved); });
      return el("li", {}, button);
    }));
  }

  function show() {
    log.replaceChildren(...chat.messages.map((message, i) => {
      if (message.role === "user") return userTurn(message);
      const view = modelTurn(message, i === chat.messages.length - 1 ? retry : null);
      view.paint(false);
      return view.node;
    }));
    if (!chat.messages.length) showEmpty();
    showSaved();
  }

  async function showEmpty() {
    const state = el("div", { text: "Your text goes to the model on this computer and to nothing else." });
    const empty = el("div", { class: "empty" }, svg("chat"), el("div", {}, el("b", { text: "No messages yet" }), state));
    log.replaceChildren(empty);
    try {
      const { status, data } = await api("GET", "/ui/api/telemetry");
      const backend = data.backend || {};
      if (status !== 200 || !empty.isConnected || (backend.reachable && backend.status_code === 200)) return;
      const failure = failureText(503, backend.reachable ? { error: { type: "unavailable_error" } } : null);
      empty.after(failureNotice(failure, null));
    } catch (_) { /* the page works without this hint: sending reports the same problem */ }
  }

  function stop() { if (run) run.controller.abort(); }

  function open(next) {
    stop();
    chat = next;
    show();
    toEnd();
    input.focus();
  }

  function retry() {
    while (chat.messages.length && chat.messages[chat.messages.length - 1].role !== "user") chat.messages.pop();
    show();
    answer();
  }

  async function answer() {
    const mine = { controller: new AbortController(), chat };
    const reply = { role: "assistant", content: "", reasoning: "", stats: "", note: "", failure: null };
    const body = { messages: promptMessages(chat.messages), stream: true, stream_options: { include_usage: true } };
    const view = modelTurn(reply, retry);
    let timer = null;
    const paint = (running) => {
      const follow = nearEnd();
      view.paint(running);
      if (follow && view.node.isConnected) toEnd();
    };
    const changed = () => { if (!timer) timer = setTimeout(() => { timer = null; paint(true); }, PAINT_MS); };
    run = mine;
    chat.messages.push(reply);
    log.append(view.node);
    showRunning();
    say("The model writes an answer.");
    view.paint(true);
    toEnd();
    try {
      const response = await fetch(root.dataset.endpoint, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: mine.controller.signal });
      if (response.status === 401) location.reload();
      if (response.ok) await readAnswer(response, reply, changed);
      else reply.failure = failureText(response.status, await response.json().catch(() => null));
    } catch (_) {
      if (mine.controller.signal.aborted) reply.note = "Stopped.";
      else reply.failure = failureText(0, null);
    }
    clearTimeout(timer);
    paint(false);
    if (run === mine) run = null;
    showRunning();
    if (readChats().some((saved) => saved.id === mine.chat.id)) store(mine.chat); // not after "Clear all chats"
    say(reply.failure ? "The request failed." : reply.note || "The answer is complete.");
  }

  function send() {
    const text = input.value.trim();
    if (!text || run) return;
    if (!chat.messages.length) { log.replaceChildren(); chat.title = text.replace(/\s+/g, " ").slice(0, 80); }
    const message = { role: "user", content: text };
    chat.messages.push(message);
    log.append(userTurn(message));
    input.value = "";
    store(chat);
    showSaved();
    answer();
  }

  at("form").addEventListener("submit", (event) => { event.preventDefault(); send(); });
  input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing || touch) return;
    event.preventDefault();
    send();
  });
  at("stop").addEventListener("click", () => { stop(); input.focus(); });
  at("new").addEventListener("click", () => open(newChat()));
  at("clear").addEventListener("click", () => {
    confirmBox(at("saved").querySelector(".out"), {
      label: "Confirm clear", icon: "trash", lines: ["Delete all saved chats?", "This cannot be undone."], opener: at("clear"),
      run: () => { stop(); localStorage.removeItem(CHAT_KEY); at("saved").querySelector(".out").replaceChildren(); open(newChat()); },
    });
  });
  window.addEventListener("pagehide", () => { if (run) saveChat(run.chat); });

  at("saved").open = window.matchMedia("(min-width: 1181px)").matches;
  show();
  if (chat.messages.length) toEnd();
  if (!touch) input.focus({ preventScroll: true });
}

document.addEventListener("DOMContentLoaded", initChat);
