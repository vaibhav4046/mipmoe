/* Chat with the local model through the gateway on this machine. The history stays in this browser. */
"use strict";

const CHAT_KEY = "apex_harness.chats";
const MAX_CHATS = 40;
const PAINT_MS = 60;
const NEAR_BOTTOM_PX = 140;
const START_COMMAND = "apex start";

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
  if (status === 0) return { text: "Apex does not answer. Start it again (double-click Start-Apex.cmd), then try again.", command: null };
  if (status === 401) return { text: SIGNED_OUT, command: null };
  if (status === 503 && error.type === "unavailable_error") return { text: "The engine loads the model now. Wait a moment, then try again.", command: null };
  if (status === 503 && error.type !== "apex_backend_self_referential") return { text: "No engine runs, so nothing can answer. Double-click Start-Apex.cmd, or run this command in a terminal. Then try again.", command: START_COMMAND };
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

function reasoningView(name = "Reasoning") {
  const text = el("div", { tabindex: "0" });
  const label = el("summary", { text: name });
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
      label.textContent = thinking ? name + ", in progress" : name;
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

/* ---------- the agent: the server runs it, this page shows each step and takes the answers ---------- */

const AGENT_POLL_MS = 600;
const AGENT_RETRY_MS = 3000;
const AGENT_IDLE_MS = 5000;     // a scheduled task or a phone can start a run while this page rests

// One step of the run. All text from the model and from files goes in as text, never as HTML.
function agentStep(event) {
  if (event.type === "user") {
    const turn = userTurn({ content: event.text });
    if (event.queued) turn.querySelector(".body").append(el("p", { class: "note small", text: "Sent while Apex worked. It reads this before its next step." }));
    return turn;
  }
  if (event.type === "assistant") {
    const prose = el("div", { class: "prose" });
    proseView(prose)(event.text || "");
    const thought = event.thought ? el("details", { class: "reasoning" }, el("summary", { text: "Thinking" }), el("div", { tabindex: "0", text: event.thought })) : null;
    const speed = event.written ? event.written + " tokens" + (event.tok_s ? ", " + event.tok_s.toFixed(0) + " tok/s" : "") : "";
    const foot = event.text ? el("div", { class: "foot" }, copyButton(event.text, "Copy"), speed ? el("span", { text: speed }) : null) : null;
    const calls = event.tools.length && !event.text ? el("p", { class: "note small", text: "Calls: " + event.tools.join(", ") }) : null;
    return el("article", { class: "turn model" }, el("h2", { class: "who", text: "Model" }), el("div", { class: "body" }, thought, prose, calls, foot));
  }
  if (event.type === "tool") {
    return el("details", { class: event.error ? "step bad" : "step" },
      el("summary", { text: (event.error ? "Failed: " : "") + event.label }), el("pre", { text: event.input }), el("pre", { text: event.output }), event.output ? copyButton(event.output, "Copy output") : null);
  }
  return el("p", { class: "note small", text: event.text });
}

// The whole call is on the page, and the buttons come after it. Nothing has the focus, so Enter cannot approve.
function approvalBox(pending, answer) {
  const yes = el("button", { type: "button", class: "primary" }, labelled("approve", "Approve"));
  const no = el("button", { type: "button" }, labelled("x", "Refuse"));
  yes.disabled = true;      // a click that was meant for something else must not approve
  setTimeout(() => { yes.disabled = false; }, 400);
  yes.addEventListener("click", () => answer(pending.id, true));
  no.addEventListener("click", () => answer(pending.id, false));
  const isChange = pending.tool === "edit_file" || pending.tool === "write_file";
  const text = isChange ? el("pre", {}, ...pending.text.split("\n").map((line) => el("span", { class: line.startsWith("+ ") ? "add" : line.startsWith("- ") ? "del" : "", text: line }))) : el("pre", { text: pending.text });
  return el("div", { class: "confirm approval", role: "group", "aria-label": "Approval" },
    el("p", { role: "alert", text: "The agent asks to " + ({ bash: "run a command", edit_file: "change a file", write_file: "write a file" }[pending.tool] || "use " + pending.tool) + ": " + pending.reason }),
    text, el("div", { class: "controls" }, yes, no));
}

// Steps in a row become one line that opens: "7 steps, 1 failed".
function addEvents(log, events) {
  for (const event of events) {
    const quiet = event.type === "assistant" && !event.text && event.tools.length > 0;      // it only used tools: its thoughts go to the steps
    if (quiet && !event.thought) continue;
    const node = quiet ? el("details", { class: "reasoning" }, el("summary", { text: "Thinking" }), el("div", { tabindex: "0", text: event.thought })) : agentStep(event);
    const last = log.lastElementChild;
    const ruled = event.type === "note" && /^Approved: /.test(event.text) && last && last.matches("details.steps");      // the step after it shows what was approved
    if (event.type !== "tool" && !quiet && !ruled) {
      if (last && last.matches("details.steps") && !last.dataset.touched) last.open = false;
      log.append(node);
      continue;
    }
    let group = last && last.matches("details.steps") ? last : null;
    if (!group) {
      group = el("details", { class: "steps", open: "" }, el("summary"));
      group.firstChild.addEventListener("click", () => { group.dataset.touched = "1"; });
      log.append(group);
    }
    group.append(node);
    const steps = group.querySelectorAll(":scope > .step");
    const failed = group.querySelectorAll(":scope > .step.bad").length;
    group.firstChild.textContent = !steps.length ? "Thinking" : steps.length + (steps.length === 1 ? " step" : " steps") + (failed ? ", " + failed + " failed" : "");
  }
}

// A question for a cloud model. Apex sends nothing: the person copies it and pastes the answer back.
function cloudBox(pending, answer) {
  const pasted = el("textarea", { rows: "6", placeholder: "Paste the answer of the cloud model here", "aria-label": "Answer of the cloud model" });
  const yes = el("button", { type: "button", class: "primary" }, labelled("approve", "Use this answer"));
  const no = el("button", { type: "button" }, labelled("x", "Do not send"));
  yes.addEventListener("click", () => { if (pasted.value.trim()) answer(pending.id, true, pasted.value); else pasted.focus(); });
  no.addEventListener("click", () => answer(pending.id, false));
  return el("div", { class: "confirm approval cloud", role: "group", "aria-label": "Question for a cloud model" },
    el("p", { text: "A question for a cloud model. Apex sends nothing. Read it, copy it into a cloud chat yourself, then paste the answer here." }),
    el("pre", { text: pending.text }), copyButton(pending.text, "Copy question"),
    el("p", { class: "note small", text: "Apex refused keys, email addresses, paths and text copied from your files. It cannot know that a name or a rephrased sentence is secret. Your reading is the real guard." }),
    pending.reason ? el("p", { class: "note small", text: pending.reason }) : null,
    pasted, el("div", { class: "controls" }, yes, no));
}

const agentTasks = (todos) => todos.map((todo) => el("li", {}, el("span", { class: "badge", "data-state": todo.status, text: todo.status }), el("span", { text: todo.content })));

function initAgent(root) {
  const at = (id) => document.getElementById("chat-" + id);
  const url = root.dataset.agent;
  const log = at("log");
  const input = at("input");
  const touch = window.matchMedia("(pointer: coarse)").matches;
  // the reply while the model writes it: the same view as a finished one, so that code has its box and Copy button
  const waiting = el("p", { class: "waiting" });
  const prose = el("div", { class: "prose" });
  const thinking = reasoningView("Thinking");
  const live = el("div", {}, thinking.node, prose, waiting);
  const kind = root.dataset.kind || "";      // chat | code | "" for the older page
  const paintLive = proseView(prose);
  let attached = [];      // paths of the files that go with the next message
  let listed = "";
  let chat = "";
  let next = 0;
  let asked = "";
  let timer = null;
  let sending = false;
  let lost = false;        // the last look got no answer
  let moved = false;       // the server has another chat open than this page
  let wasBusy = false;
  let settled = !kind;      // the first look brings the open chat to the mode of this page

  const say = (text, visible) => { at("status").textContent = text; at("status").classList.toggle("sr", !visible); };
  const toEnd = () => window.scrollTo({ top: document.documentElement.scrollHeight, behavior: "instant" });
  const nearEnd = () => window.innerHeight + window.scrollY > document.documentElement.scrollHeight - NEAR_BOTTOM_PX;
  const later = (ms) => { clearTimeout(timer); if (ms) timer = setTimeout(poll, ms); };

  async function post(action, body) {
    moved = false;
    try {
      const { status, data } = await api("POST", url + "/" + action, { ...(kind && { kind }), ...body });
      moved = Boolean(data && data.moved);
      if (!moved) say(status === 200 ? "" : data.error || "The request failed with HTTP " + status + ".", status !== 200);
      return status === 200;
    } catch (_) { say(failureText(0, null).text, true); return false; }
  }

  let shownLast = "";

  async function answer(id, approve, text) {
    at("approve").replaceChildren();
    await post("answer", { id, approve, text });
    input.focus({ preventScroll: true });
    asked = "";      // if the answer did not arrive, the next look shows the question again
    poll();
  }

  function paint(data) {
    const follow = nearEnd();
    if (data.chat !== chat) { chat = data.chat; next = 0; log.replaceChildren(); thinking.node.hidden = true; }
    const first = data.next - data.events.length;    // two looks can overlap: add each step once
    const fresh = data.events.slice(Math.max(0, next - first));
    next = Math.max(next, data.next);
    if (fresh.length) { if (live.parentNode) live.remove(); addEvents(log, fresh); }
    paintLive(data.partial);
    thinking.node.hidden = !data.thinking;
    if (data.thinking) thinking.paint({ reasoning: data.thinking, content: data.partial }, true);
    const time = data.seconds >= 5 ? " " + (data.seconds >= 60 ? Math.floor(data.seconds / 60) + " min " : "") + data.seconds % 60 + " s" : "";
    waiting.textContent = data.partial ? "" : data.pending ? "The agent waits for your answer." : (data.thinking ? "Thinking." : kind === "chat" ? "The model reads your message." : "The agent works.") + time;
    live.hidden = data.state === "idle";
    if (log.lastElementChild !== live) log.append(live);      // to move it each time would reset its scroll
    const question = data.pending ? data.pending.id : "";
    if (question !== asked) {
      asked = question;
      at("approve").replaceChildren(...(data.pending ? [(data.pending.kind === "cloud" ? cloudBox : approvalBox)(data.pending, answer)] : []));
    }
    if (kind) {      // another window is in front: the tab says when Apex needs the person
      const need = data.pending ? "Approve: " : data.state === "idle" && wasBusy && document.hidden ? "Done: " : document.hidden ? document.body.dataset.need || "" : "";
      if (need !== (document.body.dataset.need || "")) { document.body.dataset.need = need; document.title = need + (document.body.dataset.title || "Apex"); }
      if (wasBusy && data.state === "idle") say("Apex is done.", false);
      wasBusy = data.state !== "idle";
    }
    root.classList.toggle("working", data.state !== "idle" && !data.pending);
    root.dispatchEvent(new CustomEvent("apex:context", { detail: data }));
    root.dispatchEvent(new CustomEvent("apex:mode", { detail: data.mode }));
    at("tasks").replaceChildren(...agentTasks(data.todos));
    at("stop").hidden = data.state === "idle";
    at("send").disabled = data.state === "stopping";
    const seen = question + "|" + (data.partial || "") + "|" + (data.thinking || "");
    if (follow && (fresh.length || seen !== shownLast)) toEnd();     // a poll with nothing new leaves the scroll alone
    shownLast = seen;
    const now = data.chat + " " + (data.state === "idle") + " " + Boolean(data.next);
    if (now !== listed) { listed = now; listChats(); document.dispatchEvent(new CustomEvent("apex:chat", { detail: data.chat })); }
  }

  async function listChats() {
    try {
      const { status, data } = await api("GET", url + "/chats");
      if (status !== 200) return;
      at("saved").querySelector("ol").replaceChildren(...data.chats.map((saved) => {
        const button = el("button", { type: "button", class: "quiet" }, el("span", { text: saved.title || "Untitled" }));
        if (saved.id === chat) button.setAttribute("aria-current", "true");
        button.addEventListener("click", async () => { await post("open", { id: saved.id }); input.focus(); poll(); });
        return el("li", {}, button);
      }));
    } catch (_) { /* the next look at the agent reports a server that does not answer */ }
  }

  function showAttached() {
    at("files").replaceChildren(...attached.map((path) => {
      const remove = el("button", { type: "button", class: "quiet", "aria-label": "Do not send " + path }, svg("x"));
      remove.addEventListener("click", () => { attached = attached.filter((other) => other !== path); showAttached(); });
      return el("li", {}, el("span", { text: path }), remove);
    }));
  }

  async function attach(files) {
    for (const file of files) {
      say("Saving " + file.name, true);
      try {
        const response = await fetch(url + "/attach", { method: "POST", body: file, headers: { "Content-Type": "application/octet-stream", "X-File-Name": encodeURIComponent(file.name), ...(kind && { "X-Chat-Kind": kind }) } });
        const data = await response.json();
        if (!response.ok) { say(data.error && data.error.message || data.error || "The file was not saved.", true); return; }
        attached = [...attached, data.path];
        showAttached();
        say("");
      } catch (_) { say(failureText(0, null).text, true); return; }
    }
    input.focus();
  }

  async function poll() {
    clearTimeout(timer);
    try {
      const { status, data } = await api("GET", url + "?chat=" + encodeURIComponent(chat) + "&after=" + next);
      if (status !== 200) throw new Error("HTTP " + status);
      if (lost) { lost = false; say(""); }
      if (!settled) {
        const fresh = new URLSearchParams(location.search).has("new");
        settled = (data.kind === kind && !fresh) || data.state === "idle";
        if (settled && (data.kind !== kind || fresh)) {
          if (fresh) history.replaceState(null, "", location.pathname);
          if (await post("new")) return poll();
        }
        if (!settled) { say((data.kind === "code" ? "Code" : "Chat") + " still works on something. This page is ready when it ends.", true); return later(AGENT_RETRY_MS); }
        say("");
      }
      if (kind && chat && data.kind !== kind) {      // the other mode is open in another window: keep this conversation on the page
        say("Your other window works in " + (data.kind === "code" ? "Code" : "Chat") + " now. Send a message here to come back to this chat.", true);
        return later(AGENT_IDLE_MS);
      }
      paint(data);
      later(data.state === "idle" ? (kind ? AGENT_IDLE_MS : 0) : AGENT_POLL_MS);
    } catch (_) {
      lost = true;
      say(failureText(0, null).text, true);
      later(AGENT_RETRY_MS);
    }
  }

  const quick = at("quick");      // no thinking first; the choice is kept for the next visit
  let isQuick = false;
  try { isQuick = localStorage.getItem("apex-quick") === "1"; } catch (_) { /* storage is off */ }
  if (quick) {
    quick.setAttribute("aria-pressed", String(isQuick));
    quick.addEventListener("click", () => {
      isQuick = !isQuick;
      quick.setAttribute("aria-pressed", String(isQuick));
      try { localStorage.setItem("apex-quick", isQuick ? "1" : "0"); } catch (_) { /* the choice holds for this page */ }
    });
  }

  async function send() {
    const typed = input.value;
    const text = typed.trim();
    if (sending) return;
    if (!text) { if (attached.length) say("Write what to do with the files, then press Send.", true); return; }
    const files = attached;
    // the swarm takes the goal when its button is on; it cancels this event
    if (!root.dispatchEvent(new CustomEvent("apex:send", { cancelable: true, detail: { text, files } }))) return;
    sending = true;
    const check = (at("check") && at("check").value || "").trim();
    const message = { text: files.length ? text + "\n\nAttached files: " + files.join(", ") : text, ...(check && { check }), ...(isQuick && { quick: true }) };
    let sent = await post("send", { ...message, ...(kind && next && { chat }) });
    if (!sent && moved) sent = (await post("open", { id: chat })) && (await post("send", message));      // back to the chat that this page shows
    if (sent) {
      if (input.value.startsWith(typed)) input.value = input.value.slice(typed.length).trimStart();      // what was typed meanwhile stays
      attached = attached.filter((path) => !files.includes(path));
      showAttached();
    }
    sending = false;
    poll();
  }

  document.addEventListener("visibilitychange", () => { if (!document.hidden && document.body.dataset.need === "Done: ") { document.body.dataset.need = ""; document.title = document.body.dataset.title || "Apex"; } });
  input.addEventListener("keydown", (event) => {
    const own = log.querySelectorAll(".turn.user .said");
    if (event.key !== "ArrowUp" || input.value || !own.length) return;
    event.preventDefault();
    input.value = own[own.length - 1].textContent.replace(/\n\nAttached files: .*$/s, "");
  });
  input.addEventListener("paste", (event) => { const files = event.clipboardData ? [...event.clipboardData.files] : []; if (files.length) { event.preventDefault(); attach(files); } });
  root.addEventListener("apex:look", poll);
  root.addEventListener("apex:sent", () => { attached = []; showAttached(); });
  at("form").addEventListener("submit", (event) => { event.preventDefault(); send(); });
  input.addEventListener("keydown", (event) => {
    if (event.key !== "Enter" || event.shiftKey || event.isComposing || touch) return;
    event.preventDefault();
    send();
  });
  at("stop").addEventListener("click", async () => { await post("stop"); input.focus(); poll(); });
  at("new").addEventListener("click", async () => {
    if (await post("new")) { attached = []; showAttached(); }
    input.focus();
    poll();
  });
  at("attach").addEventListener("click", () => at("file").click());
  at("file").addEventListener("change", async () => { await attach([...at("file").files]); at("file").value = ""; });
  // on the whole page: a file dropped beside the box must not make the browser leave the chat to show it
  const hasFiles = (event) => Boolean(event.dataTransfer) && [...event.dataTransfer.types].includes("Files");
  window.addEventListener("dragover", (event) => { if (hasFiles(event)) { event.preventDefault(); root.classList.add("dropping"); } });
  window.addEventListener("dragleave", (event) => { if (!event.relatedTarget) root.classList.remove("dropping"); });
  window.addEventListener("drop", (event) => {
    if (!hasFiles(event)) return;
    event.preventDefault();
    root.classList.remove("dropping");
    attach([...event.dataTransfer.files]);
  });
  poll();
  if (!touch) input.focus({ preventScroll: true });
}

function initChat() {
  const root = document.getElementById("chat");
  if (!root) return;
  if (root.dataset.agent) return initAgent(root);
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
