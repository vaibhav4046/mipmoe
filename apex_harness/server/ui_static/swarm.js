/* Starts and watches one team: a planner, its workers, the log, the report and the diff. */
"use strict";

const POLL_MS = 1500;
const ACTIVE_STATES = ["planning", "working", "reviewing"];
const PHASES = ["planning", "working", "reviewing", "done"];
const STATE_WORDS = { idle: "Idle", planning: "Planning", working: "Working", reviewing: "Reviewing", done: "Done", failed: "Failed", stopped: "Stopped" };
// task state -> [badge tone, icon]
const TASK_LOOKS = { waiting: ["", "clock"], running: ["live", "test"], checking: ["live", "list"], done: ["ok", "check"], failed: ["err", "x"] };

/* ---------- pure parts ---------- */

const shouldPoll = (state, hidden) => !hidden && ACTIVE_STATES.includes(state);
const speedLabel = (state) => (state === "planning" || state === "reviewing" ? "Planner speed, one stream" : "Swarm aggregate");
const canApply = (s) => Boolean((s.state === "done" || s.state === "failed") && s.diff && !s.applied);

function elapsed(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const two = (n) => String(n).padStart(2, "0");
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor(total / 60) % 60;
  return hours ? hours + ":" + two(minutes) + ":" + two(total % 60) : minutes + ":" + two(total % 60);
}

// Counts the lines of each hunk, so that a removed line such as "-- note" is not taken for a file header.
function diffLines(diff) {
  let old = 0;
  let now = 0;
  return diff.replace(/\n$/, "").split("\n").map((text) => {
    const hunk = /^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@/.exec(text);
    if (hunk) {
      old = Number(hunk[1] || 1);
      now = Number(hunk[2] || 1);
      return { kind: "hunk", text };
    }
    if (old > 0 || now > 0) {
      if (text[0] === "-") { old--; return { kind: "del", text }; }
      if (text[0] === "+") { now--; return { kind: "add", text }; }
      if (text[0] !== "\\") { old--; now--; }
      return { kind: "", text };
    }
    return { kind: text.startsWith("--- ") || text.startsWith("+++ ") ? "file" : "", text };
  });
}

const diffFileCount = (diff) => diffLines(diff).filter((line) => line.kind === "file" && line.text.startsWith("+++ ")).length;

function checkText(s) {
  if (!s.check) return "none given";
  const result = s.check_ok === true ? "passed" : s.check_ok === false ? "failed" : "not run yet";
  return result + ": " + s.check;
}

// What a person must know before the changes go into the real folder.
function applyDoubts(s) {
  const doubts = [];
  if (s.state === "failed") doubts.push("The review did not accept this result.");
  if (s.check && s.check_ok !== true) doubts.push("The check did not pass: " + s.check);
  if (!s.check) doubts.push("No check command ran on this result.");
  return doubts;
}

/* ---------- views ---------- */

function taskBadge(state) {
  const [tone, ico] = Object.hasOwn(TASK_LOOKS, state) ? TASK_LOOKS[state] : ["", "info"];
  return el("span", { class: "badge " + tone }, labelled(ico, state));
}

const fileList = (files) => (files && files.length ? el("span", { class: "files", text: files.join(", ") }) : null);

function laneView(task) {
  return el("li", {}, taskBadge(task.state), el("h3", { text: task.title }), fileList(task.files));
}

function taskView(task, titles) {
  const waits = task.state === "waiting" ? (task.after || []).map((id) => titles.get(id) || id) : [];
  return el("li", {}, taskBadge(task.state), el("div", {},
    el("b", { text: task.title }), fileList(task.files),
    waits.length ? el("p", { text: "Waits for: " + waits.join(", ") }) : null,
    task.summary ? el("p", { text: task.summary }) : null));
}

function emptyLane(state) {
  const text = state === "working" ? "No worker is active at this moment." : "No worker is active. Workers appear here while they do a task.";
  return el("li", { class: "none", text });
}

function initSwarm() {
  const root = document.getElementById("swarm");
  if (!root) return;
  const at = (id) => document.getElementById("swarm-" + id);
  const cell = (name) => root.querySelector('[data-s="' + name + '"]');
  const fields = ["goal", "folder", "check", "planner-mode", "worker-mode"].map(at);
  const paintReport = proseView(at("report"));
  let current = { state: "idle" };
  let timer = null;
  let turn = 0; // only the newest request may paint
  let suggested = "";
  let lost = false; // the last poll failed
  const painted = {};

  const notice = (text, command) => at("notice").replaceChildren(...(text
    ? [el("div", { class: "notice bad" }, svg("alert"), el("div", {}, el("p", { text: tilde(text) }), command ? commandLine(command) : null))] : []));

  // Paints a part again only when its data changed: no lost selection, no needless work every 1.5 s.
  function part(name, data, paint) {
    const key = JSON.stringify(data);
    if (painted[name] === key) return;
    painted[name] = key;
    paint();
  }

  function showPlanner(s) {
    const busy = ACTIVE_STATES.includes(s.state);
    const word = Object.hasOwn(STATE_WORDS, s.state) ? STATE_WORDS[s.state] : s.state;
    if (cell("state").textContent !== word) { cell("state").textContent = word; at("status").textContent = "Swarm: " + word; }
    at("planner").setAttribute("aria-busy", String(busy));
    cell("what").textContent = s.goal ? s.goal + "\nFolder: " + tilde(s.folder || "not stated") : "No run yet. Give a goal and a folder, then start.";
    cell("numbers").hidden = s.state === "idle";
    cell("elapsed").textContent = elapsed(s.elapsed_s);
    cell("speed-label").textContent = speedLabel(s.state);
    cell("speed").textContent = Number.isFinite(s.tok_s) ? s.tok_s.toFixed(1) : NODATA;
    cell("model").textContent = s.phase_model || "none";
    cell("check").textContent = checkText(s);
    const now = PHASES.indexOf(s.state);
    root.querySelectorAll("[data-phase]").forEach((item, i) => {
      item.dataset.at = i < now ? "past" : "";
      if (i === now) item.setAttribute("aria-current", "step");
      else item.removeAttribute("aria-current");
    });
  }

  function showLog(entries) {
    const log = at("log");
    const follow = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
    log.replaceChildren(...entries.map((line) => el("li", {}, el("time", { text: line.at }), el("span", { text: tilde(line.text) }))));
    if (follow) log.scrollTop = log.scrollHeight;
  }

  function showDiff(diff) {
    at("diff-panel").hidden = !diff;
    at("diff").replaceChildren(...(diff ? diffLines(diff).map((line) => el("span", { class: line.kind, text: line.text || " " })) : []));
  }

  function show(s) {
    current = s;
    const busy = ACTIVE_STATES.includes(s.state);
    const tasks = s.tasks || [];
    const entries = s.log || [];
    const active = tasks.filter((t) => t.state === "running" || t.state === "checking");
    showPlanner(s);
    fields.forEach((field) => { field.disabled = busy; });
    at("form").classList.toggle("running", busy); // the planner below shows the goal, folder and check
    document.getElementById("h-goal").textContent = busy ? "Run in progress" : "New run";
    at("start").hidden = busy;
    at("stop").hidden = !busy;
    part("lanes", [active, s.state], () => at("lanes").replaceChildren(...(active.length ? active.map(laneView) : [emptyLane(s.state)])));
    part("tasks", tasks, () => {
      const titles = new Map(tasks.map((t) => [t.id, t.title]));
      at("tasks-panel").hidden = !tasks.length;
      at("tasks").replaceChildren(...tasks.map((t) => taskView(t, titles)));
    });
    part("log", entries, () => { at("log-panel").hidden = !entries.length; showLog(entries); });
    part("report", s.report, () => { at("report-panel").hidden = !s.report; paintReport(tilde(s.report || "")); });
    part("diff", s.diff, () => showDiff(s.diff));
    at("apply").hidden = !canApply(s);
    if (s.applied && !at("apply-out").childElementCount) at("apply-out").replaceChildren(result(true, "These changes are in the folder."));
    if (busy) at("apply-out").replaceChildren();
  }

  const result = (ok, text) => el("div", { class: "result " + (ok ? "ok" : "bad") }, svg(ok ? "check-circle" : "x-circle"), document.createTextNode(tilde(text)));

  const reasonOf = (reply) => (reply.status === 404
    ? "This server has no swarm API (HTTP 404). Update Apex, then start the server again."
    : (reply.data && (reply.data.error || reply.data.detail)) || "The request failed with HTTP " + reply.status + ".");

  async function call(method, path, body) {
    try { return await api(method, root.dataset.endpoint + path, body); }
    catch (_) { return { status: 0, data: { error: "The Apex server does not answer. The page tries again while a run is active." } }; }
  }

  async function refresh() {
    clearTimeout(timer);
    const mine = ++turn;
    const reply = await call("GET", "");
    if (mine !== turn) return;
    if (reply.status === 200) {
      if (lost) notice("");
      show(reply.data);
    } else {
      notice(String(reasonOf(reply)));
      if (reply.status === 404) at("start").disabled = true;
    }
    lost = reply.status !== 200;
    if (shouldPoll(current.state, document.hidden)) timer = setTimeout(refresh, POLL_MS);
  }

  async function order(button, path, body) {
    button.disabled = true;
    notice("");
    const reply = await call("POST", path, body);
    button.disabled = false;
    if (reply.status !== 200 || reply.data.ok === false) { notice(String(reasonOf(reply))); return false; }
    await refresh();
    return true;
  }

  at("form").addEventListener("submit", (event) => {
    event.preventDefault();
    order(at("start"), "/start", {
      goal: at("goal").value.trim(), folder: at("folder").value.trim(), check: at("check").value.trim(),
      planner: at("planner-mode").value, worker: at("worker-mode").value,
    });
  });
  at("stop").addEventListener("click", () => order(at("stop"), "/stop", {}));

  // Suggests the usual test command. It never replaces words that the person typed or removed.
  at("folder").addEventListener("change", async () => {
    const folder = at("folder").value.trim();
    if (!folder || at("check").value !== suggested) return;
    const reply = await call("POST", "/check", { folder });
    if (reply.status !== 200 || at("check").value !== suggested || at("folder").value.trim() !== folder || at("check").disabled) return;
    suggested = String(reply.data.check || "");
    at("check").value = suggested;
  });

  at("apply").addEventListener("click", () => {
    const files = diffFileCount(current.diff || "");
    confirmBox(at("apply-out"), {
      label: "Confirm apply", icon: "check", opener: at("apply"),
      lines: ["Write " + files + (files === 1 ? " changed file" : " changed files") + " to " + tilde(current.folder || "the folder") + "?", ...applyDoubts(current)],
      run: async () => {
        const reply = await call("POST", "/apply", {});
        const ok = reply.status === 200 && reply.data.ok !== false;
        const names = (ok && reply.data.files) || [];
        at("apply-out").replaceChildren(result(ok, ok ? "Applied" + (names.length ? ": " + names.join(", ") : ".") : String(reasonOf(reply))));
        if (ok) refresh();
      },
    });
  });

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) clearTimeout(timer);
    else if (ACTIVE_STATES.includes(current.state)) refresh();
  });
  refresh();
}

document.addEventListener("DOMContentLoaded", initSwarm);
