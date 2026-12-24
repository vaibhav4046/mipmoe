/* Apex Control Center client. Same-origin only; builds DOM with textContent and SVG use references. */
"use strict";

const NODATA = "-";
const SIGNED_OUT = "Your session ended. Start Apex again (double-click Start-Apex.cmd): it opens a new page. Or run `apex auth login-link` in a terminal and open its link.";

// Show the user's home directory as ~ so pages and screenshots carry no machine-specific path.
function tilde(text) {
  const home = (document.getElementById("main") || { dataset: {} }).dataset.home || "";
  if (home.length < 4 || text == null) return text;
  return String(text).split(home).join("~").split(home.replace(/\\/g, "/")).join("~");
}

function el(tag, props, ...kids) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else node.setAttribute(key, value);
  }
  for (const kid of kids) if (kid != null) node.append(kid);
  return node;
}

function svg(name) {
  const ns = "http://www.w3.org/2000/svg";
  const node = document.createElementNS(ns, "svg");
  node.setAttribute("class", "ic");
  node.setAttribute("aria-hidden", "true");
  node.setAttribute("focusable", "false");
  const use = document.createElementNS(ns, "use");
  use.setAttribute("href", "#i-" + name);
  node.append(use);
  return node;
}

function labelled(name, text) {
  const frag = document.createDocumentFragment();
  frag.append(svg(name), document.createTextNode(text));
  return frag;
}

// Some refusals carry `error` as {type, message}. The pages show words, so this makes it one string.
function errorWords(status, data) {
  if (status === 401) return { ...data, ok: false, error: SIGNED_OUT };
  return data && data.error && data.error.message ? { ...data, error: data.error.message } : data;
}

async function api(method, url, body) {
  const init = { method, headers: { Accept: "application/json" } };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  let response;
  try { response = await fetch(url, init); } catch (_) { return { status: 0, data: { ok: false, error: "Apex does not answer. Start it again." } }; }
  if (response.status === 401) location.reload();     // the session ended: the reload shows the sign-in page
  let data = null;
  try { data = await response.json(); } catch (_) { data = { ok: false, error: "non-JSON reply, HTTP " + response.status }; }
  return { status: response.status, data: errorWords(response.status, data) };
}

// The second, explicit step before anything is written. `lines` are texts or nodes; Cancel returns the focus to `opener`.
function confirmBox(out, { label, icon, lines, opener, run }) {
  const go = el("button", { class: "danger", type: "button" }, labelled(icon, label));
  const cancel = el("button", { type: "button" }, labelled("x", "Cancel"));
  const box = el("div", { class: "confirm", role: "group", "aria-label": label });
  for (const line of lines) box.append(typeof line === "string" ? el("p", { text: line }) : line);
  box.append(el("div", { class: "controls" }, go, cancel));
  out.replaceChildren(box);
  go.focus();
  cancel.addEventListener("click", () => { out.replaceChildren(); if (opener) opener.focus(); });
  go.addEventListener("click", async () => {
    go.disabled = cancel.disabled = true;
    try { await run(); } finally { go.disabled = cancel.disabled = false; }
  });
}

/* ---------- tokenomics ---------- */

const fmt = {
  fixed: (digits) => (v) => Number(v).toFixed(digits),
  bytes: (v) => (v / 1e9).toFixed(3),
  int: (v) => Math.round(v).toLocaleString("en-US"),
};

// Each spec: value (or null), formatter, note when present, note when null.
function tokenomicsSpecs(d) {
  const gpu = d.gpu || {};
  const mem = d.memory || {};
  const abt = d.active_bytes_per_token || {};
  const cost = d.estimated_cloud_savings || {};
  const single = d.single_stream_tok_s || {};
  const swarm = d.swarm_aggregate_tok_s || {};
  const ttft = d.ttft_s || {};
  return {
    single: [single.median, fmt.fixed(2), "median of " + single.runs + " non-overlapping request(s), end to end", "no non-overlapping request served through this gateway yet"],
    swarm: [swarm.value, fmt.fixed(2), "overlapping requests: " + swarm.requests, "no overlapping requests served yet"],
    ttft: [ttft.median, fmt.fixed(3), "streaming requests only, runs: " + ttft.runs, "no streaming request served yet"],
    abt: [abt.value, fmt.bytes, "ESTIMATE for " + abt.model + ": file bytes x active/total params", "registry has no local variant to estimate from"],
    cache: [d.prefix_cache_hit_pct, fmt.fixed(1), "upstream-reported cached prompt tokens / prompt tokens", "backend has not reported prefix-cache usage yet"],
    vram: [gpu.vram_used_mib, fmt.int, "of " + (gpu.vram_total_mib != null ? fmt.int(gpu.vram_total_mib) : NODATA) + " MiB (" + (gpu.source || "no source") + ")", "nvidia-smi not available"],
    spill: [gpu.shared_gpu_spill_mib, fmt.int, "Windows shared GPU memory in use, all adapters", "counter unreadable (non-Windows or typeperf failed)"],
    ram: [mem.ram_used_gib, fmt.fixed(2), "of " + (mem.ram_total_gib != null ? mem.ram_total_gib : NODATA) + " GiB", "psutil not available"],
    pagefile: [mem.pagefile_used_gib, fmt.fixed(2), "pagefile in use now (a level, not a delta)", "psutil not available"],
    temp: [gpu.gpu_temp_c, fmt.fixed(0), "nvidia-smi temperature.gpu", "nvidia-smi not available"],
    saved: [cost.estimated_usd, fmt.fixed(4), "ESTIMATE ONLY, placeholder price table: " + ((cost.price_table || {}).name || "unknown"), "no tokens counted yet"],
  };
}

function paintTokenomics(root, d) {
  const specs = tokenomicsSpecs(d);
  for (const [key, [value, format, note, empty]] of Object.entries(specs)) {
    const num = root.querySelector('[data-f="' + key + '"]');
    const why = root.querySelector('[data-why="' + key + '"]');
    if (!num) continue;
    const has = value !== null && value !== undefined;
    num.textContent = has ? format(value) : NODATA;
    num.classList.toggle("nodata", !has);
    if (why) why.textContent = has ? note : "no data yet: " + empty;
  }
  const gpu = d.gpu || {};
  const vm = root.querySelector('[data-meter="vram"]');
  if (vm) vm.value = gpu.vram_used_pct != null ? gpu.vram_used_pct : 0;
  const mem = d.memory || {};
  const rm = root.querySelector('[data-meter="ram"]');
  if (rm) rm.value = mem.ram_total_gib ? (100 * mem.ram_used_gib) / mem.ram_total_gib : 0;
  const stamp = root.querySelector("[data-stamp]");
  if (stamp) stamp.textContent = "requests seen " + d.requests_seen + " / updated " + new Date().toLocaleTimeString();
  const label = root.querySelector("[data-estimate-label]");
  if (label && d.estimated_cloud_savings) label.textContent = d.estimated_cloud_savings.label;
}

function initTokenomics() {
  const root = document.getElementById("tokenomics");
  if (!root) return;
  let timer = null;
  const tick = async () => {
    try {
      const { status, data } = await api("GET", root.dataset.endpoint);
      if (status !== 200) throw new Error((data && data.error) || "HTTP " + status);
      paintTokenomics(root, data);
      root.querySelector("[data-status]").textContent = "";
    } catch (err) {
      root.querySelector("[data-status]").textContent = "tokenomics endpoint unreachable: " + err.message;
    }
  };
  const schedule = () => { clearInterval(timer); if (!document.hidden) timer = setInterval(tick, 4000); };
  document.addEventListener("visibilitychange", () => { schedule(); if (!document.hidden) tick(); });
  tick();
  schedule();
}

/* ---------- connectors ---------- */

function kvList(pairs) {
  const list = el("dl", { class: "kv" });
  for (const [k, v] of pairs) if (v) list.append(el("dt", { text: k }), el("dd", { text: tilde(String(v)) }));
  return list;
}

function currentMode(card) {
  const select = card.querySelector("select[name=mode]");
  return select ? select.value : null;
}

function setBusy(card, busy) {
  card.setAttribute("aria-busy", String(busy));
  card.querySelectorAll("button").forEach((b) => { b.disabled = busy; });
}

function showResult(card, ok, message, rows, diff) {
  const out = card.querySelector(".out");
  out.replaceChildren();
  const box = el("div", { class: "result " + (ok ? "ok" : "bad") }, el("div", {}, svg(ok ? "check-circle" : "x-circle"), document.createTextNode(tilde(message))), kvList(rows || []));
  if (diff) box.append(el("pre", { text: tilde(diff) }));
  out.append(box);
}

function refreshCard(card, info) {
  const block = card.querySelector('.modeinfo[data-mode="' + info.mode + '"]');
  if (!block) return;
  const state = info.partial ? "partial" : info.connected ? "connected" : "idle";
  block.dataset.state = state;
  if (!block.hidden) card.dataset.state = state;
  const badge = block.querySelector("[data-badge]");
  badge.textContent = info.connected === null ? "copy-paste" : info.partial ? "partial" : info.connected ? "connected" : "not connected";
  badge.className = "badge " + (info.connected ? "ok" : info.partial ? "warn" : "");
  const newest = (info.backups || []).slice(-1)[0];
  block.querySelector("[data-bak]").textContent = newest ? "newest .bak: " + tilde(newest) : "no .bak yet";
}

function showMode(card, mode) {
  card.querySelectorAll(".modeinfo").forEach((block) => {
    block.hidden = block.dataset.mode !== mode;
    if (!block.hidden) { card.dataset.state = block.dataset.state; card.dataset.kind = block.dataset.kind; }
  });
  card.querySelector(".out").replaceChildren();
}

async function runAction(card, action, mode, opener) {
  const app = card.dataset.app;
  const url = "/ui/api/apps/" + encodeURIComponent(app) + "/" + action;
  setBusy(card, true);
  try {
    const first = await api("POST", url, { mode, confirm: false });
    if (first.status !== 409) { showReply(card, action, first); return; }
    askConfirm(card, action, mode, url, first.data, opener);
  } finally { setBusy(card, false); }
}

function askConfirm(card, action, mode, url, preview, opener) {
  const verb = { connect: "Write config", disconnect: "Remove Apex settings", restore: "Restore the newest .bak" }[action];
  const files = (preview.files || []).filter((f) => f.changed).map((f) => f.path);
  const lines = [verb + "?"];
  if (action === "connect") lines.push("A timestamped .bak of each changed file is written first.");
  if (action === "restore") lines.push("The current file is copied to .pre-restore.<timestamp> if it differs from the backup.");
  lines.push(files.length ? el("p", { class: "mono", text: tilde("Changes: " + files.join("; ")) }) : tilde(preview.message || ""));
  if (preview.diff) lines.push(el("pre", { text: tilde(preview.diff) }));
  confirmBox(card.querySelector(".out"), {
    label: "Confirm " + action, icon: action, lines, opener,
    run: async () => {
      setBusy(card, true);
      try { showReply(card, action, await api("POST", url, { mode, confirm: true })); }
      finally { setBusy(card, false); }
    },
  });
}

async function showReply(card, action, reply) {
  const d = reply.data || {};
  if (reply.status !== 200 || d.ok === false) {
    showResult(card, false, tilde(d.error || "failed with HTTP " + reply.status));
    return;
  }
  if (action === "test") {
    const good = d.reachable && d.protocol_ok;
    showResult(card, good, good ? "Test passed: the gateway answered in " + d.protocol + "." : "Test failed: " + (d.error || "no answer"), [
      ["protocol", d.protocol], ["url", d.url], ["http status", d.status], ["reachable", String(d.reachable)],
    ]);
    return;
  }
  showResult(card, true, d.message, [
    ["config", d.config_path], ["backup (.bak)", d.backup_path || (action === "connect" ? "none: no earlier file, or nothing changed" : null)], ["pre-restore copy", d.pre_restore_copy],
    ["sha256 verified", d.verified === undefined ? null : String(d.verified)],
  ], action === "connect" ? d.diff : "");
  if (d.status) refreshCard(card, d.status);
}

function initConnectors() {
  document.querySelectorAll(".conn").forEach((card) => {
    card.querySelectorAll("button[data-action]").forEach((button) => {
      button.addEventListener("click", () => runAction(card, button.dataset.action, currentMode(card), button));
    });
    const select = card.querySelector("select[name=mode]");
    if (select) select.addEventListener("change", () => showMode(card, select.value));
  });
}

/* ---------- job approvals ---------- */

function initJobs() {
  document.querySelectorAll("[data-job]").forEach((row) => {
    const approve = row.querySelector("button[data-approve]");
    if (!approve) return;
    approve.addEventListener("click", () => {
      const name = row.querySelector("input[name=approved_by]").value.trim();
      const out = row.querySelector(".out");
      out.replaceChildren();
      if (!name) { out.append(el("div", { class: "result bad" }, svg("x-circle"), document.createTextNode("Enter your name: an approval records who approved."))); return; }
      confirmBox(out, {
        label: "Confirm approval", icon: "approve", opener: approve,
        lines: ["Record approval by " + name + " for CV sha256 " + row.dataset.cv.slice(0, 16) + "? Nothing is sent. The approval is spent when a submission is attempted, and editing the CV voids it."],
        run: async () => {
          const reply = await api("POST", "/ui/api/jobs/" + row.dataset.job + "/approve", { approved_by: name, cv_sha256: row.dataset.cv });
          out.replaceChildren(el("div", { class: "result " + (reply.data.ok ? "ok" : "bad") }, svg(reply.data.ok ? "check-circle" : "x-circle"), document.createTextNode(reply.data.ok ? "Approval " + reply.data.approval_id + " recorded. " + reply.data.note : reply.data.error || "failed")));
          if (reply.data.ok) approve.disabled = true;
        },
      });
    });
  });
}

/* ---------- wide tables ---------- */

// A table that scrolls sideways must be reachable with the keyboard; one that fits must not add a tab stop.
function initTables() {
  const mark = (wrap) => {
    if (wrap.scrollWidth > wrap.clientWidth) wrap.setAttribute("tabindex", "0");
    else wrap.removeAttribute("tabindex");
  };
  const watch = new ResizeObserver((entries) => entries.forEach((entry) => mark(entry.target)));
  document.querySelectorAll(".tablewrap").forEach((wrap) => watch.observe(wrap));
}

document.addEventListener("DOMContentLoaded", () => { initTables(); initTokenomics(); initConnectors(); initJobs(); });
