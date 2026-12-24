/* Pages around the agent: skills and connectors, memory and instructions, and the phone.
   Text from the internet or from the model goes in as text, never as HTML. Nothing is added without a click on its full text. */
"use strict";

const field = (id) => document.getElementById(id);
const say = (id, text) => { field(id).textContent = text || ""; };

async function call(place, method, url, body) {
  try {
    const { status, data } = await api(method, url, body);
    if (status === 200) { if (place) say(place, ""); return data; }
    if (place) say(place, data.error || "The request failed with HTTP " + status + ".");
  } catch (_) { if (place) say(place, "Apex does not answer. Start it again, then try again."); }
  return null;
}

/* ---------- library ---------- */

function initLibrary() {
  if (!field("library")) return;
  const url = "/ui/api/library";
  let group = "";
  let last = null;
  let groups = [];
  let offset = 0;
  const post = async (action, body) => { const data = await call("library-status", "POST", url + "/" + action, body); if (data) { offset = 0; look(); } return data; };

  function skillRow(item) {
    const state = item.on ? "On" : item.installed ? "Off" : "";
    const act = item.on ? button("Switch off", "stop", () => post("off", { id: item.id })) : item.installed ? button("Switch on", "check", () => post("on", { id: item.id }), "primary")
      : button("Look at it", "file", () => preview(item.id));
    return el("li", {}, el("div", {}, el("b", { text: item.name }), state ? el("span", { class: "tag", text: state }) : null, el("p", { text: item.what }),
      el("small", { class: "quiet", text: [item.source, item.licence, item.tokens ? "about " + item.tokens + " tokens when it is used" : ""].filter(Boolean).join(", ") })), el("div", { class: "controls" }, act, ...(item.installed && item.source !== "Apex" && item.group !== "on this computer" ? [sure("Remove", "trash", "Press again to remove", () => post("remove", { id: item.id }))] : [])));
  }

  function connectorRow(item) {
    const words = { ready: "Ready, " + (item.tools || 0) + (item.tools === 1 ? " tool" : " tools"), stopped: "Stopped", failed: "Failed" };
    const about = el("details", {}, el("summary", { text: "What it runs and what it sends" }), el("pre", { text: (item.command || []).join(" ") }), ...(item.needs || []).map((need) => el("label", { class: "key", text: need }, el("input", { type: "password", autocomplete: "off", "data-key": need, placeholder: "Your key. It stays on this computer." }))));
    const keys = () => { const found = Object.fromEntries([...about.querySelectorAll("[data-key]")].filter((node) => node.value).map((node) => [node.dataset.key, node.value])); return Object.keys(found).length ? { keys: found } : {}; };
    const acts = item.installed ? [button(item.on ? "Switch off" : "Switch on", item.on ? "stop" : "check", () => post(item.on ? "off" : "on", { id: item.id, ...(item.on ? {} : keys()) })), sure("Remove", "trash", "Press again to remove", () => post("remove", { id: item.id }))]
      : [sure("Connect", "plus", "Run this command here?", async () => { if (await call("library-status", "POST", url + "/install", { id: item.id, ...keys() })) post("on", { id: item.id }); })];
    if (!item.installed) acts[0].addEventListener("click", () => { about.open = true; });
    return el("li", {}, el("div", {}, el("b", { text: item.name }), item.state && item.installed ? el("span", { class: "tag", "data-state": item.state, text: words[item.state] }) : null, el("p", { text: item.what }),
      item.error ? el("p", { class: "bad", text: item.error }) : null, about), el("div", { class: "controls" }, ...acts));
  }

  function paint() {
    const shown = (items) => items.filter((item) => (group === "mine" ? item.installed : !group || item.group === group));
    groups = groups.length ? groups : [...new Set([...last.skills, ...last.connectors].map((item) => item.group).filter(Boolean))].sort();
    repaint(field("library-groups"), ...[["", "All"], ["mine", "Yours"], ...groups.map((name) => [name, name])].map(([key, label]) => {
      const node = el("button", { type: "button", "aria-pressed": String(key === group), text: label });
      node.addEventListener("click", () => { group = key; offset = 0; look(); });
      return node;
    }));
    const first = (a, b) => Number(Boolean(b.on)) - Number(Boolean(a.on)) || Number(Boolean(b.recommended)) - Number(Boolean(a.recommended));
    const rows = shown(last.skills).sort(first).map(skillRow);
    if (offset) field("skills").append(...rows); else field("skills").replaceChildren(...rows);
    field("skills-more").hidden = last.skills.length < 100;
    field("connectors").replaceChildren(...shown(last.connectors).sort(first).map(connectorRow));
    field("suggested").hidden = !last.suggestions.length;
    field("suggestions").replaceChildren(...last.suggestions.map((item) => el("li", {}, el("div", {}, el("b", { text: item.title }), el("p", { text: item.why }), el("small", { class: "quiet", text: item.source_url })),
      el("div", { class: "controls" }, item.kind === "connector" ? null : item.kind === "learn" || item.kind === "video" ? button("Learn from it", "download", () => learn(item.source_url, item.title)) : button("Look at it", "file", () => preview(item.source_url))))));
  }

  async function look() {
    const query = () => [field("library-find").value.trim(), group === "mine" ? "" : group].filter(Boolean).join(" ");
    const asked = query();
    const data = await call("library-status", "GET", url + "?q=" + encodeURIComponent(asked) + "&offset=" + offset);
    if (!data || asked !== query()) return;      // a slow reply to older words must not replace the newer list
    last = { skills: [], connectors: [], suggestions: [], ...data };
    paint();
  }

  async function preview(source, place = "library-status") {
    say(place, "Reading it. Nothing is installed.");
    const data = await call(place, "POST", url + "/preview", { source });
    if (!data) return;
    say(place, "");
    const box = field("preview");
    const close = button("Close", "x", () => { box.close(); });
    box.replaceChildren(el("h2", { text: data.name }), el("p", { text: data.what }), el("p", { class: "quiet", text: (source.startsWith("https:") ? source : data.source || data.name) + (data.licence ? ", " + data.licence : ", no licence found") }),
      ...data.warnings.map((text) => el("p", { class: "bad", text })), ...data.files.map((file) => el("details", { open: "" }, el("summary", { text: file.path }), el("pre", { text: file.text }))),
      el("p", { class: "quiet", text: "A skill is advice for the model. It gives the agent no new permission." }),
      el("p", { class: "note", id: "preview-status", role: "status" }),
      el("div", { class: "controls" }, button("Add this skill", "plus", async () => { if (await call("preview-status", "POST", url + "/install", { id: data.id }) && await post("on", { id: data.name })) box.close(); }, "primary"), close));
    box.showModal();
    close.focus();
  }

  async function learn(source, topic) {
    if (await call("library-status", "POST", url + "/learn", { source, topic })) drafts();
  }

  const edits = new Map();      // what the person changed in a draft stays when the list is drawn again
  async function drafts() {
    if (document.activeElement && document.activeElement.matches("#drafts textarea")) { setTimeout(drafts, 2000); return; }
    const data = await call("", "GET", url + "/drafts");
    if (!data) return;
    say("learn-status", data.job ? data.job.step : "");
    field("drafts").replaceChildren(...data.drafts.map((draft) => {
      const text = el("textarea", { rows: "14", "aria-label": "Draft of " + draft.name });
      text.value = edits.has(draft.id) ? edits.get(draft.id) : draft.text;
      text.addEventListener("input", () => edits.set(draft.id, text.value));
      const done = async (action, body) => { if (await post(action, body)) drafts(); };
      return el("li", {}, el("div", {}, el("b", { text: draft.name }), el("small", { class: "quiet", text: " from " + draft.source }), ...draft.warnings.map((warning) => el("p", { class: "bad", text: warning })), text),
        el("div", { class: "controls" }, button("Keep it", "check", () => done("keep", { id: draft.id, text: text.value }), "primary"), sure("Drop it", "trash", "Press again to drop it", () => done("drop", { id: draft.id }))));
    }));
    if (data.job && data.job.state === "running") setTimeout(drafts, 2000);
  }

  let wait = null;
  field("library-find").addEventListener("input", () => { clearTimeout(wait); offset = 0; wait = setTimeout(look, 200); });
  field("skills-more").addEventListener("click", () => { offset += 100; look(); });
  field("add-link").addEventListener("submit", (event) => { event.preventDefault(); preview(event.target.source.value.trim(), "link-status"); });
  field("learn").addEventListener("submit", (event) => { event.preventDefault(); learn(event.target.source.value.trim(), event.target.topic.value.trim()); });
  // the person sees and can change the exact words before any of them leaves this computer
  const words = () => field("scout-words").value.split(",").map((word) => word.trim()).filter(Boolean);
  async function scout(on) {
    say("learn-status", on ? "Looking for new skills, papers and videos." : "");
    if (await call("learn-status", "POST", url + "/scout", { on, every: "weekly", words: words(), channels: field("scout-channels").value.split(/[\s,]+/).filter(Boolean) })) { offset = 0; await look(); }
    showScout();
  }
  async function showScout() {
    const data = await call("", "GET", url + "/scout");
    if (!data) return;
    field("scout-words").value = data.words.join(", ");
    field("scout-channels").value = data.channels.map((channel) => channel.id).join(" ");
    field("scout-channels").title = data.channels.map((channel) => channel.name).filter(Boolean).join(", ");
    field("scout-off").hidden = !data.on;
    field("scout-on").replaceChildren(labelled("search", data.on ? "Search again now" : "Search for these words"));
    if (data.on) say("learn-status", data.error || (data.last ? "Last search: " + new Date(data.last).toLocaleString() + ". The next one comes in a week." : ""));
  }
  field("scout-on").addEventListener("click", () => scout(true));
  field("scout-off").addEventListener("click", () => scout(false));
  look();
  showScout();
  drafts();
}

/* ---------- memory and instructions ---------- */

function initMemory() {
  if (!field("memory")) return;
  const url = "/ui/api/memory";
  const post = async (action, body) => { const data = await call("memory-status", "POST", url + "/" + action, body); if (data) look(); return data; };

  function row(entry) {
    const old = Boolean(entry.replaced_by);
    const item = el("li", { class: old ? "old" : "" });
    const change = button("Correct", "pencil", () => {
      const text = el("textarea", { rows: "2", "aria-label": "Correct this memory" });
      text.value = entry.text;
      item.replaceChildren(text, el("div", { class: "controls" }, button("Save", "check", () => post("correct", { id: entry.id, text: text.value }), "primary"), button("Cancel", "x", look)));
      text.focus();
    });
    item.append(el("div", {}, el("p", { text: entry.text }), el("small", { class: "quiet", text: [entry.topic, entry.scope === "user" ? "all chats" : "this folder: " + entry.scope, String(entry.time || "").slice(0, 10), old ? "replaced" : "", entry.source === "outside" ? "from a file or a page" : ""].filter(Boolean).join(", ") })),
      el("div", { class: "controls" }, ...(old ? [] : [change]), sure("Forget", "trash", "Press again to forget", () => post("forget", { id: entry.id }))));
    return item;
  }

  async function look() {
    const asked = field("memory-find").value.trim();
    const data = await call("memory-status", "GET", url + "?q=" + encodeURIComponent(asked));
    if (!data || asked !== field("memory-find").value.trim()) return;      // a slow reply to older words
    field("memory-on").checked = data.on;
    field("memory-none").hidden = data.entries.length > 0;
    field("memory-none").textContent = field("memory-find").value.trim() ? "No memory has these words." : "Nothing yet. Apex learns when you leave a chat.";
    repaint(field("memory"), ...data.entries.map(row));
  }

  let wait = null;
  field("memory-find").addEventListener("input", () => { clearTimeout(wait); wait = setTimeout(look, 200); });
  field("memory-on").addEventListener("change", async () => {
    const box = field("memory-on");
    if (!(await post(box.checked ? "on" : "off", {}))) box.checked = !box.checked;      // the switch shows what is saved
  });
  field("instructions").addEventListener("submit", async (event) => {
    event.preventDefault();
    if (await call("instructions-status", "POST", "/ui/api/instructions/save", { text: field("instructions-text").value })) say("instructions-status", "Saved. The next new chat follows it.");
  });
  call("instructions-status", "GET", "/ui/api/instructions").then((data) => { if (data && !field("instructions-text").value) field("instructions-text").value = data.text; });
  look();
}

/* ---------- phone ---------- */

function initPhone() {
  if (!field("phone")) return;
  const url = "/ui/api/remote";
  let timer = null;
  let listed = "";
  const post = async (action, body) => { const data = await call("phone-status", "POST", url + "/" + action, body || {}); if (data) look(); return data; };

  function device(item) {
    const name = el("input", { value: item.name, maxlength: "40", "aria-label": "Name of this phone" });
    name.addEventListener("change", () => post("rename", { id: item.id, name: name.value }));
    return el("li", {}, el("div", {}, name, el("small", { class: "quiet", text: "Added " + String(item.added).slice(0, 10) + (item.seen ? ", last seen " + new Date(item.seen).toLocaleString() : "") })),
      el("div", { class: "controls" }, sure("Remove", "trash", "Press again to remove", () => post("remove", { id: item.id }))));
  }

  async function look() {
    clearTimeout(timer);
    const data = await call("phone-status", "GET", url);
    if (!data) return;
    field("phone-ways").hidden = data.on;
    field("way-tailscale").hidden = data.tailscale === "missing";
    field("phone-on").hidden = !data.on;
    field("phone-address").textContent = data.address || "";
    field("phone-problems").replaceChildren(...data.problems.map((text) => el("li", { class: "bad", text })));
    field("fingerprint").textContent = data.on && data.fingerprint ? "Your phone warns about the certificate, because this computer made it. Compare this fingerprint with the one on the phone before you accept: " + data.fingerprint : "";
    const pair = data.pairing;
    field("pair").hidden = Boolean(pair) || !data.on;
    field("pairing").hidden = !pair;
    if (pair) {
      field("qr").src = "data:image/svg+xml;utf8," + encodeURIComponent(pair.qr_svg);
      field("pair-left").textContent = "This code works once, for " + Math.max(1, Math.ceil(pair.expires_s / 60)) + " more min.";
      timer = setTimeout(look, 2000);
    }
    const rows = JSON.stringify(data.devices);      // the same list is not drawn again: a name in work and "Press again" stay
    if (rows !== listed) { listed = rows; repaint(field("devices"), ...data.devices.map(device)); }
    field("devices-none").hidden = data.devices.length > 0;
  }

  document.querySelectorAll("[data-way]").forEach((node) => node.addEventListener("click", async () => { if (await post("on", { way: node.dataset.way })) post("pair"); }));
  field("pair").addEventListener("click", () => post("pair"));
  field("pair-cancel").addEventListener("click", () => post("cancel"));
  field("phone-off").addEventListener("click", () => post("off"));
  look();
}

// app.js, which has the shared parts, runs after this file
document.addEventListener("DOMContentLoaded", () => { initLibrary(); initMemory(); initPhone(); });
