/* Websites that may use the model on this computer: the list in Settings, and the page that asks. */
"use strict";

const SITES = "/ui/api/sites";
const READ_FIRST_MS = 1200;

function initSites() {
  const box = document.getElementById("sites");
  if (!box) return;
  const part = (id) => document.getElementById(id);
  const say = (text) => { part("site-status").textContent = text; };

  function row(site) {
    const when = (moment) => (moment ? new Date(moment * 1000).toLocaleString() : "never");
    const facts = "Allowed " + when(site.created) + ", last used " + when(site.last) + ". Today " + site.used.toLocaleString("en") + " of " +
      site.daily.toLocaleString("en") + " tokens, at most " + site.answer.toLocaleString("en") + " in one answer.";
    return el("li", {}, el("div", {}, el("b", { class: "mono", text: site.origin }), el("p", { class: "quiet", text: facts })),
      el("div", { class: "controls" }, sure("Remove", "trash", "Press again to remove", async () => {
        const { status, data } = await api("POST", SITES + "/remove", { address: site.origin });
        say(status === 200 ? site.origin + " has no access now." : data.error);
        if (status === 200) part("site-key").hidden = true;
        await load();
      })));
  }

  async function load() {
    const { status, data } = await api("GET", SITES);
    if (data && data.phone) { box.hidden = true; return; }      // a phone cannot change this
    if (status !== 200) { say(data.error); return; }
    repaint(part("site-list"), ...data.sites.map(row));
    part("site-none").hidden = data.sites.length > 0;
  }

  part("site-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const { status, data } = await api("POST", SITES + "/allow", { address: part("site-address").value });
    if (status !== 200) { say(data.error); return; }
    part("site-address").value = "";
    say(data.origin + " may use the model now. Copy these three values into its AI model settings. Apex does not show the key again.");
    part("site-url").value = data.url;
    part("site-secret").value = data.key;
    part("site-model").value = data.model;
    part("site-key").hidden = false;
    await load();
  });
  for (const id of ["site-url", "site-secret", "site-model"]) part(id).addEventListener("focus", (event) => event.target.select());
  load();
}

function initConsent() {
  const box = document.getElementById("consent");
  if (!box) return;
  const no = document.getElementById("consent-no");
  const yes = document.getElementById("consent-yes");
  const status = document.getElementById("consent-status");
  let timer = null;
  // The website can put this page under a double click. Yes works only after the page was in front for a moment.
  const arm = () => { clearTimeout(timer); yes.disabled = true; timer = setTimeout(() => { yes.disabled = document.hidden; }, READ_FIRST_MS); };
  async function send(allowed) {
    clearTimeout(timer);
    no.disabled = yes.disabled = true;
    const { status: code, data } = await api("POST", SITES + "/answer", { id: box.dataset.ask, yes: allowed });
    if (code === 200 && data.location) { status.textContent = "Allowed. Going back to the website."; location.assign(data.location); return; }
    status.textContent = code === 200 ? "Not allowed. The website got nothing. You can close this page." : data.error;
  }
  no.addEventListener("click", () => send(false));
  yes.addEventListener("click", () => send(true));
  window.addEventListener("focus", arm);
  document.addEventListener("visibilitychange", arm);
  no.focus();
  arm();
}

// app.js, which has the shared parts, runs after this file
document.addEventListener("DOMContentLoaded", () => { initSites(); initConsent(); });
