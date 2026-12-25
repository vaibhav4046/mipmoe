// SPDX-License-Identifier: Apache-2.0
// apex-connect.js: let visitors use the AI model on their own computer, through the Apex app. Copy this file into your site.
//
//   import { connect, finish, explain } from "./apex-connect.js";
//
//   const done = await finish();                        // on each page load; null when no connection was started
//   if (done?.status === "connected") save(done);       // { baseUrl, key, model }: an OpenAI-compatible router
//   else if (done) show(done.message);
//   button.onclick = () => connect().catch((error) => show(error.message));      // leaves the page, and comes back to it
//   ... catch (error) { show(await explain(error)); }   // when a call to the model fails
//
// Apex asks the visitor and names your exact address. The key works only from that address, for the model list and for chat
// completions. Keep it in this browser and never send it to a server. If your page has a Content-Security-Policy, add
// http://127.0.0.1:8088 to connect-src. Your page must be https, or a page on this computer.

const PORT = 8088;
const PENDING = "apex-connect-pending";
const LIFETIME_MS = 15 * 60 * 1000;
const EXCHANGE_MS = 100000;      // the visitor may first have to answer a question of the browser. The code lives for 120 s
// Newer browsers ask the visitor before a public page may call this computer. The name of the permission changed over time.
const PERMISSIONS = ["local-network-access", "loopback-network"];

const base = (port) => `http://127.0.0.1:${port}`;
const base64Url = (bytes) => btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const random = () => base64Url(crypto.getRandomValues(new Uint8Array(32)));

/** Can this page start a connection? It needs https (or this computer) and a tab of its own. */
export function available() {
  return Boolean(globalThis.isSecureContext && globalThis.crypto?.subtle) && globalThis.top === globalThis.self;
}

/** Leave this page for the question in Apex. If Apex is not open, the browser shows an error page, and Back returns here. */
export async function connect({ port = PORT } = {}) {
  if (!available()) throw new Error("Open this page in its own tab, over https, then connect again.");
  const pending = { port, verifier: random(), state: random(), back: location.pathname + location.search + location.hash, started: Date.now() };
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(pending.verifier));
  try {
    sessionStorage.setItem(PENDING, JSON.stringify(pending));
  } catch {
    throw new Error("This browser blocks storage for this site, so the connection cannot start.");
  }
  location.assign(`${base(port)}/connect?${new URLSearchParams({
    client_id: location.origin,
    redirect_uri: location.origin + location.pathname,
    response_type: "code",
    state: pending.state,
    code_challenge: base64Url(new Uint8Array(digest)),
    code_challenge_method: "S256",
  })}`);
}

/** Finish what connect() started in this tab: { status: "connected", baseUrl, key, model }, { status: "failed", message } or null. */
export async function finish() {
  let pending = null;
  try { pending = JSON.parse(sessionStorage.getItem(PENDING) || "null"); } catch { /* no storage: nothing was started */ }
  if (!pending) return null;
  const failed = (message) => ({ status: "failed", message });
  const reply = new URLSearchParams(location.search);
  try { sessionStorage.removeItem(PENDING); } catch { /* it ends with the tab */ }
  if (!reply.get("code")) return null;      // the visitor said no, or came back alone. Apex does not tell which
  history.replaceState(null, "", pending.back);      // the one-time code leaves the address bar first
  if (reply.get("state") !== pending.state || reply.get("iss") !== base(pending.port)) return failed("The answer does not belong to this connection. Connect again.");
  if (Date.now() - pending.started > LIFETIME_MS) return failed("The connection took too long. Connect again.");
  try {
    const response = await fetch(`${base(pending.port)}/connect/token`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ code: reply.get("code"), code_verifier: pending.verifier }),
      cache: "no-store",
      credentials: "omit",
      signal: AbortSignal.timeout(EXCHANGE_MS),
    });
    const data = await response.json();
    if (!response.ok || !data.access_token) return failed(data.error?.message || `Apex answered ${response.status}. Connect again.`);
    return { status: "connected", baseUrl: `${base(pending.port)}/v1`, key: data.access_token, model: data.model };
  } catch (error) {
    return failed(await explain(error, { port: pending.port }));
  }
}

/** The state of the browser's permission to call this computer: "granted", "prompt", "denied", or "unknown" when the browser has none. */
export async function permission() {
  const states = [];
  for (const name of PERMISSIONS) {
    try { states.push((await navigator.permissions.query({ name })).state); } catch { /* this browser does not know the name */ }
  }
  return ["denied", "prompt", "granted"].find((state) => states.includes(state)) || "unknown";
}

/** Plain words for a call to Apex that failed. A browser gives only "Failed to fetch" for each of these causes. */
export async function explain(error, { port = PORT } = {}) {
  if (error?.name === "AbortError") return "Stopped.";
  if (error?.name !== "TimeoutError" && !(error instanceof TypeError)) return String(error?.message || error);
  const state = await permission();
  if (state === "denied") {
    return "This browser does not let this site reach apps on this computer. The missing permission is \"Local network access\" (the name can differ a little). "
      + "Select the icon to the left of the address, open the site settings, set this permission to Allow, then load this page again.";
  }
  const asked = state === "prompt" ? "If the browser asks for access to devices or apps on your local network, choose Allow. " : "";
  return `Apex does not answer at ${base(port)}. Open Apex on this computer, then try again. ${asked}`
    + `If Apex is open, look in its Settings under Websites: ${location.origin} must be in the list.`;
}
