# Security Policy

Apex runs local models and coding agents on your own machine. This document states the trust boundaries, safeguards, and known limits.

## Defaults and Safeguards

- **Loopback binding:** Local API, Web UI and MCP servers bind to `127.0.0.1`. `docker compose` publishes the guardrail proxy on `127.0.0.1` only; inside the container it listens on all interfaces.
- **Key authentication:** The gateway and Web UI require a local key on `127.0.0.1` (`apex auth show`, `apex auth rotate`). Set `APEX_AUTH=off` only when you accept unauthenticated local access.
- **Human approval gates:** Applying team edits to your project, sending external requests, pushing Git branches, deleting files, downloading large models, and pressing sensitive browser controls require explicit human confirmation.
- **Browser guards:** The Playwright driver blocks non-HTTP schemes, credential-bearing URLs, Apex's own ports, WebSockets/WebRTC (`RTCPeerConnection` and non-proxied UDP flags), opaque `null` origins, and disallowed origins. Page content is fenced as untrusted data.
- **Kumo Tabular defaults:** `apex_harness/workflows/kumo_tabular.py` runs on CPU (`device="cpu"`) and loopback endpoints by default.

## Known Limits

- Another local user account on the same machine can open a free Apex port while Apex is stopped and receive the key from a connected client. Use `apex auth rotate` if that happens.
- Browser sign-in cookies on `127.0.0.1` are shared across ports on that host.
- `apex solve` and `apex agent --check` execute model-written code with the invoking user's operating system permissions. Treat checks as untrusted execution unless run inside an isolated environment or container.
- The browser tool does not isolate cross-origin requests between two distinct allowed local servers when the target server explicitly sends permissive CORS headers.

## Reporting a Vulnerability

Report security issues privately through GitHub Security Advisories on `vaibhav4046/mipmoe`. Do not include API keys, pairing tokens, or local user paths in public issues.
