"""Pithos backend (benmaster82/Pithos, a dependency-free C11 GGUF engine).

Flags confirmed in tools/pithos/build/pithos.exe --help: -m, --server, --host,
--port, -c (max 131072). GET /health is in its README and src/server.c.
"""
from __future__ import annotations

from apex_harness.backends.base import ROOT, Backend, Capabilities, LaunchCommand, find_binary

REPO = "https://github.com/benmaster82/Pithos"
MAX_CTX = 131072


class PithosBackend(Backend):
    name = "pithos"
    launch_real = True
    capabilities = Capabilities(
        openai_http=True, max_parallel=1, health_path="/health", max_ctx=MAX_CTX,
        notes="its --help has no slot or KV-format flag; -c stops at 131072; "
              "not measured on this host")

    def __init__(self) -> None:
        super().__init__(find_binary(
            [str(ROOT / "tools/pithos/pithos.exe"),
             str(ROOT / "tools/pithos/build/pithos.exe")],
            ["pithos"], env_var="APEX_PITHOS_BIN"))

    def launch_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        self._require()
        if ctx > MAX_CTX:
            raise RuntimeError(f"pithos: -c accepts at most {MAX_CTX} tokens, not {ctx}")
        return LaunchCommand([
            self.binary, "-m", model, "--server", "--host", "127.0.0.1",
            "--port", str(port), "-c", str(ctx),
        ])

    def install_hint(self) -> str:
        return f"pithos: git clone {REPO} tools/pithos && cd tools/pithos && build.cmd"
