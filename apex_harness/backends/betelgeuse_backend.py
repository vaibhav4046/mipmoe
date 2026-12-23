"""Betelgeuse backend (Betelgeuse-AI/Betelgeuse, a long-context llama.cpp fork).

No binary is built here. The server flags below are in the local clone's
tools/server/README.md (-m, --host, --port, -c, -np, --moe-cache-mib,
--moe-cache-cpu-share). Its README states validated minimums of 12 GiB VRAM, 16 GB RAM
and driver 580+, and lists Linux as the install target (Windows: GGUF packages only).
"""
from __future__ import annotations

from pathlib import Path

from apex_harness.backends.base import ROOT, Backend, Capabilities, LaunchCommand, find_binary

REPO = "https://github.com/Betelgeuse-AI/Betelgeuse"
SERVER_BUILD = "tools/betelgeuse/build/bin/llama-server.exe"


class BetelgeuseBackend(Backend):
    name = "betelgeuse"
    launch_real = True
    capabilities = Capabilities(
        openai_http=True, max_parallel=None, health_path="/health", slot_erase_api=True,
        notes="README: validated minimums 12 GiB VRAM, 16 GB RAM, driver 580+ - above this "
              "host's 6 GB card; flags from its tools/server/README.md, not from a binary")

    def __init__(self) -> None:
        build = ROOT / "tools/betelgeuse/build/bin"
        super().__init__(find_binary(
            [str(build / "betelgeuse.exe"), str(build / "betelgeuse-server.exe"),
             str(build / "llama-server.exe")],
            ["betelgeuse", "betelgeuse-server"], env_var="APEX_BETELGEUSE_BIN"))

    def http_ready(self) -> bool:
        return self.available() and "server" in Path(str(self.binary)).stem

    def launch_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        self._require()
        if "server" in Path(self.binary).stem:
            # the fork keeps the llama.cpp server interface
            return LaunchCommand([
                self.binary, "-m", model, "--host", "127.0.0.1", "--port", str(port),
                "-c", str(ctx), "-np", str(opts.get("slots", 4)),
                "--moe-cache-mib", "128", "--moe-cache-cpu-share", "0.9",
            ])
        raise RuntimeError(
            "betelgeuse: the product CLI's serve flags are not verified here; run "
            "`betelgeuse serve --help` or build the server binary at "
            f"{ROOT / SERVER_BUILD}")

    def install_hint(self) -> str:
        return (f"betelgeuse: git clone {REPO} tools/betelgeuse && cmake -B build && "
                "cmake --build build (needs 12 GiB VRAM, 16 GB RAM, driver 580+)")
