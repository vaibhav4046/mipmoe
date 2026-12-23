"""Magnitude backend (magnitudedev/magnitude).

`magnitude serve` is in the CLI's own --help ("Run Magnitude in the foreground") and
takes no options: the service picks its own port (10100, docs/api/endpoints.mdx) and
loads models by its own id (`magnitude models load <model-id>`), not by a GGUF path.
"""
from __future__ import annotations

from apex_harness.backends.base import ROOT, Backend, Capabilities, LaunchCommand, find_binary

REPO = "https://github.com/magnitudedev/magnitude"
BASE_URL = "http://127.0.0.1:10100"
ENDPOINT = f"{BASE_URL}/inference/v1"


class MagnitudeBackend(Backend):
    name = "magnitude"
    # the argv is real, but it cannot be given this model, context or port
    launch_real = False
    base_url = BASE_URL
    capabilities = Capabilities(
        openai_http=True, max_parallel=1, health_path="/inference/v1/models",
        notes="fixed endpoint 127.0.0.1:10100/inference/v1; manages its own models "
              "(magnitude models load <model-id>); slot and KV options are not in its --help")

    def __init__(self) -> None:
        super().__init__(find_binary(
            [str(ROOT / "tools/magnitude/magnitude.exe"),
             str(ROOT / "tools/magnitude/bin/magnitude.exe")],
            ["magnitude"], env_var="APEX_MAGNITUDE_BIN"))

    def launch_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        self._require()
        return LaunchCommand([self.binary, "serve"], notes=(
            f"serves at {ENDPOINT} whatever port is asked for ({port} is ignored)",
            f"{model} is not loaded: use `magnitude models load <model-id>` and "
            "`magnitude models context <model-id> <context>`",
        ))

    def install_hint(self) -> str:
        return (f"magnitude: git clone {REPO} tools/magnitude && cd tools/magnitude && "
                f"bun install && bun run dev:client; it serves at {ENDPOINT}")
