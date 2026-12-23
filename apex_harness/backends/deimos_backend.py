"""DeimosStream backend (martianacademy/deimos-stream): detection and an honest hint only.

Read from its upstream README (v0.10.0), fetched 2026-12-21; there is no local clone
and no binary here, so no flag is emitted:
  - install targets are macOS Apple Silicon (MLX) and Linux / cloud NVIDIA CUDA
    (`pip install -U "deimos-stream[cuda]"`); native Windows is not listed, and the
    engine uses Linux madvise and cgroup budgeting - on Windows that means WSL2;
  - its CUDA kernels target sm_61 and newer, which covers this RTX 3050 (sm_86);
  - it serves its own converted DEIMIDX2 store (`deimos-stream convert --model-dir
    <HF checkpoint>`), not a GGUF file, so it cannot serve the models Apex pulls;
  - `deimos-stream serve` is documented as an OpenAI /v1/chat/completions server.
"""
from __future__ import annotations

from apex_harness.backends.base import Backend, Capabilities, LaunchCommand, find_binary

REPO = "https://github.com/martianacademy/deimos-stream"


class DeimosBackend(Backend):
    name = "deimos"
    launch_real = False
    capabilities = Capabilities(
        openai_http=True, max_parallel=1, native_windows=False,
        notes="Linux CUDA or macOS MLX only (WSL2 on Windows); serves a converted DEIMIDX2 "
              "store, not GGUF; sm_61+ kernels cover an RTX 3050; slot count and KV formats "
              "are not stated in its README; not installed or measured on this host")

    def __init__(self) -> None:
        super().__init__(find_binary([], ["deimos-stream"], env_var="APEX_DEIMOS_BIN"))

    def launch_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        self._require()
        raise RuntimeError(
            "deimos: it serves a DEIMIDX2 store made by `deimos-stream convert`, not a GGUF "
            f"file such as {model}, and its serve flags were not checked against an "
            "installed copy; run `deimos-stream serve --help`")

    def install_hint(self) -> str:
        return ('deimos: pip install -U "deimos-stream[cuda]"  (Linux or WSL2 only: upstream '
                f"lists no native Windows build; {REPO})")
