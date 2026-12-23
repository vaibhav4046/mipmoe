"""vLLM backend (vllm-project/vllm): detection and an honest hint only.

Read from its upstream docs (docs/getting_started/installation/gpu.md and
docs/features/quantization/gguf.md), fetched 2026-12-21; nothing is installed here,
so no flag is emitted:
  - "OS: Linux" and "vLLM does not support Windows natively" - Windows means WSL2;
  - GGUF needs the out-of-tree vllm-gguf-plugin and is described as "highly
    experimental and under-optimized";
  - whether a ~30B GGUF fits a 6 GB card under vLLM was not tested on this host.
"""
from __future__ import annotations

from apex_harness.backends.base import Backend, Capabilities, LaunchCommand, find_binary

REPO = "https://github.com/vllm-project/vllm"


class VllmBackend(Backend):
    name = "vllm"
    launch_real = False
    capabilities = Capabilities(
        openai_http=True, max_parallel=None, health_path="/health", native_windows=False,
        notes="Linux only (WSL2 on Windows); GGUF through vllm-gguf-plugin is documented as "
              "highly experimental; KV formats not stated for GGUF; not installed or "
              "measured on this host")

    def __init__(self) -> None:
        super().__init__(find_binary([], ["vllm"], env_var="APEX_VLLM_BIN"))

    def launch_command(self, model: str, ctx: int, port: int, **opts: object) -> LaunchCommand:
        self._require()
        raise RuntimeError(
            "vllm: its serve flags were not checked against an installed copy on this host; "
            "run `vllm serve --help`")

    def install_hint(self) -> str:
        return ("vllm: pip install vllm vllm-gguf-plugin  (Linux or WSL2 only: upstream says "
                f"vLLM does not support Windows natively; {REPO})")
