"""Zero-VRAM perception sidecars for MipMoE.

Everything in this package is CPU-only by design: audio and video analysis must
never allocate a CUDA tensor, or it would evict the hot MoE experts and KV cache
from the GPU and trigger Windows Shared GPU Memory spillover.
"""

__all__ = ["audio_sidecar", "video_zoom_tool"]
