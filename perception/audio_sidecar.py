"""CPU-only audio transcription sidecar (0 MiB VRAM policy).

Uses faster-whisper with ``device="cpu", compute_type="int8"`` so it never
touches the GPU. Falls back to a whisper.cpp CLI when available, and reports
``available=False`` with an explicit reason when neither is installed. No CUDA
tensor is ever created or imported here.

Output is deterministic structured JSON: ``[{"start": float, "end": float,
"text": str}, ...]`` with second precision, suitable for feeding timestamped
transcripts and acoustic event tags into Qwen4.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Any

# Policy constants: these MUST stay CPU-only.
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

_MODEL_CACHE: dict[str, Any] = {}


def availability() -> dict[str, Any]:
    """Read-only probe. Never imports CUDA or allocates a model."""
    try:
        import faster_whisper  # noqa: F401

        fw = True
        fw_reason = "faster-whisper importable (device=cpu, compute_type=int8)"
    except Exception as exc:  # pragma: no cover - depends on host
        fw = False
        fw_reason = f"faster-whisper unavailable: {exc}"

    cli = shutil.which("whisper-cli") or shutil.which("whisper")
    return {
        "faster_whisper": fw,
        "faster_whisper_reason": fw_reason,
        "whisper_cpp_cli": cli,
        "vram_policy_mib": 0,
        "device": DEVICE,
        "compute_type": COMPUTE_TYPE,
        "available": bool(fw or cli),
    }


def _segments_from_faster_whisper(audio_path: str, model_size: str, language: str | None) -> list[dict]:
    from faster_whisper import WhisperModel

    key = f"{model_size}|{DEVICE}|{COMPUTE_TYPE}"
    model = _MODEL_CACHE.get(key)
    if model is None:
        model = WhisperModel(model_size, device=DEVICE, compute_type=COMPUTE_TYPE)
        _MODEL_CACHE[key] = model
    segments, _info = model.transcribe(
        audio_path,
        language=language,
        vad_filter=True,
        beam_size=5,
    )
    return [
        {"start": round(float(s.start), 2), "end": round(float(s.end), 2), "text": s.text.strip()}
        for s in segments
    ]


def _segments_from_cli(audio_path: str, cli: str, model_size: str) -> list[dict]:
    """Minimal whisper.cpp JSON-lines fallback: expects `--output-json` support."""
    model_path = os.environ.get("MIPMOE_WHISPER_CPP_MODEL", "")
    if not model_path:
        raise RuntimeError(
            "whisper.cpp CLI found but MIPMOE_WHISPER_CPP_MODEL is not set; "
            "set it to a ggml model path or use faster-whisper."
        )
    result = subprocess.run(
        [cli, "-m", model_path, "-f", audio_path, "--output-json", "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    import json

    payload = json.loads(result.stdout)
    return [
        {"start": round(float(s["from"]), 2), "end": round(float(s["to"]), 2),
         "text": str(s.get("text", "")).strip()}
        for s in payload.get("transcription", [])
    ]


def transcribe(
    audio_path: str,
    model_size: str = "base",
    language: str | None = None,
) -> dict[str, Any]:
    """Transcribe on CPU. Returns a structured result, never raises on absence."""
    info = availability()
    if not info["available"]:
        return {
            "ok": False,
            "reason": "no CPU transcription backend installed",
            "availability": info,
            "segments": [],
        }
    try:
        if info["faster_whisper"]:
            segments = _segments_from_faster_whisper(audio_path, model_size, language)
        else:
            segments = _segments_from_cli(audio_path, info["whisper_cpp_cli"], model_size)
        return {
            "ok": True,
            "backend": "faster-whisper" if info["faster_whisper"] else "whisper.cpp",
            "vram_mib": 0,
            "segment_count": len(segments),
            "segments": segments,
        }
    except Exception as exc:  # pragma: no cover - depends on host/model
        return {
            "ok": False,
            "reason": f"transcription failed: {exc}",
            "availability": info,
            "segments": [],
        }


__all__ = ["availability", "transcribe", "DEVICE", "COMPUTE_TYPE"]
