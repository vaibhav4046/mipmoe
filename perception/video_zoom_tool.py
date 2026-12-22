"""Astra-style adaptive variable-FPS video inspection (deterministic CLI tool).

Two stages, both pure command builders so they are unit-testable without ffmpeg:

1. ``extract_overview``  - low-FPS (default 2 fps) keyframes for the first pass.
2. ``extract_zoom_burst`` - dense high-FPS crop around a flagged timestamp once
   Qwen4's vision tower spots a UI glitch, animation stutter, or gameplay bug.

Graceful degradation: if ffmpeg is not on PATH, every execute call returns an
``ok=False`` result with the exact reason; ``build_*_command`` still works so
tests can assert the deterministic argument construction.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Callable

import numpy as np


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def _validate(video_path: str, fps: float, start_sec: float | None = None,
              duration_sec: float | None = None) -> str | None:
    if not video_path or not Path(video_path).name:
        return "video_path must be a non-empty path"
    if not (0 < fps <= 240):
        return f"fps must be in (0, 240], got {fps}"
    if start_sec is not None and start_sec < 0:
        return f"start_sec must be >= 0, got {start_sec}"
    if duration_sec is not None and duration_sec <= 0:
        return f"duration_sec must be > 0, got {duration_sec}"
    return None


def build_overview_command(video_path: str, fps: float = 2.0,
                           out_dir: str = "overview") -> list[str]:
    """Deterministic ffmpeg argument list; no side effects."""
    err = _validate(video_path, fps)
    if err:
        raise ValueError(err)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", video_path,
        "-vf", f"fps={fps}",
        str(Path(out_dir) / "frame_%05d.png"),
    ]


def build_zoom_command(video_path: str, start_sec: float, duration_sec: float = 2.0,
                       fps: float = 30.0, crop: str | None = None,
                       out_dir: str = "zoom") -> list[str]:
    err = _validate(video_path, fps, start_sec, duration_sec)
    if err:
        raise ValueError(err)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    filters = [f"fps={fps}"]
    if crop:
        filters.append(f"crop={crop}")
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-ss", f"{start_sec:.3f}",
        "-t", f"{duration_sec:.3f}",
        "-i", video_path,
        "-vf", ",".join(filters),
        str(Path(out_dir) / "burst_%05d.png"),
    ]


def _execute(command: list[str], runner: Callable[[list[str]], subprocess.CompletedProcess]) -> dict:
    exe = ffmpeg_path()
    if exe is None:
        return {"ok": False, "reason": "ffmpeg not installed on PATH", "command": command}
    command = [exe] + command[1:]
    try:
        proc = runner(command)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "command": command,
            "stderr": (proc.stderr or "")[-500:],
        }
    except Exception as exc:  # pragma: no cover - depends on host
        return {"ok": False, "reason": str(exc), "command": command}


def extract_overview(video_path: str, fps: float = 2.0, out_dir: str = "overview",
                     runner: Callable | None = None) -> dict:
    command = build_overview_command(video_path, fps, out_dir)
    runner = runner or (lambda c: subprocess.run(c, capture_output=True, text=True))
    return _execute(command, runner)


def extract_zoom_burst(video_path: str, start_sec: float, duration_sec: float = 2.0,
                       fps: float = 30.0, crop: str | None = None,
                       out_dir: str = "zoom", runner: Callable | None = None) -> dict:
    command = build_zoom_command(video_path, start_sec, duration_sec, fps, crop, out_dir)
    runner = runner or (lambda c: subprocess.run(c, capture_output=True, text=True))
    return _execute(command, runner)


def detect_anomaly_timestamps(frame_dir: str | Path, fps: float = 2.0,
                              threshold: float = 0.12, top_n: int = 8) -> dict:
    """CPU-only frame-difference / structural-change anomaly detector.

    Reads the overview PNGs produced by ``extract_overview`` with Pillow and
    scores consecutive frames by mean absolute pixel change. No CUDA tensor is
    created, so VRAM use is exactly 0 MiB. Returns the highest-change frame
    indices and their implied timestamps for the zoom burst stage.
    """
    from PIL import Image

    frames = sorted(Path(frame_dir).glob("frame_*.png"))
    if len(frames) < 2:
        return {"ok": False, "reason": "need >= 2 overview frames", "anomalies": []}
    scores: list[float] = []
    prev = None
    for path in frames:
        arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        if prev is not None:
            if arr.shape != prev.shape:
                arr = np.resize(arr, prev.shape)
            scores.append(float(np.mean(np.abs(arr - prev)) / 255.0))
        prev = arr
    ranked = sorted(enumerate(scores, start=1), key=lambda x: -x[1])[:top_n]
    anomalies = [
        {"frame": i, "timestamp_sec": round((i - 1) / fps, 3),
         "change_score": round(s, 4)}
        for i, s in ranked if s >= threshold
    ]
    return {
        "ok": True,
        "vram_mib": 0,
        "frames": len(frames),
        "fps": fps,
        "threshold": threshold,
        "median_change": round(float(np.median(scores)), 4),
        "anomalies": anomalies,
    }


__all__ = [
    "ffmpeg_path", "build_overview_command", "build_zoom_command",
    "extract_overview", "extract_zoom_burst", "detect_anomaly_timestamps",
]
