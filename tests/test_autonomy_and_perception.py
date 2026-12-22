"""Unit tests for the CPU-only perception sidecars and serialized autonomy stack.

These tests never require ffmpeg, a GPU, a model, or a browser. Command builders
and scoring are pure functions so every rule is verifiable without host binary
availability; graceful-degradation paths are asserted explicitly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autonomy import design_taste_gate as gate  # noqa: E402
from autonomy import persistent_runner as runner  # noqa: E402
from autonomy.task_ledger import TaskLedger  # noqa: E402
from perception import audio_sidecar as audio  # noqa: E402
from perception import video_zoom_tool as video  # noqa: E402


# ----------------------------- perception: audio -----------------------------

def test_audio_policy_is_cpu_only():
    assert audio.DEVICE == "cpu"
    assert audio.COMPUTE_TYPE == "int8"
    info = audio.availability()
    assert info["vram_policy_mib"] == 0
    assert info["device"] == "cpu"
    assert isinstance(info["available"], bool)


def test_audio_transcribe_degrades_gracefully_when_unavailable(monkeypatch):
    monkeypatch.setattr(
        audio, "availability",
        lambda: {"available": False, "faster_whisper": False,
                 "whisper_cpp_cli": None, "vram_policy_mib": 0},
    )
    result = audio.transcribe("missing.wav")
    assert result["ok"] is False
    assert result["segments"] == []
    assert "no CPU transcription backend" in result["reason"]


# ---------------------------- perception: video ------------------------------

def test_overview_command_is_deterministic(tmp_path):
    cmd = video.build_overview_command("clip.mp4", fps=2.0, out_dir=str(tmp_path / "ov"))
    assert cmd[:2] == ["ffmpeg", "-hide_banner"]
    assert "-i" in cmd and "clip.mp4" in cmd
    assert "fps=2.0" in cmd
    assert cmd[-1].endswith("frame_%05d.png")


def test_zoom_burst_command_and_validation(tmp_path):
    cmd = video.build_zoom_command(
        "clip.mp4", start_sec=12.5, duration_sec=1.5, fps=30.0,
        crop="320:240:100:50", out_dir=str(tmp_path / "z"),
    )
    assert "-ss" in cmd and "12.500" in cmd
    assert "-t" in cmd and "1.500" in cmd
    joined = " ".join(cmd)
    assert "fps=30.0" in joined and "crop=320:240:100:50" in joined
    assert cmd[-1].endswith("burst_%05d.png")

    for bad in (
        lambda: video.build_overview_command("clip.mp4", fps=0),
        lambda: video.build_zoom_command("clip.mp4", start_sec=-1),
        lambda: video.build_zoom_command("clip.mp4", start_sec=1, duration_sec=0),
    ):
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError for invalid arguments")


def test_video_execute_reports_missing_ffmpeg(monkeypatch):
    monkeypatch.setattr(video, "ffmpeg_path", lambda: None)
    result = video.extract_overview("clip.mp4")
    assert result["ok"] is False
    assert "ffmpeg not installed" in result["reason"]


# ----------------------------- autonomy: ledger ------------------------------

def test_ledger_atomic_resume(tmp_path):
    path = tmp_path / "task_ledger.json"
    ledger = TaskLedger.load_or_create(path, "ship it", max_hours=1)
    assert ledger.data["goal"] == "ship it"
    assert ledger.begin_iteration() == 1
    ledger.record_hypothesis("h1")
    ledger.record_hypothesis("h1")
    ledger.record_failure({"iteration": 1, "error": "boom"})
    ledger.record_artifact("artifact.html")
    ledger.record_score(42.5)
    ledger.finish("completed")

    resumed = TaskLedger.load_or_create(path)
    assert resumed.data["status"] == "completed"
    assert resumed.data["tried_hypotheses"] == ["h1"]
    assert len(resumed.data["failures"]) == 1
    assert resumed.data["best_score"] == 42.5
    assert resumed.data["iteration"] == 1
    assert set(json.loads(path.read_text(encoding="utf-8"))) >= {"goal", "status", "iteration"}


# --------------------------- autonomy: taste gate ----------------------------

def test_design_taste_score_pure():
    good = {
        "page_errors": 0, "console_errors": 0, "semanticTags": 6,
        "bodyFontPx": 16, "scrollWidth": 1280, "clientWidth": 1280,
        "contrast": 8.0, "interactiveCount": 4, "zeroSizeInteractive": 0,
        "screenshots": True,
    }
    result = gate.score_from_metrics(good)
    assert result["score"] == 100
    assert result["passed"] is True
    assert all(result["checks"].values())

    bad = dict(good, console_errors=2, scrollWidth=1400, contrast=2.0)
    failed = gate.score_from_metrics(bad)
    assert failed["passed"] is False
    assert "zero_console_error" not in [k for k, v in failed["checks"].items() if v]


# -------------------------- autonomy: runner smoke ---------------------------

def test_persistent_runner_two_iterations(tmp_path):
    calls: list[str] = []

    def step(i, role, ledger):
        calls.append(role)
        return {"role": role, "score": i * 10, "artifacts": [f"iter{i}.html"]}

    result = runner.run_loop(
        "smoke goal", tmp_path, max_hours=1, max_iterations=2, step_fn=step,
    )
    assert result["iterations_run"] == 2
    assert len(calls) == 2
    assert calls[0] == "Architect" and calls[1] == "Implementer"
    summary = result["summary"]
    assert summary["best_score"] == 20
    assert summary["artifacts"] == 2
    assert (tmp_path / "task_ledger.json").exists()


def test_persistent_runner_records_step_failure(tmp_path):
    def step(i, role, ledger):
        raise RuntimeError("injected failure")

    result = runner.run_loop(
        "failing goal", tmp_path, max_hours=1, max_iterations=1, step_fn=step,
    )
    assert result["summary"]["failures"] == 1
