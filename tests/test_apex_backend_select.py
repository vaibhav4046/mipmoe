"""Tests for shootout-driven backend selection and its serve wiring."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from apex_harness import cli  # noqa: E402
from apex_harness.backends import select  # noqa: E402

# 131072 has two llama rows: the faster one must win.
# Every 99 tok/s mantissa row in "extra" is excluded for one reason each.
FAKE = {
    "rows": [
        {"backend": "llama", "n_ctx": 65536, "supported": True, "server_tok_s": 3.0, "needle_recall": "PASS"},
        {"backend": "llama", "n_ctx": 131072, "supported": True, "server_tok_s": 7.0, "needle_recall": "PASS"},
        {"backend": "llama", "n_ctx": 131072, "supported": True, "server_tok_s": 9.0, "needle_recall": "PASS"},
        {"backend": "llama", "n_ctx": 1048576, "supported": True, "server_tok_s": 4.0, "needle_recall": "PASS"},
    ],
    "extra": [
        {"backend": "mantissa", "n_ctx": 131072, "supported": True, "server_tok_s": 99.0, "needle_recall": "FAIL"},
        {"backend": "mantissa", "n_ctx": 131072, "supported": False, "server_tok_s": 99.0, "needle_recall": "PASS"},
        {"backend": "mantissa", "n_ctx": 131072, "supported": True, "server_tok_s": None, "needle_recall": "PASS"},
        {"backend": "mantissa", "n_ctx": 131072, "supported": True, "server_tok_s": True, "needle_recall": "PASS"},
        {"backend": "mantissa", "n_ctx": 262144, "supported": True, "server_tok_s": 12.0, "needle_recall": "PASS"},
    ],
}


@pytest.fixture()
def shootout(tmp_path: Path) -> Path:
    path = tmp_path / "backend_shootout.json"
    path.write_text(json.dumps(FAKE), encoding="utf-8")
    return path


def test_exact_match_picks_the_highest_tok_s(shootout: Path) -> None:
    row = select.select_backend(131072, shootout)
    assert row["selected_by"] == select.EXACT
    assert row["measured_n_ctx"] == 131072
    assert row["server_tok_s"] == 9.0
    assert row["source"] == "rows"


def test_largest_measured_ctx_below_the_request(shootout: Path) -> None:
    row = select.select_backend(300000, shootout)
    assert row["selected_by"] == select.LARGEST_LE
    assert row["measured_n_ctx"] == 262144
    assert row["source"] == "extra"  # every list-valued key is flattened


def test_smallest_measured_ctx_when_nothing_is_below(shootout: Path) -> None:
    row = select.select_backend(1024, shootout)
    assert row["selected_by"] == select.SMALLEST
    assert row["measured_n_ctx"] == 65536
    assert row["backend"] == "llama"


def test_failed_unsupported_and_unmeasured_rows_are_excluded(shootout: Path) -> None:
    for ctx in (65536, 131072, 262144, 1048576):
        row = select.select_backend(ctx, shootout)
        assert row["server_tok_s"] != 99.0, row


def test_no_eligible_rows_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.json"
    path.write_text(json.dumps({"rows": [
        {"backend": "llama", "n_ctx": 4096, "supported": False},
        {"backend": "llama", "n_ctx": 4096, "supported": True, "needle_recall": "FAIL"},
    ]}), encoding="utf-8")
    with pytest.raises(LookupError):
        select.select_backend(4096, path)


# CLI wiring. Auto resolves the engine through detection; the shootout supplies numbers only.

@pytest.mark.parametrize("ctx", ["131072", "1048576", "2000000"])
def test_serve_auto_never_replays_recorded_command_lines(ctx: str, capsys) -> None:
    rc = cli.main(["serve", "--ctx", ctx])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.strip()
    # the shootout's recorded engine args hold another machine's paths
    assert "opencode" not in out


def test_serve_llama_uses_the_requested_ctx(capsys) -> None:
    rc = cli.main(["serve", "--backend", "llama", "--ctx", "131072"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "-c 131072" in out
