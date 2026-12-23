"""Agent skill certification derived from automated test pass rates.

A score is ``passed / total`` of real test results, never a self-report. The
certificate records the evidence hash so a changed result set invalidates it.
Levels: uncertified < 0.80 <= bronze < 0.90 <= silver < 0.95 <= gold.
"""
from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

LEVELS = ((0.95, "gold"), (0.90, "silver"), (0.80, "bronze"))
MIN_TESTS = 3  # a pass rate over fewer tests says nothing


def level_for(score: float, total: int) -> str:
    if total < MIN_TESTS:
        return "uncertified"
    return next((name for floor, name in LEVELS if score >= floor), "uncertified")


def counts_from_junit(xml_path: str | Path) -> tuple[int, int]:
    """(passed, total) from a pytest ``--junitxml`` file; skips are not counted."""
    root = ET.parse(xml_path).getroot()
    passed = total = 0
    for case in root.iter("testcase"):
        if case.find("skipped") is not None:
            continue
        total += 1
        if case.find("failure") is None and case.find("error") is None:
            passed += 1
    return passed, total


def certify(skill: str, passed: int, total: int, evidence: str = "") -> dict:
    if passed < 0 or total < 0 or passed > total:
        raise ValueError("passed must be within 0..total")
    score = passed / total if total else 0.0
    return {
        "skill": skill,
        "passed": passed,
        "total": total,
        "score": round(score, 4),
        "level": level_for(score, total),
        "evidence_sha256": hashlib.sha256(evidence.encode("utf-8")).hexdigest(),
        "issued": datetime.now(timezone.utc).isoformat(),
    }


def certify_junit(skill: str, xml_path: str | Path) -> dict:
    path = Path(xml_path)
    passed, total = counts_from_junit(path)
    return certify(skill, passed, total, path.read_text(encoding="utf-8", errors="replace"))


def save_certificate(cert: dict, root: str | Path) -> Path:
    folder = Path(root) / "certificates"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{cert['skill']}.json"
    path.write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    return path
