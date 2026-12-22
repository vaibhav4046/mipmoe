"""ReSkill co-evolution loop around the interactive self-healing eval.

Runs up to three generations. On failure it snapshots SKILL.md into
skills/.versions/, appends deduplicated failure-derived rules under the
``## Evolved Failure Patches`` heading, then re-runs the suite.
"""
from __future__ import annotations

import argparse
import datetime
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL_FILE = ROOT / "skills" / "mipmoe-self-heal-eval" / "SKILL.md"
VERSIONS_DIR = ROOT / "skills" / ".versions"
REPORT_FILE = ROOT / "eval_outputs" / "eval_report.json"
PATCH_HEADING = "## Evolved Failure Patches"


def snapshot_skill(generation: int) -> Path:
    VERSIONS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    destination = VERSIONS_DIR / f"SKILL_gen{generation}_{stamp}.md"
    shutil.copy2(SKILL_FILE, destination)
    return destination


def append_patch(generation: int, failures: list[dict]) -> int:
    """Append new, deduplicated rules under the patch heading. Returns count added."""
    text = SKILL_FILE.read_text(encoding="utf-8")
    if PATCH_HEADING not in text:
        text = text.rstrip() + f"\n\n{PATCH_HEADING}\n"
    lines = text.splitlines(keepends=True)

    heading_index = next(
        i for i, line in enumerate(lines) if line.strip() == PATCH_HEADING
    )
    insert_at = heading_index + 1
    while insert_at < len(lines) and (
        not lines[insert_at].strip()
        or lines[insert_at].strip().startswith("- ")
        or lines[insert_at].startswith("  ")
    ):
        insert_at += 1

    existing = {line.strip() for line in lines if line.strip().startswith("- ")}
    new_rules: list[str] = []
    for failure in failures:
        errors = failure.get("last_errors") or []
        failed_checks = [
            c for c in (failure.get("checks") or []) if ": FAIL" in c
        ]
        raw_detail = "; ".join(str(x) for x in (errors + failed_checks)[:2]) or "assertion failed"
        detail = " ".join(raw_detail.replace("`", "").split())[:180]
        rule = f"- [gen-{generation}] Task `{failure['task']}`: prevent `{detail}`"
        if rule not in existing:
            new_rules.append(rule + "\n")
            existing.add(rule)

    lines[insert_at:insert_at] = new_rules
    SKILL_FILE.write_text("".join(lines), encoding="utf-8")
    return len(new_rules)


def main() -> int:
    parser = argparse.ArgumentParser(description="ReSkill interactive self-healing loop")
    parser.add_argument("--generations", type=int, default=3)
    parser.add_argument("--eval-script", default=str(ROOT / "tests" / "self_healing_eval.py"))
    args = parser.parse_args()

    for generation in range(1, args.generations + 1):
        print(f"\n================ ReSkill generation {generation}/{args.generations} ================")
        subprocess.run([sys.executable, args.eval_script], cwd=str(ROOT), check=False)
        if not REPORT_FILE.exists():
            print("[ReSkill] No eval_report.json produced. Is the MipMoE server on :8080?")
            return 1

        report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
        results = report.get("results", [])
        passed = sum(1 for item in results if item.get("passed"))
        total = len(results)
        print(f"[ReSkill gen {generation}] Score: {passed}/{total} "
              f"(backend_mode={report.get('backend_mode')})")
        if passed == total:
            print("[ReSkill] All interactive checks passed; skill bundle promoted.")
            return 0

        failures = [item for item in results if not item.get("passed")]
        snapshot_skill(generation)
        added = append_patch(generation, failures)
        print(f"[ReSkill] Archived previous skill; appended {added} new rule(s).")

    print("[ReSkill] Reached the generation cap without 100% pass.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
