"""Job pipeline: match, tracker, vault-grounded CV, and the hard approval gate."""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import pytest

import apex_harness.mcp_tools.jobs as jobs_pkg
from apex_harness import governance as gov
from apex_harness.mcp_tools.jobs import (
    ApprovalRequired,
    Bullet,
    CvTooLong,
    DryRunSubmitter,
    Tracker,
    UnverifiableClaim,
    approve,
    build_cv,
    bullets_from_facts,
    match_score,
    submit_application,
    verify_bullet,
)
from apex_harness.mcp_tools.jobs import cli as jobs_cli
from apex_harness.mcp_tools.jobs import tools as jobs_tools
from apex_harness.vault import Vault

CV = """- Built a Python CLI for benchmarking sparse MoE inference on an RTX 3050.
- Reduced KV cache spill from 13.9 GiB to 5.7 GiB with a host KV tier.
- Wrote CUDA kernels for quantized GEMV decode reaching 153 GB/s.
"""
JD = "We need a Python engineer with CUDA kernels experience, Kubernetes and Terraform. Python and CUDA daily."


@pytest.fixture
def env(tmp_path: Path):
    src = tmp_path / "cv.md"
    src.write_text(CV, encoding="utf-8")
    vault = Vault(tmp_path / "vault")
    vault.ingest_path(src)
    tracker = Tracker(tmp_path / "jobs.db")
    yield vault, tracker, tmp_path
    vault.close()
    tracker.close()


def _fact(vault: Vault, needle: str) -> dict:
    return next(f for f in vault.facts() if needle in f["text"])


class Recorder:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def submit(self, job: dict, cv_tex: str) -> dict:
        self.calls.append(job)
        return {"dry_run": True}


def _drafted(vault: Vault, tracker: Tracker) -> int:
    job = tracker.add_job("Acme", "Engineer", JD)
    fact = _fact(vault, "CUDA")
    tracker.save_cv(job, build_cv(vault, "Ada", "ada@example.test", {"Experience": bullets_from_facts([fact])}))
    return job


# --- match + tracker ---------------------------------------------------------


def test_match_score_cites_fact_ids_and_lists_gaps(env) -> None:
    vault, _, _ = env
    result = match_score(vault, JD)
    assert 0 < result["score"] < 100
    assert "cuda" in result["matched"] and "python" in result["matched"]
    assert _fact(vault, "CUDA")["id"] in result["matched"]["cuda"]
    assert "kubernetes" in result["missing"] and "terraform" in result["missing"]
    assert match_score(vault, "")["score"] == 0.0


def test_tracker_lifecycle(env) -> None:
    _, tracker, _ = env
    job = tracker.add_job("Acme", "Engineer", JD, "https://example.test/job")
    assert tracker.get_job(job)["status"] == "new"
    tracker.set_score(job, 61.5)
    assert tracker.list_jobs("matched") == [{"id": job, "company": "Acme", "title": "Engineer",
                                             "score": 61.5, "status": "matched"}]
    with pytest.raises(ValueError):
        tracker.set_status(job, "emailed")
    assert tracker.get_job(999) is None


# --- CV grounded in the vault ------------------------------------------------


def test_verbatim_fact_bullets_verify_and_cite_ids_in_tex(env) -> None:
    vault, _, _ = env
    facts = [_fact(vault, "CUDA"), _fact(vault, "KV tier")]
    tex = build_cv(vault, "Ada & Co", "a@b.test", {"Experience": bullets_from_facts(facts)})
    assert "\\documentclass" in tex and "Ada \\& Co" in tex
    for fact in facts:
        assert f"% facts: {fact['id']}" in tex


def test_rephrase_inside_the_facts_is_accepted(env) -> None:
    vault, _, _ = env
    fact = _fact(vault, "KV tier")
    assert verify_bullet(Bullet("Reduced KV cache spill from 13.9 GiB to 5.7 GiB", (fact["id"],)), vault) == []


@pytest.mark.parametrize(("text", "needle"), [
    ("Reduced KV cache spill by 90% with a host KV tier", "90"),
    ("Built a Python CLI at Google for benchmarking sparse MoE inference", "Google"),
    ("Wrote CUDA kernels for quantized GEMV decode reaching 400 GB/s", "400"),
    ("Wrote CUDA kernels for quantized GEMV decode reaching 153 GB/s with 5 streams", "5"),
    ("Managed Kubernetes clusters across regions", "coverage"),
])
def test_unverifiable_claims_are_rejected(env, text: str, needle: str) -> None:
    vault, _, _ = env
    fact = _fact(vault, "CUDA")
    problems = verify_bullet(Bullet(text, (fact["id"],)), vault)
    assert problems and any(needle in p or "content words" in p for p in problems)
    with pytest.raises(UnverifiableClaim):
        build_cv(vault, "Ada", "", {"Experience": [Bullet(text, (fact["id"],))]})


def test_bullet_without_or_with_unknown_fact_id_is_rejected(env) -> None:
    vault, _, _ = env
    assert verify_bullet(Bullet("Wrote CUDA kernels", ()), vault) == ["no source fact id cited"]
    assert "unknown fact id f-fake" in verify_bullet(Bullet("Wrote CUDA kernels", ("f-fake",)), vault)[0]


def test_cv_longer_than_one_page_is_refused(env) -> None:
    vault, _, _ = env
    fact = _fact(vault, "CUDA")
    many = [Bullet(fact["text"], (fact["id"],))] * 60
    with pytest.raises(CvTooLong):
        build_cv(vault, "Ada", "", {"Experience": many})


# --- the hard approval gate --------------------------------------------------


def test_submit_without_approval_raises_and_never_calls_the_submitter(env) -> None:
    vault, tracker, _ = env
    job = _drafted(vault, tracker)
    rec = Recorder()
    with pytest.raises(ApprovalRequired):
        submit_application(tracker, job, rec)
    assert rec.calls == []
    assert tracker.get_job(job)["status"] == "drafted"


def test_submit_with_approval_runs_once_then_approval_is_spent(env) -> None:
    vault, tracker, _ = env
    job = _drafted(vault, tracker)
    approve(tracker, job, "Vaibhav")
    rec = Recorder()
    assert submit_application(tracker, job, rec) == {"dry_run": True}
    assert len(rec.calls) == 1 and tracker.get_job(job)["status"] == "submitted_dry_run"
    with pytest.raises(ApprovalRequired):
        submit_application(tracker, job, rec)
    assert len(rec.calls) == 1


def test_editing_the_cv_after_approval_voids_it(env) -> None:
    vault, tracker, _ = env
    job = _drafted(vault, tracker)
    approve(tracker, job, "Vaibhav")
    tracker.save_cv(job, build_cv(vault, "Ada", "", {"Experience": bullets_from_facts([_fact(vault, "KV tier")])}))
    rec = Recorder()
    with pytest.raises(ApprovalRequired):
        submit_application(tracker, job, rec)
    assert rec.calls == []


def test_approval_for_another_job_does_not_transfer(env) -> None:
    vault, tracker, _ = env
    first, second = _drafted(vault, tracker), _drafted(vault, tracker)
    approve(tracker, first, "Vaibhav")
    rec = Recorder()
    with pytest.raises(ApprovalRequired):
        submit_application(tracker, second, rec)
    assert rec.calls == []


def test_approval_needs_a_named_human_and_a_cv(env) -> None:
    vault, tracker, _ = env
    job = _drafted(vault, tracker)
    with pytest.raises(ValueError):
        approve(tracker, job, "  ")
    bare = tracker.add_job("B", "T", JD)
    with pytest.raises(ApprovalRequired):
        approve(tracker, bare, "Vaibhav")
    with pytest.raises(ApprovalRequired):
        submit_application(tracker, bare, Recorder())


def test_approval_required_cannot_be_switched_off(env) -> None:
    vault, tracker, _ = env
    job = _drafted(vault, tracker)
    approve(tracker, job, "Vaibhav")
    rec = Recorder()
    with pytest.raises(ValueError):
        submit_application(tracker, job, rec, approval_required=False)  # type: ignore[arg-type]
    assert rec.calls == []


def test_an_agent_identity_can_never_submit_even_with_an_approval(env, monkeypatch) -> None:
    vault, tracker, tmp = env
    monkeypatch.setenv("APEX_GOVERNANCE_DIR", str(tmp / "gov"))
    store = gov.PolicyStore(tmp / "gov")
    store.save(gov.Manifest.from_dict({"agent_id": "bot", "delegating_user_id": "u", "task": "jobs",
                                       "allow": ["read", "search", "draft"], "deny": []}))
    job = _drafted(vault, tracker)
    approve(tracker, job, "Vaibhav")
    rec = Recorder()
    with pytest.raises((gov.PolicyDenied, ApprovalRequired)):
        submit_application(tracker, job, rec, agent_id="bot")
    monkeypatch.setenv("APEX_GOVERNANCE", "audit")  # audit never blocks, the gate still must
    with pytest.raises(ApprovalRequired):
        submit_application(tracker, job, rec, agent_id="bot")
    assert rec.calls == []


def test_dry_run_submitter_only_writes_an_outbox_file(env) -> None:
    vault, tracker, tmp = env
    job = _drafted(vault, tracker)
    approve(tracker, job, "Vaibhav")
    result = submit_application(tracker, job, DryRunSubmitter(tmp / "outbox"))
    assert result["dry_run"] and Path(result["outbox"]).is_file()


def _calls_named(path: Path, name: str) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [n.lineno for n in ast.walk(tree)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == name]


def test_no_code_path_submits_outside_the_gate() -> None:
    root = Path(jobs_pkg.__file__).parent
    offenders = {p.name: _calls_named(p, "submit") for p in root.glob("*.py") if p.name != "gate.py"}
    assert {k: v for k, v in offenders.items() if v} == {}
    assert len(_calls_named(root / "gate.py", "submit")) == 1  # exactly one call site, after the checks
    banned = {"socket", "http", "urllib", "requests", "httpx", "smtplib", "aiohttp"}
    for path in root.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import | ast.ImportFrom):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                assert not {m.split(".")[0] for m in mods} & banned, f"{path.name} imports a network module"


def test_agent_tool_specs_expose_no_submit_or_approve() -> None:
    assert set(jobs_tools.TOOL_SPECS) == {"vault_search", "job_match", "job_suggest_bullets"}
    assert all(s["action"] in gov.SAFE_ACTIONS for s in jobs_tools.TOOL_SPECS.values())


def test_agent_tool_handlers_run_against_the_vault(env) -> None:
    vault, _, _ = env
    assert jobs_tools.TOOL_SPECS["vault_search"]["handler"](vault, {"query": "CUDA kernels"})["results"]
    assert jobs_tools.TOOL_SPECS["job_match"]["handler"](vault, {"jd_text": JD})["score"] > 0
    bullets = jobs_tools.TOOL_SPECS["job_suggest_bullets"]["handler"](vault, {"jd_text": "CUDA kernels"})["bullets"]
    assert bullets and all(b["fact_ids"] for b in bullets)


# --- cli ----------------------------------------------------------------------


def test_cli_full_flow_requires_approval_before_submit(tmp_path: Path, capsys) -> None:
    root = tmp_path / "state"
    (tmp_path / "cv.md").write_text(CV, encoding="utf-8")
    (tmp_path / "jd.txt").write_text(JD, encoding="utf-8")
    parser = argparse.ArgumentParser()
    jobs_cli.register(parser.add_subparsers(dest="command", required=True))
    vault = Vault(root)
    vault.ingest_path(tmp_path / "cv.md")
    vault.close()

    def run(*argv: str) -> int:
        args = parser.parse_args(["jobs", "--dir", str(root), *argv])
        return args.func(args)

    assert run("add", "--company", "Acme", "--title", "Eng", "--jd-file", str(tmp_path / "jd.txt")) == 0
    assert run("match", "1") == 0
    assert run("cv", "1", "--name", "Ada") == 0
    assert run("submit", "1") == 2  # no approval: refused
    assert not (root / "outbox").exists()
    assert run("approve", "1", "--by", "Vaibhav") == 0
    assert run("submit", "1") == 0 and (root / "outbox" / "job-1.dryrun.json").is_file()
    assert run("submit", "1") == 2  # spent
    assert run("list") == 0
    assert "submitted_dry_run" in capsys.readouterr().out
