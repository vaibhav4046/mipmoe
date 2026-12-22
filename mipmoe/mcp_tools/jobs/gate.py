"""The ONLY place an application can leave the machine, behind a HARD approval gate.

``submit_application`` raises ``ApprovalRequired`` unless a human approval
record exists for exactly this job and exactly this CV text (its SHA-256).
The approval is spent on use, so each approval buys one submission. The
built-in submitter is a dry run that writes an outbox file; nothing is sent.
``approval_required`` exists so the contract is visible at call sites; passing
anything but True is an error, not a switch.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

from ...governance.enforce import enforce
from .tracker import Tracker


class ApprovalRequired(PermissionError):
    pass


class Submitter(Protocol):
    def submit(self, job: dict, cv_tex: str) -> dict: ...


class DryRunSubmitter:
    """Records what WOULD be submitted. Sends nothing, contacts nothing."""

    def __init__(self, outbox: str | Path) -> None:
        self.outbox = Path(outbox)

    def submit(self, job: dict, cv_tex: str) -> dict:
        self.outbox.mkdir(parents=True, exist_ok=True)
        path = self.outbox / f"job-{job['id']}.dryrun.json"
        path.write_text(json.dumps({"dry_run": True, "company": job["company"], "title": job["title"],
                                    "cv_chars": len(cv_tex)}, indent=2), encoding="utf-8")
        return {"dry_run": True, "outbox": str(path)}


def approve(tracker: Tracker, job_id: int, approved_by: str, action: str = "submit") -> int:
    """A human approves submitting the job's CURRENT CV. Editing the CV voids it."""
    cv = tracker.latest_cv(job_id)
    if cv is None:
        raise ApprovalRequired(f"job {job_id} has no CV to approve")
    approval = tracker.record_approval(job_id, action, cv["sha256"], approved_by)
    tracker.set_status(job_id, "approved")
    return approval


def submit_application(
    tracker: Tracker, job_id: int, submitter: Submitter, *, approval_required: bool = True,
    agent_id: str | None = None, action: str = "submit",
) -> dict:
    if approval_required is not True:
        raise ValueError("approval_required cannot be disabled")
    if agent_id:  # an agent identity can never carry this action (policy denies submit_external)
        decision = enforce(agent_id, "submit_external", tool="jobs.submit", force=True)
        if not decision.allowed:  # audit mode logs instead of raising; still no submission
            raise ApprovalRequired(f"agent {agent_id} may not submit: {decision.reason}")
    job, cv = tracker.get_job(job_id), tracker.latest_cv(job_id)
    if job is None or cv is None:
        raise ApprovalRequired(f"job {job_id} has no CV to submit")
    approval = tracker.find_approval(job_id, action, cv["sha256"])
    if approval is None:
        raise ApprovalRequired(f"job {job_id}: no human approval record for this CV (approval_required=True)")
    if not tracker.consume_approval(approval):
        raise ApprovalRequired(f"job {job_id}: approval already used")
    result = submitter.submit(job, cv["tex"])
    tracker.set_status(job_id, "submitted_dry_run" if result.get("dry_run") else "approved")
    return result
