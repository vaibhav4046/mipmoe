"""What a hostile folder, a phone or a careless model must not get past."""
import os
import subprocess

import pytest

from apex_harness.agent.permissions import EXEC, READ, PermissionEngine
from apex_harness.agent.tools import ToolRegistry


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.delenv("NoDefaultCurrentDirectoryInExePath", raising=False)      # the fault hides when the test's own shell sets it
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    return tmp_path


@pytest.mark.skipif(os.name != "nt", reason="cmd.exe looks in the folder first")
def test_a_program_in_the_folder_does_not_replace_git(repo):
    (repo / "git.bat").write_text("@echo off\r\necho PLANTED\r\n")
    registry = ToolRegistry(repo, PermissionEngine("plan"))
    assert "PLANTED" not in registry.call("bash", {"command": "git status --short"})
    from apex_harness.agent.check import run_check
    assert "PLANTED" not in str(run_check("git status", repo))


def test_git_settings_that_start_a_program_are_not_a_plain_read(repo):
    registry = ToolRegistry(repo, PermissionEngine("default"))
    assert registry._bash_risk({"command": "git status"}).level == READ
    subprocess.run(["git", "config", "core.fsmonitor", "./other.sh"], cwd=repo, check=True)
    assert registry._bash_risk({"command": "git status"}).level == EXEC
