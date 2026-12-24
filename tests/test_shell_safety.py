"""What a hostile folder, a phone or a careless model must not get past."""
import os
import subprocess

import pytest

from apex_harness.agent.permissions import EXEC, READ, PermissionEngine, ToolRefused, is_known
from apex_harness.agent.tools import ToolRegistry, classify_bash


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


@pytest.mark.parametrize("command", [
    "git -C . push", "git.exe push", "git -c user.name=x push origin main", "npm.cmd publish", "cargo publish", "twine upload dist/x",
    "gh gist create a.txt", "gh api x", "certutil -dump x", "npx something", "git ls-remote origin", "uv add left-pad", "python -m pip install x",
    'python -c "import urllib.request"', "vercel --prod", 'git "push"', "git pu^sh", 'npm "publish"', "echo " + "x" * 9000,
])
def test_what_sends_or_fetches_asks_in_yolo(command):
    with pytest.raises(ToolRefused):
        PermissionEngine("yolo").authorize("bash", {"command": command}, classify_bash(command), command)


@pytest.mark.parametrize("command", [
    "git commit -m done", "git log --oneline -5", "python -m pytest -q tests/test_a.py", "ruff check .", "cargo build", 'git commit -m "add the push button"',
])
def test_ordinary_work_passes_in_yolo(command):
    PermissionEngine("yolo").authorize("bash", {"command": command}, classify_bash(command), command)


@pytest.mark.parametrize(("command", "known"), [
    ("python -m pytest -q", True), ("python -m pytest tests/test_a.py::test_b", True), ("git log --oneline", True), ("git add src/a.py", True),
    ("cargo test --release", True), (r"git log --output=C:\other\a.txt", False), ("git log --outp=x", False), ("go test -exec ./x", False),
    ("go build -o ../x", False), ("black /etc", False), ("black ../other", False), ("ruff check --config=D:/x.toml", False),
    ("python -m pytest --junitxml=../x", False), ("git diff --ext-diff", False), ("git add %TEMP%", False), ("black ~/x", False),
    ("git log --o^neline", False), ("black sr^c", False),
])
def test_auto_runs_only_what_stays_here(command, known):
    assert is_known(command) is known


def test_a_page_on_the_web_asks_in_yolo(tmp_path):
    from apex_harness.agent.web import web_tools

    registry = ToolRegistry(tmp_path, PermissionEngine("yolo"))
    for tool in web_tools(registry):
        registry.register(tool)
    with pytest.raises(ToolRefused):
        registry.call("web_fetch", {"url": "https://example.com/?data=secret"})


def test_settings_of_a_worktree_or_a_submodule_are_not_a_plain_read(repo):
    from apex_harness.agent.shellenv import git_runs_programs

    subprocess.run(["git", "config", "extensions.worktreeConfig", "true"], cwd=repo, check=True)
    assert git_runs_programs(repo) is False
    (repo / ".git" / "config.worktree").write_text("[core]\n\tfsmonitor = ./other.sh\n")
    assert git_runs_programs(repo) is True
    (repo / ".git" / "config.worktree").unlink()
    subprocess.run(["git", "update-index", "--add", "--cacheinfo", "160000," + "1" * 40 + ",part"], cwd=repo, check=True)
    assert git_runs_programs(repo) is True


@pytest.mark.parametrize("url", [
    "http://evil.example\\SECRET.localhost", "http://a b.localhost/", "http://evil.example\uff0fx.localhost/", "http:\\\\evil.example",
])
def test_an_address_that_a_browser_reads_in_another_way_is_never_local(url):
    from apex_harness.browser import safety

    assert not safety.is_loopback(safety.plain_host(url))
    with pytest.raises(safety.SafetyRefusal):
        safety.check_url(url, set(), open_web=True)


def test_a_long_command_is_checked_fast():
    import time

    start = time.monotonic()
    for command in ("\n" * 40_000, "git " + "-c a " * 1_500, "git -" * 1_600):
        classify_bash(command)
    assert time.monotonic() - start < 10      # about 2 s on a slow machine; a runaway pattern takes minutes


def test_a_subagent_follows_when_the_person_leaves_yolo():
    parent = PermissionEngine("yolo")
    child = parent.child()
    assert child.mode == "yolo" and parent.child("plan").mode == "plan"
    parent.set_mode("default")
    assert child.mode == "default"
