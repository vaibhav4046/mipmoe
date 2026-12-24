"""Ways that a model reply, a file or a web page could run, read or send without the person. Nothing here uses the network."""
from __future__ import annotations

import ipaddress
import os
from types import SimpleNamespace

import pytest

from apex_harness import offline
from apex_harness.agent import web
from apex_harness.agent.permissions import PermissionEngine, ToolRefused, is_known, wipes_everything
from apex_harness.agent.reach import Reach
from apex_harness.agent.tools import ToolRegistry

DENY = ("read_file(secrets/*)", "write_file(secrets/*)", "bash(git push*)")


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "k.txt").write_text("TOPSECRET", encoding="utf-8")
    return tmp_path


def refused(folder, tool: str, args: dict, mode: str = "default", deny: tuple = DENY) -> str:
    with pytest.raises(ToolRefused) as caught:
        ToolRegistry(folder, PermissionEngine(mode, deny=deny)).call(tool, args)
    return str(caught.value)


@pytest.mark.parametrize("path", ["./secrets/k.txt", "secrets//k.txt", "docs/../secrets/k.txt"]
                         + (["SECRETS/k.txt", "secrets./k.txt", "Secrets\\K.TXT"] if os.name == "nt" else []))
def test_a_deny_rule_sees_other_spellings_of_a_path(folder, path) -> None:
    assert "deny rule" in refused(folder, "read_file", {"path": path})


def test_a_deny_rule_sees_an_absolute_path(folder) -> None:
    assert "deny rule" in refused(folder, "write_file", {"path": str(folder / "secrets" / "new.txt"), "content": "x"}, "yolo")
    assert not (folder / "secrets" / "new.txt").exists()


@pytest.mark.parametrize("command", ["cat secrets/k.txt", "git show HEAD:secrets/k.txt"])
def test_a_plain_read_command_cannot_show_a_denied_file(folder, command) -> None:
    assert "deny rule hides" in refused(folder, "bash", {"command": command})


@pytest.mark.parametrize("command", ["git  push origin", "echo 1 & git push", 'g"i"t push'])
def test_a_deny_rule_for_a_command_sees_spaces_quotes_and_chains(folder, command) -> None:
    assert "deny rule" in refused(folder, "bash", {"command": command}, "yolo")


def test_a_deny_rule_with_a_wildcard_tool_name_counts() -> None:
    engine = PermissionEngine(deny=("mcp__mail__*",))
    assert engine._matches(engine.deny, "mcp__mail__send", "{}")


def test_an_allow_rule_stays_exact() -> None:
    engine = PermissionEngine(allow=("write_file(docs/*)",))
    assert not engine._matches(engine.allow, "write_file", "/elsewhere/docs/x")


def test_no_tool_reads_the_sign_in_keys(folder) -> None:
    (folder / ".apex" / "auth").mkdir(parents=True)
    (folder / ".apex" / "auth" / "token").write_text("secret-token", encoding="utf-8")
    assert "sign-in keys" in refused(folder, "read_file", {"path": ".apex/auth/token"}, deny=())
    assert "deny rule hides" in refused(folder, "bash", {"command": "cat .apex/auth/token"}, deny=())
    registry = ToolRegistry(folder, PermissionEngine())
    assert "secret-token" not in registry.call("grep", {"pattern": "secret"})


@pytest.mark.parametrize("path", ["sub/.git/config", "a/b/.apex/settings.json"])
def test_accept_edits_asks_before_a_write_into_a_nested_protected_folder(folder, path) -> None:
    assert "protected directory" in refused(folder, "write_file", {"path": path, "content": "x"}, "acceptEdits", deny=())
    assert not (folder / path).exists()


@pytest.mark.parametrize("command", [
    "mypy --install-types --non-interactive", "mypy --install-t --non-in", "pytest --pastebin=all", "mypy @args.txt",
    "git switch -f main", "git switch --discard-changes main", "git branch -M old main",
    "git commit -F../outside.txt", "pytest -c../other.ini", "go vet -vettool=tools/x",
] + (["mypy 'a --install-types '"] if os.name == "nt" else []))
def test_auto_mode_asks_for_these(command) -> None:
    assert not is_known(command)


@pytest.mark.parametrize("command", ["git log --oneline", "git switch -c new", "git commit -m \"it's done\"",
                                     "pytest -q tests/test_a.py", "git diff @"])
def test_auto_mode_still_passes_ordinary_work(command) -> None:
    assert is_known(command)


@pytest.mark.parametrize("command", [
    "del /s /q C:\\*.*", "rm -rf ~/", 'rm -rf "$HOME"/*', "rm -rf /*", "r^d /s /q C:\\", 'powershell -c "Remove-Item C:\\ -Recurse"',
])
def test_yolo_asks_before_a_drive_or_home_is_wiped(command) -> None:
    assert wipes_everything(command)


@pytest.mark.parametrize("command", ["del build\\x.o", "rm -rf build/", "rm ~/notes.txt", "rmdir /s /q dist", "rm -rf ./*"])
def test_an_ordinary_delete_is_not_a_wipe(command) -> None:
    assert not wipes_everything(command)


def test_web_tools_refuse_this_computer_and_its_network_by_a_public_address(monkeypatch) -> None:
    own = "2a00:1450:4000:1::5"
    monkeypatch.setattr(web.psutil, "net_if_addrs", lambda: {"wifi": [SimpleNamespace(address="aa-bb-cc"), SimpleNamespace(address=own)]})
    assert web._own_network(own) and web._own_network(str(ipaddress.ip_address(own) + 1))      # this computer, and the router
    assert not web._own_network("2a00:1450:4000:2::5") and not web._own_network("93.184.216.34")
    monkeypatch.setattr(web.socket, "getaddrinfo", lambda *a, **k: [(None, None, None, "", (own, 80, 0, 0))])
    with pytest.raises(web.WebError, match="not a public address"):
        web.public_addresses("attacker.example", 80)


def test_an_address_without_a_plain_host_always_asks() -> None:
    reach = Reach()
    reach._approved.add("")
    assert reach._risk("browser_navigate", {"url": "http://a.example\\@b.example/"}).level == "exec"


def test_private_mode_refuses_a_reverse_lookup(monkeypatch) -> None:
    monkeypatch.setattr(offline, "_on", True)
    monkeypatch.setattr(offline, "refused", [])
    with pytest.raises(offline.OfflineError):
        offline._audit("socket.getnameinfo", (("93.184.216.34", 0),))


def test_a_rule_that_is_the_whole_command_covers_its_signs_but_a_pattern_does_not():
    from apex_harness.agent.permissions import PermissionEngine

    exact = PermissionEngine("default", allow=("bash(make test && make lint)",))
    pattern = PermissionEngine("default", allow=("bash(make*)",))
    assert exact._matches(exact.allow, "bash", "make test && make lint")
    assert not pattern._matches(pattern.allow, "bash", "make test && make lint")
    assert not exact._matches(exact.allow, "bash", "make test && make lint && del x")


@pytest.mark.parametrize("name", ["CheckOut", "Go to CheckOut", "checkout", "Buy now"])
def test_a_payment_button_is_refused_however_it_is_written(name):
    from apex_harness.browser.safety import SafetyRefusal, check_click_target

    with pytest.raises(SafetyRefusal):
        check_click_target("button", name, False)


def test_a_folder_name_above_the_project_is_not_part_of_a_rule(tmp_path):
    from apex_harness.agent.permissions import PermissionEngine
    from apex_harness.agent.tools import ToolRegistry

    project = tmp_path / "data" / "myrepo"
    project.mkdir(parents=True)
    (project / "a.py").write_text("x = 1\n", encoding="utf-8")
    registry = ToolRegistry(project, PermissionEngine("default", deny=("read_file(data/*)",)))
    assert "x = 1" in registry.call("read_file", {"path": str(project / "a.py")})


@pytest.mark.parametrize(("command", "wipes"), [
    ("docker run --rm alpine ls /", False),
    ("rm -rf \\\n  build", False),
    ("rm -rf \\\n  /", True),
    ("del /q a.txt; C:\\*", True),
    ("rm -rf /", True),
])
def test_the_wipe_alarm_reads_the_command_not_a_flag(command, wipes):
    from apex_harness.agent.permissions import wipes_everything

    assert wipes_everything(command) is wipes


@pytest.mark.parametrize(("command", "denied"), [
    ('git commit -m "tidy; rm unused import"', False),
    ('grep -E "add|rm -rf" notes.txt', False),
    ("ls; rm -rf x", True),
    ('r"m" -rf x', True),
    ('echo "a" & rm x', True),
    ('echo "$(true; rm -rf x)"', True),
])
def test_a_deny_rule_splits_a_line_outside_quotes_only(command, denied):
    from apex_harness.agent.permissions import PermissionEngine

    engine = PermissionEngine("yolo", deny=("bash(rm *)",))
    assert engine._matches(engine.deny, "bash", command) is denied


def test_the_hint_shows_the_command_that_may_run():
    from apex_harness.agent.permissions import PermissionEngine

    engine = PermissionEngine("dontAsk", allow=("bash(python -m pytest test_x[[]1].py)",))
    assert "python -m pytest test_x[1].py" in engine._allowed_hint("bash")


def test_pytest_instafail_is_still_a_known_command():
    from apex_harness.agent.permissions import is_known

    assert is_known("pytest --instafail") and not is_known("mypy --install-types")
