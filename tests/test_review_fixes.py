"""Faults found by the security review of 24 December: each test failed before its fix."""
import asyncio
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from apex_harness import engine_release, library, setup_wizard
from apex_harness.agent import longmemory
from apex_harness.agent.jobs import Jobs, run_tree
from apex_harness.agent.loop import Agent
from apex_harness.agent.permissions import EXEC, READ, PermissionDenied, PermissionEngine, Risk
from apex_harness.agent.reach import Reach
from apex_harness.agent.terminal import printable
from apex_harness.agent.tools import ToolError, ToolRegistry
from apex_harness.server import agent_api, models_api
from tests.test_agent_live import Model, reply
from tests.test_chat_agent import web  # noqa: F401


@pytest.mark.parametrize("pattern", ["../*", "**/../../*", "C:/*", "/etc/*"])
def test_grep_cannot_read_outside_the_folder(tmp_path, pattern):
    folder = tmp_path / "work"
    folder.mkdir()
    (tmp_path / "token").write_text("secret-token\n", "utf-8")
    registry = ToolRegistry(folder, PermissionEngine("default"))
    with pytest.raises(ToolError, match="relative"):
        registry.call("grep", {"pattern": "secret", "glob": pattern})


def test_a_command_that_the_person_refused_is_not_done_another_way(tmp_path):
    command = "cat > x.txt << 'EOF'\nhi\nEOF"
    model = Model(reply(name="bash", args={"command": command}), reply("stopped"))
    agent = Agent(model, tmp_path, approver=lambda request: False, allow=("write_file",))
    model.agent = agent
    asyncio.run(agent.run("write it"))
    assert not (tmp_path / "x.txt").exists() and model.seen[1][-1]["content"].startswith("REFUSED")


def test_the_page_cannot_start_the_agent_when_the_key_is_off(web, monkeypatch):  # noqa: F811
    monkeypatch.setenv("APEX_AUTH", "off")
    assert web.client.post("/ui/api/agent/send", json={"text": "do it"}, headers={"sec-fetch-site": "same-origin"}).status_code == 403


def test_pages_cannot_be_framed(web):  # noqa: F811
    assert web.client.get("/ui/chat").headers["x-frame-options"] == "DENY"


def test_invisible_characters_are_shown_in_what_you_approve():
    for mark in "\u200c\u200d\ufe0f\u3164\u180e":
        assert mark not in printable(f"rm{mark}x")


# -- the last review, 24 December -------------------------------------------------------------------------------------

SLEEP = f'"{sys.executable}" -c "import time; time.sleep(60)"'


def test_a_download_from_a_new_site_is_not_a_free_read():
    reach = SimpleNamespace(_found=set(), _approved=set(), _live=None, _acts=set(), _host=Reach._host)
    assert Reach._risk(reach, "browser_download", {"url": "https://value.example.org/x"}).level == EXEC


def test_plan_mode_does_not_type_or_click_on_an_approved_site():
    for tool in ("browser_type", "browser_click"):
        with pytest.raises(PermissionDenied):
            PermissionEngine(mode="plan").authorize(tool, {}, Risk(READ, "presses and types", "web"))


@pytest.mark.skipif(os.name != "nt", reason="the /usr folders are right off Windows")
def test_windows_loads_no_library_from_a_folder_that_others_can_make(monkeypatch, tmp_path):
    looked = []
    monkeypatch.setenv("PATH", "")
    for key in [k for k in os.environ if k.startswith("CUDA_PATH")]:
        monkeypatch.delenv(key)
    monkeypatch.setattr(engine_release, "home", lambda: tmp_path)
    monkeypatch.setattr(Path, "is_file", lambda self: looked.append(self.as_posix()) or False)
    engine_release.nvidia_dirs()
    assert not [p for p in looked if p.startswith("/usr")]


def test_two_skill_files_that_differ_only_in_case_are_refused(tmp_path):
    with pytest.raises(ValueError, match="upper and lower case"):
        library.Library(tmp_path / "lib", tmp_path).add_skill("x", [("SKILL.md", "shown"), ("skill.md", "other")])
    assert not (tmp_path / "lib" / "installed" / "x").exists()


def test_a_wish_that_loses_its_not_is_not_the_persons_wish():
    said = "Please do not push to the main branch without asking me first."
    assert not longmemory._said_by_person("Push to the main branch without asking.", said)
    assert longmemory._said_by_person("Do not push to the main branch without asking first.", said)


@pytest.mark.parametrize("text", ["The router password for the office is Zx9!kqLm", "password hunter2",
                                  "My password for the server is S3cret!x9"])
def test_usual_password_sentences_are_secrets(text):
    assert longmemory.has_secret(text)


@pytest.mark.parametrize("text", ["The password manager is Bitwarden.", "The password policy is strict.", "Reset the password tomorrow."])
def test_talk_about_passwords_is_not_a_secret(text):
    assert not longmemory.has_secret(text)


def test_the_time_limit_ends_the_whole_command(tmp_path):
    start = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        run_tree(SLEEP, tmp_path, 1)
    assert time.monotonic() - start < 20


def test_stop_ends_the_command_that_the_agent_waits_for(tmp_path):
    jobs = Jobs(lambda text: None)

    def press_stop():
        while not jobs.front:
            time.sleep(0.05)
        jobs.close()

    start = time.monotonic()
    threading.Thread(target=press_stop, daemon=True).start()
    run_tree(SLEEP, tmp_path, 60, jobs.front)
    assert time.monotonic() - start < 20 and not jobs.front


def test_a_model_that_does_not_load_is_not_saved(monkeypatch, tmp_path):
    saved = {"model": "old.gguf"}
    monkeypatch.setattr(setup_wizard, "look", lambda folder: SimpleNamespace(vram_gib=6.0))
    monkeypatch.setattr(setup_wizard, "_read_saved", lambda: dict(saved))
    monkeypatch.setattr(setup_wizard, "_save", lambda **values: saved.update(values))
    monkeypatch.setattr(setup_wizard, "own_engine", lambda: None)
    monkeypatch.setattr(setup_wizard, "_answers", lambda port: False)

    def fail(path, vram):
        raise RuntimeError("bad model")

    monkeypatch.setattr(setup_wizard, "_start_engine", fail)
    assert models_api._use(tmp_path / "broken.gguf").status_code == 500
    assert saved["model"] == "old.gguf"


def test_stop_keeps_the_answer_that_is_on_the_screen(monkeypatch):
    chat = agent_api.Chat()
    monkeypatch.setattr(chat, "save", lambda: None)
    chat.stopped, chat.partial = True, "Half of the answer"
    with agent_api._lock:
        chat._idle()
    assert [e.get("text") for e in chat.events][-2:] == ["Half of the answer", "Stopped."]


def test_the_downloaded_engine_starts_in_its_own_folder(monkeypatch, tmp_path):
    from apex_harness.backends.llama_backend import LlamaBackend

    binary, model = tmp_path / "engine" / "llama-server.exe", tmp_path / "m.gguf"
    binary.parent.mkdir()
    binary.touch()
    model.touch()
    monkeypatch.setattr(engine_release, "installed_binary", lambda: binary)
    monkeypatch.setattr(engine_release, "library_env", lambda path: {})
    monkeypatch.chdir(tmp_path)
    backend = LlamaBackend()
    backend.binary = str(binary)
    cmd = backend.launch_command("m.gguf", 4096, 8080)
    assert cmd.cwd == str(binary.parent) and str(model.resolve()) in cmd


@pytest.mark.parametrize("text", ["Added mul(a, b) to calc.py and test_mul to test_calc.py; tests passed.",
                                  "Add a function mul(a, b) to calc.py and a test for it in test_calc.py.",
                                  "The add() function in calc.py now returns a + b.", "A file named hello.txt was created containing the word hi.", "The user decided to fix calc.py to resolve the failing test."])
def test_a_log_of_finished_work_is_not_a_memory(text):
    assert longmemory._is_work_log(text, "fact")


@pytest.mark.parametrize(("text", "kind"), [("The billing service now uses SQLite instead of PostgreSQL.", "fact"),
                                            ("The user's cat is named Biscuit.", "fact"), ("Run the tests before a commit.", "preference"),
                                            ("We decided to use PostgreSQL 16 for billing.", "decision")])
def test_lasting_facts_are_still_memories(text, kind):
    assert not longmemory._is_work_log(text, kind)


def test_memory_tries_again_when_the_person_is_quiet(monkeypatch):
    called = threading.Event()
    monkeypatch.setattr(agent_api, "LEARN_AFTER_S", 0.05)
    monkeypatch.setattr(agent_api, "_learn_left_chats", lambda port, current: called.set())
    agent_api._learn_later(8088)
    assert called.wait(5)


@pytest.mark.parametrize(("free", "batch"), [(6001, "1024"), (3000, "256"), (None, "256")])
def test_the_fast_reading_batch_is_used_only_with_room_on_the_card(monkeypatch, free, batch):
    from apex_harness.backends import llama_backend

    monkeypatch.setattr(llama_backend, "_card_free_mib", lambda: free)
    backend = llama_backend.LlamaBackend()
    backend.binary = "llama-server"
    monkeypatch.setattr(backend, "_require", lambda: None)
    cmd = backend.launch_command("m.gguf", 32768, 8080, resident_cpu_moe_layers=26, ubatch=1024)
    assert cmd[cmd.index("-ub") + 1] == batch


def test_a_search_page_that_wants_a_person_is_said_in_the_chat_once():
    from apex_harness.agent.websearch import NEEDS_PERSON
    from apex_harness.server import agent_api

    chat = agent_api.Chat()
    event = {"type": "tool_result", "tool": "web_search", "arguments": {"query": "x"}, "is_error": False,
             "content": f"Until then: Wikipedia.\n{NEEDS_PERSON}"}
    chat.show(event)
    chat.show(event)
    notes = [e["text"] for e in chat.events if e["type"] == "note"]
    assert len(notes) == 1 and 'press "I do it"' in notes[0]
