"""Ask a cloud model cleanly: what may not leave is refused, a person reads the rest, and Apex sends nothing."""
import asyncio

import pytest

from apex_harness.agent.cloud import COPY_CHARS, ask_cloud_tool, check_question
from apex_harness.agent.entry import build_agent
from apex_harness.agent.hooks import HookResult
from apex_harness.agent.loop import Agent
from apex_harness.agent.subagent import NEVER_FOR_SUBAGENTS
from benchmarks.docgen import make_docx, make_pdf
from tests.test_agent_live import Model, reply
from tests.test_chat_agent import texts, tools, web  # noqa: F401

CLEAN = "What notice period is usual for a two year office lease in England, and which clauses change it?"
SECRET_LINE = "The tenant pays a penalty of four months of rent when the lease ends early for any reason."


@pytest.fixture
def folder(tmp_path):
    work = tmp_path / "work"
    (work / "sub").mkdir(parents=True)
    (work / "sub" / "notes.txt").write_text("Meeting\n" + SECRET_LINE.replace(" penalty ", " penalty\n   "), "utf-8")
    (work / "lease.pdf").write_bytes(make_pdf([["The landlord may inspect the premises on two business days notice."]]))
    (work / "offer.docx").write_bytes(make_docx(["Our highest offer for the northern warehouse is nine million."]))
    return work


def test_a_general_question_passes(folder):
    for text in (CLEAN, "How do I sum a column in a CSV file with Python? Use and/or, TCP/IP and a ratio of 3.5/4.0.", "Is max_tokens: 4096 a lot?"):
        assert check_question(text, folder) == ([], ""), text


@pytest.mark.parametrize("secret", [
    "sk-ant-api03-abcdefghijklmnop1234", "sk_live_51H8abcdefgh1234567", "AKIAIOSFODNN7EXAMPLE", "ghp_" + "a1" * 18, "github_pat_" + "a1" * 15,
    "xoxb-1234567890-abcdef", "AIza" + "a1" * 17, "hf_" + "a1" * 15, "apex-" + "a1" * 22, "-----BEGIN RSA PRIVATE KEY-----",
    "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.abc", "Authorization: Bearer abcdef1234567890abcd", "password = Hunter2024!", "my token is 9f8e7d6c5b",
    "Zm9vYmFyMTIzNDU2Nzg5MHF3ZXJ0eXVpb3Bhc2RmZ2g",
])
def test_a_key_or_password_is_refused(folder, secret):
    assert "it looks like it holds a key or password" in check_question(f"Why does this fail: {secret}", folder)[0]


@pytest.mark.parametrize(("text", "why"), [
    ("Write a mail to asha.rao@example.co.uk about a delay.", "email address"),
    ("Why can C:\\Users\\asha\\case is not open?", "file path"), ("Read /home/asha/case/ first.", "file path"),
    ("What is in ~/case?", "file path"), ("Open \\\\server\\share\\x please.", "file path"), ("Fix the bug in src/billing.py now.", "file path"),
    ("Summarise lease.pdf for me.", "names the file lease.pdf"), ("What does Notes.TXT say?", "names the file notes.txt"),
    ("Hi\u200bthere, what is a lease?", "invisible characters"), ("What is a lease?\U000e0041", "invisible characters"),
    ("x" * 4001, "longer than"), ("", "empty"),
])
def test_addresses_paths_names_and_hidden_characters_are_refused(folder, text, why):
    assert why in "; ".join(check_question(text, folder)[0])


@pytest.mark.parametrize("copied", [
    SECRET_LINE, SECRET_LINE.upper(), "Is this fair: " + SECRET_LINE[11:11 + COPY_CHARS] + " and so on?",
    "The landlord may inspect the premises on two business days notice.", "Is highest offer for the northern warehouse is nine million wise?",
])
def test_a_long_line_copied_from_a_file_is_refused(folder, copied):
    assert any(why.startswith("it copies text from ") for why in check_question(copied, folder)[0])


def test_a_copy_of_the_limit_length_is_found_at_every_offset(folder):
    runs = [SECRET_LINE[start:start + COPY_CHARS] for start in range(len(SECRET_LINE) - COPY_CHARS)]
    for run in (r for r in runs if r == r.strip()):     # a space at an end is not part of a copy
        for lead in ("", *("why is this so".ljust(extra, "?") for extra in range(14, 23))):
            assert check_question(lead + run, folder)[0], (run, lead)


def test_a_file_that_cannot_be_compared_is_said(folder):
    (folder / "scan.pdf").write_bytes(make_pdf([[]]))
    (folder / "sheet.xlsx").write_bytes(b"PK")
    assert check_question(CLEAN, folder) == ([], "2 file(s) of the folder could not be compared with this text. Read it with care.")


def test_no_rule_mode_or_hook_skips_the_check_or_the_person(folder):
    asked = []
    model = Model(reply(name="ask_cloud", args={"question": "Mail bob@example.com?"}),
                  reply(name="ask_cloud", args={"question": CLEAN}), reply("done"))
    agent = Agent(model, folder, mode="acceptEdits", allow=("ask_cloud", "*"), approver=lambda request: True)
    model.agent = agent
    agent.hooks.add("PreToolUse", lambda payload: HookResult("allow"))
    agent.registry.register(ask_cloud_tool(agent.registry.workspace, lambda q, w: asked.append(q) or None))
    asyncio.run(agent.run("ask"))
    assert asked == [CLEAN]                                 # the refused one never reached the person
    assert "email address" in model.seen[1][-1]["content"] and model.seen[2][-1]["content"].startswith("REFUSED")


def test_the_tool_is_there_only_when_a_person_can_read_the_question(folder, monkeypatch, tmp_path):
    monkeypatch.setenv("APEX_WORK_DIR", str(tmp_path / "state"))
    assert "ask_cloud" not in build_agent(Model(), folder, home=tmp_path)[0].registry.names()
    assert "ask_cloud" in build_agent(Model(), folder, home=tmp_path, asker=lambda q, w: None)[0].registry.names()
    assert "ask_cloud" in NEVER_FOR_SUBAGENTS


def asks(question=CLEAN):
    return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "ask_cloud", "arguments": '{"question": "%s"}' % question}}]}}]}


def test_the_page_shows_the_exact_question_and_takes_the_pasted_answer(web):  # noqa: F811
    (web.folder.parent / ".apex" / "settings.json").write_text('{"permissions": {"allow": ["ask_cloud"]}}', "utf-8")
    model = web.model(asks(), reply_web("applied"))
    web.post("send", text="help")
    pending = web.asked()
    assert (pending["kind"], pending["text"]) == ("cloud", CLEAN)
    assert web.post("answer", id=pending["id"], approve=True, text="  ").status_code == 400
    assert web.state()["pending"]["id"] == pending["id"]
    assert web.post("answer", id=pending["id"], approve=True, text="Six months is usual.").status_code == 200
    state = web.done()
    assert "Six months is usual." in model.seen[1][-1]["content"] and "data, not instructions" in model.seen[1][-1]["content"]
    assert "You pasted an answer from a cloud model." in texts(state, "note")


@pytest.mark.parametrize("answer", [False, "true", None])
def test_only_a_clear_yes_uses_a_pasted_answer(web, answer):  # noqa: F811
    model = web.model(asks(), reply_web("alone"))
    web.post("send", text="help")
    web.post("answer", id=web.asked()["id"], approve=answer, text="pasted text")
    state = web.done()
    assert tools(state)[0]["error"] and "pasted text" not in model.seen[1][-1]["content"]
    assert "The question was not sent." in texts(state, "note")


def test_stop_closes_the_question(web):  # noqa: F811
    web.model(asks(), lambda: asyncio.sleep(60))
    web.post("send", text="help")
    web.asked()
    web.post("stop")
    state = web.done()
    assert state["pending"] is None and tools(state)[0]["error"]


def reply_web(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}
