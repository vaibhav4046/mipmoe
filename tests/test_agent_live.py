"""Messages while the agent works, and background commands that report back."""
import asyncio
import json
import sys

from apex_harness.agent.loop import Agent, AgentConfig

PY = f'"{sys.executable}"'


def reply(text="", **call):
    message = {"role": "assistant", "content": text}
    if call:
        message["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": call["name"], "arguments": json.dumps(call["args"])}}]
    return {"choices": [{"message": message}]}


class Model:
    def __init__(self, *steps):
        self.steps, self.seen, self.agent = list(steps), [], None

    async def __call__(self, payload):
        self.seen.append([dict(m) for m in payload["messages"]])
        step = self.steps.pop(0)
        return step(self.agent) if callable(step) else step


def make(tmp_path, model, **kw):
    agent = Agent(model, tmp_path, approver=kw.pop("approver", lambda request: True), **kw)
    model.agent = agent
    return agent


def told(model, request):
    return [m["content"] for m in model.seen[request] if m["role"] == "user"]


def test_a_message_sent_during_a_tool_call_reaches_the_next_request(tmp_path):
    (tmp_path / "a.txt").write_text("hello", "utf-8")
    model = Model(lambda agent: agent.tell("and count the words") or reply(name="read_file", args={"path": "a.txt"}), reply("one word"))
    result = asyncio.run(make(tmp_path, model).run("read a.txt"))
    assert result["result"] == "one word" and told(model, 1) == ["read a.txt", "and count the words"]


def test_a_message_sent_during_the_last_reply_is_still_answered(tmp_path):
    model = Model(lambda agent: agent.tell("wait, also say bye") or reply("hi"), reply("bye"))
    result = asyncio.run(make(tmp_path, model).run("say hi"))
    assert result["result"] == "bye" and told(model, 1)[-1] == "wait, also say bye"


def test_a_background_command_reports_when_it_ends(tmp_path):
    command = f'{PY} -c "import time; time.sleep(0.5); print(6*7)"'
    model = Model(reply(name="bash", args={"command": command, "background": True}), reply("I wait"), reply("it is 42"))
    agent = make(tmp_path, model)
    result = asyncio.run(agent.run("compute"))
    assert result["result"] == "it is 42" and len(model.seen) == 3
    assert "job1 started" in model.seen[1][-1]["content"]
    assert "job1 finished: exit 0" in told(model, 2)[-1] and "42" in told(model, 2)[-1] and agent.jobs.running == 0


def test_a_refused_command_does_not_start_in_the_background(tmp_path):
    model = Model(reply(name="bash", args={"command": f'{PY} -c "open(\'x\',\'w\')"', "background": True}), reply("refused"))
    agent = make(tmp_path, model, mode="dontAsk", approver=None)
    asyncio.run(agent.run("try it"))
    assert model.seen[1][-1]["content"].startswith("REFUSED") and agent.jobs.running == 0 and not (tmp_path / "x").exists()


def test_a_run_that_stops_early_ends_its_background_commands(tmp_path):
    command = f'{PY} -c "import time; time.sleep(3); open(\'late\',\'w\')"'
    model = Model(reply(name="bash", args={"command": command, "background": True}), reply("best answer"))
    agent = make(tmp_path, model, config=AgentConfig(max_turns=1))
    result = asyncio.run(agent.run("start it"))
    assert result["is_error"] and agent.jobs.running == 0
    asyncio.run(asyncio.sleep(3.5))
    assert not (tmp_path / "late").exists()


def test_only_a_line_typed_after_the_question_can_approve(monkeypatch):
    import queue
    import threading

    from apex_harness.agent import entry

    typed, told, out = queue.Queue(), [], []
    monkeypatch.setattr("builtins.input", lambda *a: _next(typed))
    console = entry.Console(told.append, out.append)
    console.busy = True
    typed.put("yes please, and add tests")       # typed while the agent worked: a message, not an approval
    for _ in range(100):
        if told:
            break
        threading.Event().wait(0.02)
    threading.Timer(0.2, typed.put, ["y"]).start()
    assert told == ["yes please, and add tests"] and console.answer() == "y"
    console.busy = False
    typed.put("next task")
    assert console.prompt() == "next task"
    typed.put(EOFError)
    assert console.prompt() is None


def _next(typed):
    item = typed.get()
    if item is EOFError:
        raise EOFError
    return item
