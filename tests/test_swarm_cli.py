"""The swarm command against a mock engine."""
from __future__ import annotations

import argparse
import asyncio
import json

import httpx
import pytest

from apex_harness.swarm import cli as swarm_cli


class Engine:
    def __init__(self, slots=None) -> None:
        self.slots, self.active, self.peak = slots, 0, 0

    async def _answer(self, request: httpx.Request) -> httpx.Response:
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0.02)
        self.active -= 1
        prompt = json.loads(request.content)["messages"][-1]["content"]
        return httpx.Response(200, json={"choices": [{"message": {"content": f"echo:{prompt}"}}], "usage": {"completion_tokens": 10}})

    def props(self, request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"total_slots": self.slots}) if self.slots else httpx.Response(404)

    @property
    def transports(self) -> dict:
        return {"transport": httpx.MockTransport(self._answer), "props_transport": httpx.MockTransport(self.props)}


@pytest.mark.parametrize("slots, prompts, peak", [(1, 3, 1), (2, 5, 2), (4, 2, 2)])
def test_concurrency_follows_the_engine_slots(slots, prompts, peak):
    engine = Engine(slots)
    result = swarm_cli.run_swarm([f"p{i}" for i in range(prompts)], "http://mock", **engine.transports)
    assert engine.peak == peak and result["slots"] == slots
    assert [r["text"] for r in result["results"]] == [f"echo:p{i}" for i in range(prompts)]
    assert result["aggregate"]["aggregate_tok_s"] > 0
    text = swarm_cli.render(result)
    assert "echo:p0" in text and "tokens per second" in text
    assert ("1 slot" in text and "queue" in text) is (slots == 1)
    assert ("queue" in text) is (prompts > slots)


def test_unknown_slot_count_is_said_and_runs_one_at_a_time():
    engine = Engine()
    result = swarm_cli.run_swarm(["a", "b"], "http://mock", **engine.transports)
    assert engine.peak == 1 and "does not report" in swarm_cli.render(result)


def test_command_reads_prompts_and_a_file(tmp_path, monkeypatch, capsys):
    seen = []

    def fake(prompts, url, max_tokens=None):
        seen.append((prompts, max_tokens))
        return {"results": [{"index": 0, "text": "ok", "completion_tokens": 1}], "aggregate": {"n": 1, "wall_s": 1.0, "aggregate_tok_s": 1.0}, "slots": 1, "url": url}

    monkeypatch.setattr(swarm_cli, "run_swarm", fake)
    (tmp_path / "p.txt").write_text("one\n\ntwo\n", encoding="utf-8")
    (tmp_path / "p.json").write_text('["a\\nb"]', encoding="utf-8")
    root = argparse.ArgumentParser()
    swarm_cli.add_parser(root.add_subparsers())
    for argv in (["x", "y"], ["--file", str(tmp_path / "p.txt"), "--max-tokens", "9"], ["--file", str(tmp_path / "p.json"), "--json"]):
        args = root.parse_args(["swarm", *argv])
        assert args.func(args) == 0
    assert seen == [(["x", "y"], None), (["one", "two"], 9), (["a\nb"], None)]
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["slots"] == 1
    args = root.parse_args(["swarm"])
    assert args.func(args) == 1 and "prompt" in capsys.readouterr().err


def test_no_engine_gives_the_start_command(monkeypatch, capsys):
    root = argparse.ArgumentParser()
    swarm_cli.add_parser(root.add_subparsers())
    args = root.parse_args(["swarm", "hi", "--url", "http://127.0.0.1:9"])
    assert args.func(args) == 1 and "apex serve" in capsys.readouterr().err
