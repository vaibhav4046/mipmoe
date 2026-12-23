"""Unit tests for apex_harness.proxy_middleware (pure functions, no server)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import apex_harness.proxy_middleware as mw  # noqa: E402
from apex_harness.proxy_middleware import responses_api  # noqa: E402
from apex_harness.proxy_middleware.counters import Counters  # noqa: E402

WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["c", "f"]},
                "days": {"type": "integer"},
            },
            "required": ["city"],
        },
    },
}
READ_FILE = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
}
PATCH_TOOL = {
    "type": "function",
    "function": {
        "name": "apply_diff",
        "description": "Apply a unified diff.",
        "parameters": {"type": "object", "properties": {"patch": {"type": "string"}}, "required": ["patch"]},
    },
}
TOOLS = [WEATHER, READ_FILE, PATCH_TOOL]


# ---------------------------------------------------------------------------
# JSON repair
# ---------------------------------------------------------------------------


def test_valid_json_is_returned_without_repairs():
    text = '{"city": "it\'s Paris", "days": 2}'
    assert mw.repair_json(text) == ({"city": "it's Paris", "days": 2}, ())


@pytest.mark.parametrize(
    ("text", "expected", "repair"),
    [
        ('```json\n{"city": "Paris"}\n```', {"city": "Paris"}, "code_fence"),
        ('```\n{"city": "Paris"}\n```', {"city": "Paris"}, "code_fence"),
        ('{"city": "Paris", "days": [1, 2,],}', {"city": "Paris", "days": [1, 2]}, "trailing_comma"),
        ("{'city': 'Paris'}", {"city": "Paris"}, "single_quotes"),
        ("{'say': 'a \"quoted\" word'}", {"say": 'a "quoted" word'}, "single_quotes"),
        ('{"ok": True, "none": None}', {"ok": True, "none": None}, "python_literals"),
        ('{"city": "Paris", "days": [1, 2', {"city": "Paris", "days": [1, 2]}, "unbalanced_braces"),
        ('{"city": "Par', {"city": "Par"}, "truncated_string"),
        ('{"text": "line one\nline two"}', {"text": "line one\nline two"}, "control_chars"),
    ],
)
def test_each_repair_class(text, expected, repair):
    value, repairs = mw.repair_json(text)
    assert value == expected
    assert repair in repairs


def test_combined_repairs_are_all_reported():
    value, repairs = mw.repair_json("```json\n{'a': [1, 2,], 'b': True\n```")
    assert value == {"a": [1, 2], "b": True}
    assert set(repairs) == {"code_fence", "single_quotes", "trailing_comma", "python_literals", "unbalanced_braces"}


@pytest.mark.parametrize(
    "text",
    [
        '{"a": [1, 2}',  # brackets do not nest: two different fixes are possible
        '{"a": 1} {"b": 2}',  # two objects: which one is the call?
        '{"a": 1, "b',  # cut inside a key: the value is unknown
        '{"a":',  # cut before the value
        "{a: 1}",  # bare key
        "call get_weather with Paris",  # prose
    ],
)
def test_ambiguous_input_is_not_repaired(text):
    with pytest.raises(mw.RepairError):
        mw.repair_json(text)


def test_truncation_is_not_repaired_when_the_token_limit_cut_it():
    assert mw.repair_json('{"content": "half a fi')[0] == {"content": "half a fi"}
    with pytest.raises(mw.RepairError, match="token limit"):
        mw.repair_json('{"content": "half a fi', allow_truncation=False)
    # Repairs that lose nothing still apply under the token limit.
    assert mw.repair_json('{"a": 1,}', allow_truncation=False)[0] == {"a": 1}


# ---------------------------------------------------------------------------
# Schema subset
# ---------------------------------------------------------------------------


def test_schema_accepts_valid_arguments():
    schema = WEATHER["function"]["parameters"]
    assert mw.validate_schema({"city": "Paris", "unit": "c", "days": 3}, schema) == []


def test_schema_reports_required_type_and_enum():
    schema = WEATHER["function"]["parameters"]
    errors = mw.validate_schema({"unit": "kelvin", "days": "3"}, schema)
    assert any("missing required key 'city'" in e for e in errors)
    assert any("$.unit" in e and "not one of" in e for e in errors)
    assert any("$.days: expected integer, got str" in e for e in errors)


def test_schema_bool_is_not_an_integer_and_nested_items_are_checked():
    schema = {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "tags": {"type": "array", "items": {"type": "string"}}},
    }
    errors = mw.validate_schema({"n": True, "tags": ["a", 2]}, schema)
    assert errors == ["$.n: expected integer, got bool", "$.tags[1]: expected string, got int"]
    assert mw.validate_schema({"n": 2.0}, schema) == []
    assert mw.validate_schema("x", {"type": ["string", "null"]}) == []
    assert mw.validate_schema([], {"type": "object"}) == ["$: expected object, got list"]


# ---------------------------------------------------------------------------
# Tool names
# ---------------------------------------------------------------------------


def test_tool_name_matching():
    declared = ["get_weather", "read_file", "read_files"]
    assert mw.match_tool_name("get_weather", declared) == "get_weather"
    assert mw.match_tool_name("functions.get_weather", declared) == "get_weather"
    assert mw.match_tool_name("GetWeather", declared) == "get_weather"
    assert mw.match_tool_name("get_wether", declared) == "get_weather"
    # Two declared tools are equally close: do not guess.
    assert mw.match_tool_name("read_fil", declared) is None
    assert mw.match_tool_name("delete_database", declared) is None


# ---------------------------------------------------------------------------
# Shield
# ---------------------------------------------------------------------------


def _shield(name: str, arguments, **kwargs) -> mw.ShieldedCall:
    return mw.shield_calls([{"id": "call_1", "name": name, "arguments": arguments}], TOOLS, **kwargs)[0]


def test_shield_leaves_a_good_call_byte_identical():
    text = '{"city":   "Paris"}'
    result = _shield("get_weather", text)
    assert result == mw.ShieldedCall("call_1", "get_weather", text)


def test_shield_repairs_arguments_and_reports_how():
    result = _shield("get_weather", "```json\n{'city': 'Paris',}\n```")
    assert result.error is None
    assert json.loads(result.arguments) == {"city": "Paris"}
    assert set(result.repairs) == {"code_fence", "single_quotes", "trailing_comma"}


def test_shield_maps_a_hallucinated_name_with_one_close_match():
    result = _shield("functions.get_weather", '{"city": "Paris"}')
    assert (result.name, result.repairs, result.error) == ("get_weather", ("tool_name",), None)
    assert result.arguments == '{"city": "Paris"}'


def test_shield_rejects_unknown_and_ambiguous_names():
    unknown = _shield("launch_rocket", "{}")
    assert "not a declared tool" in unknown.error
    assert "get_weather" in unknown.error
    ambiguous = mw.shield_calls(
        [{"id": "c", "name": "read_fil", "arguments": "{}"}],
        [READ_FILE, {"type": "function", "function": {"name": "read_files", "parameters": {}}}],
    )[0]
    assert ambiguous.error is not None


def test_shield_rejects_unrepairable_and_non_object_arguments():
    assert "brackets do not nest" in _shield("get_weather", '{"city": [1, 2}').error
    assert "cannot be repaired" in _shield("get_weather", '{"city": "a"} {"city": "b"}').error
    assert "must be a JSON object" in _shield("get_weather", "[1, 2]").error


def test_shield_unwraps_double_encoded_arguments():
    result = _shield("get_weather", json.dumps('{"city": "Paris"}'))
    assert result.error is None
    assert json.loads(result.arguments) == {"city": "Paris"}
    assert "double_encoded" in result.repairs


def test_shield_schema_errors_are_reported_and_rejected_only_when_strict():
    lenient = _shield("get_weather", '{"query": "mock"}')
    assert lenient.error is None
    assert lenient.schema_errors == ("$: missing required key 'city'",)
    assert lenient.arguments == '{"query": "mock"}'
    strict = _shield("get_weather", '{"query": "mock"}', strict_schema=True)
    assert "do not match the tool schema" in strict.error


def test_shield_refuses_to_close_arguments_cut_by_the_token_limit():
    assert _shield("read_file", '{"path": "src/ma').error is None
    cut = _shield("read_file", '{"path": "src/ma', truncated=True)
    assert "token limit" in cut.error


def test_shield_without_declared_tools_only_checks_the_json():
    result = mw.shield_calls([{"id": "c", "name": "anything", "arguments": "{'a': 1}"}], None)[0]
    assert result.error is None
    assert (result.name, json.loads(result.arguments)) == ("anything", {"a": 1})


def test_empty_arguments_become_an_empty_object():
    assert _shield("get_weather", "").arguments == "{}"


def test_tool_call_buffer_reassembles_fragments_in_index_order():
    buffer = mw.ToolCallBuffer()
    assert not buffer
    buffer.add({"index": 1, "id": "b", "function": {"name": "read_file", "arguments": '{"pa'}})
    buffer.add({"index": 0, "id": "a", "function": {"name": "get_weather", "arguments": ""}})
    buffer.add({"index": 1, "function": {"arguments": 'th": "x"}'}})
    buffer.add({"index": 0, "function": {"arguments": '{"city": "Paris"}'}})
    assert buffer.calls() == [
        {"id": "a", "name": "get_weather", "arguments": '{"city": "Paris"}'},
        {"id": "b", "name": "read_file", "arguments": '{"path": "x"}'},
    ]


# ---------------------------------------------------------------------------
# Unified diff checker
# ---------------------------------------------------------------------------

GOOD_DIFF = """--- a/app.py
+++ b/app.py
@@ -1,3 +1,4 @@
 import os
-x = 1
+x = 2
+y = 3
 print(x)
@@ -10 +11 @@ def main():
-    old()
+    new()
"""


def test_correct_diff_passes_unchanged():
    report = mw.check_unified_diff(GOOD_DIFF)
    assert (report.ok, report.hunks, report.recounted, report.fixed) == (True, 2, False, GOOD_DIFF)


def test_wrong_hunk_counts_are_detected_and_recomputed():
    wrong = GOOD_DIFF.replace("@@ -1,3 +1,4 @@", "@@ -1,7 +1,9 @@")
    report = mw.check_unified_diff(wrong)
    assert not report.ok
    assert "header says -7 +9, body has -3 +4" in report.errors[0]
    assert report.recounted
    assert report.fixed == GOOD_DIFF
    assert mw.check_unified_diff(report.fixed).ok


def test_no_newline_marker_and_blank_context_lines_are_counted_correctly():
    diff = "@@ -1,3 +1,3 @@\n a\n\n-b\n+c\n\\ No newline at end of file\n"
    assert mw.check_unified_diff(diff).ok


def test_structurally_broken_hunk_is_reported_but_not_rewritten():
    broken = "@@ -1,2 +1,2 @@\n a\nthis line lost its prefix\n+b\n"
    report = mw.check_unified_diff(broken)
    assert not report.ok
    assert not report.recounted
    assert report.fixed == broken


def test_shield_recounts_a_patch_argument():
    wrong = GOOD_DIFF.replace("@@ -1,3 +1,4 @@", "@@ -1,3 +1,3 @@")
    result = _shield("apply_diff", json.dumps({"patch": wrong}))
    assert result.error is None
    assert "diff_recount" in result.repairs
    assert json.loads(result.arguments) == {"patch": GOOD_DIFF}
    untouched = _shield("apply_diff", json.dumps({"patch": GOOD_DIFF}))
    assert untouched.repairs == ()


# ---------------------------------------------------------------------------
# Canonical prefix stabiliser
# ---------------------------------------------------------------------------

SYSTEM = "  You are an agent.\r\n\tKeep  odd   spacing \u00e9\u4e2d.  \n\n"


def _turn(tools: list, history: list[dict]) -> dict:
    return {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "system", "content": SYSTEM}, *history],
        "tools": tools,
        "stream": True,
    }


USER_1 = {"role": "user", "content": "Weather in Paris?"}
CALL = {
    "role": "assistant",
    "content": "Checking.",
    "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
    ],
}
RESULT = {"role": "tool", "tool_call_id": "c1", "content": "sunny"}
USER_2 = {"role": "user", "content": "And tomorrow?"}


def _full_prefix(first: dict, second: dict) -> bool:
    """The whole canonical text of ``first`` is a prefix of ``second``."""
    return mw.common_prefix_len(first, second) == len(mw.prefix_text(first).encode("utf-8"))


def test_next_turn_extends_the_previous_canonical_prefix():
    turn_1 = _turn(TOOLS, [USER_1])
    turn_2 = _turn(TOOLS, [USER_1, CALL, RESULT, USER_2])
    assert _full_prefix(turn_1, turn_2)
    assert mw.common_prefix_len(turn_1, turn_2) < len(mw.prefix_text(turn_2).encode("utf-8"))


def test_prefix_is_stable_under_tool_reordering():
    turn_1 = _turn([WEATHER, READ_FILE, PATCH_TOOL], [USER_1])
    turn_2 = _turn([PATCH_TOOL, WEATHER, READ_FILE], [USER_1, CALL, RESULT, USER_2])
    assert _full_prefix(turn_1, turn_2)
    assert mw.prefix_text(_turn(TOOLS, [USER_1])) == mw.prefix_text(_turn(TOOLS[::-1], [USER_1]))


def test_prefix_is_stable_under_schema_whitespace_and_key_order_drift():
    compact = json.dumps(_turn(TOOLS, [USER_1]), separators=(",", ":"))
    drifted = json.loads(json.dumps(_turn(TOOLS, [USER_1]), indent=4, sort_keys=True))
    assert mw.prefix_text(json.loads(compact)) == mw.prefix_text(drifted)
    # A schema shipped as a JSON string, formatted differently each turn.
    as_text = copy.deepcopy(WEATHER)
    as_text["function"]["parameters"] = json.dumps(WEATHER["function"]["parameters"], indent=2)
    assert mw.prefix_text(_turn([as_text], [USER_1])) == mw.prefix_text(_turn([WEATHER], [USER_1]))
    wire_1 = json.dumps(mw.stabilize(json.loads(compact))[0]["tools"])
    wire_2 = json.dumps(mw.stabilize(drifted)[0]["tools"])
    assert wire_1 == wire_2  # the bytes sent upstream are identical, not just the hash


def test_prefix_is_stable_with_and_without_think_blocks():
    plain = {"role": "assistant", "content": "It is sunny."}
    inline = {"role": "assistant", "content": "<think>The tool said sunny.</think>\n\nIt is sunny."}
    field = {"role": "assistant", "content": "It is sunny.", "reasoning_content": "The tool said sunny."}
    texts = {mw.prefix_text(_turn(TOOLS, [USER_1, turn, USER_2])) for turn in (plain, inline, field)}
    assert len(texts) == 1
    # The turn generated with reasoning is still a full prefix of the next request without it.
    assert _full_prefix(_turn(TOOLS, [USER_1, inline]), _turn(TOOLS, [USER_1, plain, USER_2]))


def test_system_prompt_bytes_are_preserved_exactly():
    stable, _ = mw.stabilize(_turn(TOOLS[::-1], [USER_1]))
    assert stable["messages"][0]["content"] == SYSTEM
    assert json.dumps(SYSTEM, ensure_ascii=False)[1:-1] in mw.prefix_text(_turn(TOOLS, [USER_1]))
    # Text that merely mentions <think> in a user turn is not touched either.
    user = {"role": "user", "content": "what does <think>x</think> mean?"}
    assert mw.stabilize(_turn(TOOLS, [user]))[0]["messages"][1] is user


def test_a_real_change_shortens_the_common_prefix():
    turn_1 = _turn(TOOLS, [USER_1])
    other = _turn(TOOLS, [USER_1])
    other["messages"][0] = {"role": "system", "content": SYSTEM + "changed"}
    assert not _full_prefix(turn_1, other)
    assert mw.common_prefix_len(turn_1, other) < mw.common_prefix_len(turn_1, turn_1)


def test_stabilize_reports_whether_it_changed_anything_and_never_mutates():
    canonical, _ = mw.stabilize(_turn(TOOLS, [USER_1]))
    assert mw.stabilize(canonical)[1] is False
    shuffled = _turn(TOOLS[::-1], [USER_1])
    before = copy.deepcopy(shuffled)
    assert mw.stabilize(shuffled)[1] is True
    assert shuffled == before
    thinking = _turn(mw.canonical_tools(TOOLS), [USER_1, {"role": "assistant", "content": "<think>a</think>b"}])
    stable, changed = mw.stabilize(thinking)
    assert changed is True
    assert stable["messages"][2]["content"] == "b"


def test_canonical_tool_layout_keeps_name_first():
    tool = mw.canonical_tools([{"function": {"parameters": {"type": "object", "b": 1, "a": 2}, "name": "t"}, "type": "function"}])[0]
    assert list(tool) == ["type", "function"]
    assert list(tool["function"]) == ["name", "parameters"]
    assert list(tool["function"]["parameters"]) == ["a", "b", "type"]


# ---------------------------------------------------------------------------
# cache_control -> cache_prompt + stable slot
# ---------------------------------------------------------------------------

ANTHROPIC_TOOLS = [
    {"name": "get_weather", "description": "w", "input_schema": {"type": "object"}},
    {"name": "read_file", "description": "r", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}},
]


def _anthropic(messages: list[dict], system: str = "You are helpful.", tools: list | None = None) -> dict:
    return {
        "model": "claude-sonnet-5-5",
        "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        "tools": ANTHROPIC_TOOLS if tools is None else tools,
        "messages": messages,
    }


def _marked(text: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]}


def test_no_cache_control_maps_to_nothing():
    body = {"system": "s", "messages": [{"role": "user", "content": "hi"}]}
    assert not mw.has_cache_control(body)
    fields, note = mw.cache_fields(body, 4)
    assert fields == {}
    assert "prefix caching" in note


def test_cache_control_is_detected_wherever_it_is_placed():
    plain = {"role": "user", "content": "hi"}
    assert mw.has_cache_control({"system": "s", "messages": [plain], "cache_control": {"type": "ephemeral"}})
    assert mw.has_cache_control({"system": "s", "messages": [_marked("hi")]})
    assert mw.has_cache_control({"system": "s", "messages": [plain], "tools": ANTHROPIC_TOOLS})
    assert mw.has_cache_control(_anthropic([plain], tools=[]))


def test_slot_is_stable_across_turns_and_tool_order():
    turn_1 = _anthropic([_marked("first")])
    turn_2 = _anthropic(
        [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm", "signature": "s"}, {"type": "text", "text": "ok"}]},
            _marked("second"),
        ],
        tools=ANTHROPIC_TOOLS[::-1],
    )
    fields_1, note = mw.cache_fields(turn_1, 8)
    fields_2, _ = mw.cache_fields(turn_2, 8)
    assert fields_1 == fields_2
    assert fields_1["cache_prompt"] is True
    assert 0 <= fields_1["id_slot"] < 8
    assert f"id_slot={fields_1['id_slot']}" in note


def test_slot_follows_the_tools_and_system_prefix():
    slots = {mw.cache_fields(_anthropic([_marked("hi")], system=f"agent {i}"), 1 << 30)[0]["id_slot"] for i in range(8)}
    assert len(slots) == 8


def test_unknown_slot_count_enables_reuse_without_pinning():
    fields, note = mw.cache_fields(_anthropic([_marked("hi")]), None)
    assert fields == {"cache_prompt": True}
    assert "no slot pinning" in note


# ---------------------------------------------------------------------------
# Counters
# ---------------------------------------------------------------------------


def test_counters_report_null_until_the_upstream_reports_cache_reuse():
    counters = Counters()
    assert counters.snapshot()["prefix_cache"] == {
        "source": "upstream-reported",
        "upstream_reports": 0,
        "cached_prompt_tokens": None,
        "total_prompt_tokens": None,
    }
    # A response without cache figures is not a report of zero reuse.
    counters.record_upstream({"usage": {"prompt_tokens": 100, "completion_tokens": 5}})
    assert counters.snapshot()["prefix_cache"]["cached_prompt_tokens"] is None


def test_counters_take_cache_reuse_from_usage_or_timings():
    counters = Counters()
    counters.record_upstream({"usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 80}}})
    counters.record_upstream({"timings": {"cache_n": 236, "prompt_n": 1, "predicted_n": 35}})
    assert counters.snapshot()["prefix_cache"] == {
        "source": "upstream-reported",
        "upstream_reports": 2,
        "cached_prompt_tokens": 316,
        "total_prompt_tokens": 337,
    }
    counters.bump("tool_calls_repaired", 2)
    assert counters.snapshot()["tool_calls"]["repaired"] == 2
    counters.reset()
    assert counters.snapshot()["tool_calls"]["repaired"] == 0


# ---------------------------------------------------------------------------
# Responses API translation
# ---------------------------------------------------------------------------

RESPONSES_BODY = {
    "model": "claude-sonnet-5-5",
    "instructions": "You are Codex.",
    "input": [
        {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "sandbox: read-only"}]},
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "list files"}]},
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Running ls."}]},
        {"type": "function_call", "call_id": "call_1", "name": "shell", "arguments": '{"command": "ls"}'},
        {"type": "function_call", "call_id": "call_2", "name": "shell", "arguments": '{"command": "pwd"}'},
        {"type": "function_call_output", "call_id": "call_1", "output": "a.py"},
        {"type": "function_call_output", "call_id": "call_2", "output": "/repo"},
        {"type": "web_search_call", "id": "ws_1"},
    ],
    "tools": [
        {"type": "function", "name": "shell", "description": "Run a command", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}, "strict": False},
        {"type": "web_search"},
    ],
    "tool_choice": {"type": "function", "name": "shell"},
    "max_output_tokens": 512,
    "stream": True,
}


def test_responses_request_becomes_a_chat_request():
    payload, dropped = responses_api.to_chat_request(RESPONSES_BODY, lambda m: "qwen4-35b-a3b" if m.startswith("claude-") else m)
    assert payload["model"] == "qwen4-35b-a3b"
    assert [m["role"] for m in payload["messages"]] == ["system", "user", "assistant", "tool", "tool"]
    assert payload["messages"][0]["content"] == "You are Codex.\n\nsandbox: read-only"
    assistant = payload["messages"][2]
    assert assistant["content"] == "Running ls."
    assert [c["id"] for c in assistant["tool_calls"]] == ["call_1", "call_2"]
    assert assistant["tool_calls"][0]["function"] == {"name": "shell", "arguments": '{"command": "ls"}'}
    assert payload["messages"][3] == {"role": "tool", "tool_call_id": "call_1", "content": "a.py"}
    assert payload["tools"] == [
        {"type": "function", "function": {"name": "shell", "description": "Run a command", "parameters": RESPONSES_BODY["tools"][0]["parameters"]}}
    ]
    assert payload["tool_choice"] == {"type": "function", "function": {"name": "shell"}}
    assert payload["max_tokens"] == 512
    assert payload["stream"] is True
    assert payload["stream_options"] == {"include_usage": True}
    assert sorted(dropped) == ["input:web_search_call", "tool:web_search"]


def test_responses_string_input_and_images():
    payload, _ = responses_api.to_chat_request({"model": "m", "input": "hello"})
    assert payload["messages"] == [{"role": "user", "content": "hello"}]
    assert payload["stream"] is False
    image = {"role": "user", "content": [{"type": "input_text", "text": "what is this"}, {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]}
    payload, _ = responses_api.to_chat_request({"model": "m", "input": [image]})
    assert payload["messages"][0]["content"] == [
        {"type": "text", "text": "what is this"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
    ]


def test_chat_completion_becomes_a_response_object():
    data = {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "content": "Running.",
                    "reasoning_content": "need ls",
                    "tool_calls": [{"id": "call_9", "type": "function", "function": {"name": "shell", "arguments": '{"command": "ls"}'}}],
                },
            }
        ],
        "usage": {"prompt_tokens": 40, "completion_tokens": 8, "prompt_tokens_details": {"cached_tokens": 30}},
    }
    response = responses_api.chat_to_response(data, "gpt-local")
    assert (response["object"], response["status"], response["model"]) == ("response", "completed", "gpt-local")
    assert [item["type"] for item in response["output"]] == ["reasoning", "message", "function_call"]
    assert response["output"][0]["content"] == [{"type": "reasoning_text", "text": "need ls"}]
    assert response["output"][1]["content"] == [{"type": "output_text", "text": "Running.", "annotations": []}]
    call = response["output"][2]
    assert (call["call_id"], call["name"], call["arguments"], call["status"]) == ("call_9", "shell", '{"command": "ls"}', "completed")
    assert response["usage"] == {
        "input_tokens": 40,
        "input_tokens_details": {"cached_tokens": 30},
        "output_tokens": 8,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 48,
    }
    cut = responses_api.chat_to_response({"choices": [{"finish_reason": "length", "message": {"content": "x"}}]}, "m")
    assert (cut["status"], cut["incomplete_details"], cut["usage"]) == ("incomplete", {"reason": "max_output_tokens"}, None)


def _parse_sse(text: str) -> list[dict]:
    events = []
    for block in text.strip().split("\n\n"):
        name, data = block.split("\n", 1)
        payload = json.loads(data[len("data: "):])
        assert name == f"event: {payload['type']}"
        events.append(payload)
    return events


def test_response_stream_event_sequence():
    stream = responses_api.ResponseStream("gpt-local")
    text = stream.start() + stream.reasoning_delta("think") + stream.text_delta("Hel") + stream.text_delta("lo")
    text += stream.finish([{"id": "call_1", "name": "shell", "arguments": '{"command": "ls"}'}], "tool_calls", {"prompt_tokens": 3, "completion_tokens": 2})
    events = _parse_sse(text)
    assert [e["type"] for e in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.delta",
        "response.output_text.delta",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.output_item.done",
        "response.completed",
    ]
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    assert events[0]["response"]["id"].startswith("resp_")
    assert [e["output_index"] for e in events if e["type"] == "response.output_item.done"] == [0, 1, 2]
    message_done = events[12]["item"]
    assert message_done["content"][0]["text"] == "Hello"
    call_done = events[16]["item"]
    assert (call_done["type"], call_done["call_id"], call_done["arguments"]) == ("function_call", "call_1", '{"command": "ls"}')
    final = events[-1]["response"]
    assert final["status"] == "completed"
    assert [item["type"] for item in final["output"]] == ["reasoning", "message", "function_call"]
    assert final["usage"]["total_tokens"] == 5


def test_response_stream_failure_and_incomplete():
    stream = responses_api.ResponseStream("m")
    failed = _parse_sse(stream.start() + stream.fail("backend died"))[-1]
    assert failed["type"] == "response.failed"
    assert failed["response"]["status"] == "failed"
    assert failed["response"]["error"] == {"code": "server_error", "message": "backend died"}
    cut = _parse_sse(responses_api.ResponseStream("m").finish([], "length", None))[-1]
    assert cut["type"] == "response.incomplete"
    assert cut["response"]["incomplete_details"] == {"reason": "max_output_tokens"}


# -- self-review regressions ---------------------------------------------------------------


def test_non_ascii_bare_word_is_rejected_not_a_crash():
    with pytest.raises(mw.RepairError):
        mw.repair_json('{"a": \u00e9}')
    value, repairs = mw.repair_json("{'na\u00efve': 1,}")
    assert value == {"na\u00efve": 1}
    assert repairs == ("single_quotes", "trailing_comma")


def test_correct_diff_with_header_lookalike_body_lines_is_left_alone():
    diff = "@@ -1,2 +1,2 @@\n ctx\n--- old sql comment\n+++ new sql comment\n"
    report = mw.check_unified_diff(diff)
    assert report.ok and not report.recounted
    assert report.fixed == diff
    additions_only = "@@ -1,0 +1,2 @@\n+a\n+b\n"
    assert mw.check_unified_diff(additions_only).fixed == additions_only


def test_undercounting_header_is_still_recounted():
    report = mw.check_unified_diff("@@ -1,1 +1,1 @@\n a\n-b\n+c\n")
    assert report.recounted
    assert report.fixed.startswith("@@ -1,2 +1,2 @@")


def test_slot_does_not_depend_on_which_tool_carries_the_cache_marker():
    a, b = {"name": "alpha", "input_schema": {}}, {"name": "beta", "input_schema": {}}
    mark = {"cache_control": {"type": "ephemeral"}}
    first = {"system": "s", "tools": [{**a, **mark}, b], "messages": []}
    second = {"system": "s", "tools": [a, {**b, **mark}], "messages": []}
    assert mw.cache_fields(first, 64)[0] == mw.cache_fields(second, 64)[0]


def test_loose_name_similarity_is_an_error_not_a_guess():
    assert mw.match_tool_name("read_files", ["read_file"]) == "read_file"
    assert mw.match_tool_name("load_file", ["read_file"]) is None
