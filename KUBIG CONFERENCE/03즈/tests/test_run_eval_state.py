"""eval/run_eval.py: 잘못된 문항은 그 건만 오류로 남기고, 턴별 기록을 남긴다."""

from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage

from agent.graph import load_tool_specs
from eval.run_eval import run_cases
from eval.score import score_record, summarize
from tests.test_graph import (
    POWER_TOOL,
    RANGE_TOOL,
    ScriptedChatModel,
    required_rule,
    tool_call,
)
from tools.server import state as server_state

ARG, RULE = required_rule(RANGE_TOOL)
HIGH = RULE["maximum"]
SPECS = load_tool_specs()
GOOD = {"utt": "끝까지", "expected": {"tool": RANGE_TOOL, "args": {ARG: HIGH}}, "type": "direct"}


def test_bad_state_fails_only_that_case():
    cases = [
        GOOD | {"id": "media_001", "file": "t.jsonl"},
        GOOD | {"id": "media_002", "file": "t.jsonl", "state": {"Vehicle.Nope": 1}},
        GOOD | {"id": "media_003", "file": "t.jsonl"},
    ]
    # 모델은 정상인 두 건에서만 불린다
    model = ScriptedChatModel(responses=[tool_call(RANGE_TOOL, {ARG: HIGH})])

    records = asyncio.run(run_cases(model, cases))

    assert [record["id"] for record in records] == ["media_001", "media_002", "media_003"]
    assert len(model.seen) == 2
    good, bad, after = records
    assert "error" not in good and "error" not in after
    assert good["actual"]["outcome"] == after["actual"]["outcome"] == "executed"
    assert bad["error"] == "invalid state key: Vehicle.Nope"
    assert bad["actual"]["outcome"] == "error"
    assert bad["latencies"] == []
    assert bad["state_initial"] == bad["state_before"] == bad["state_after"]
    assert bad["state_initial"] == type(server_state)().snapshot()  # 반쯤 덮어쓴 상태가 남지 않는다
    rows = [score_record(record) for record in records]
    assert [row["arg_ok"] for row in rows] == [True, False, True]


def test_case_without_utterance_fails_only_that_case():
    cases = [
        {"id": "media_001", "file": "t.jsonl", "expected": GOOD["expected"], "type": "direct"},
        {"id": "media_002", "file": "t.jsonl", "expected": GOOD["expected"], "type": "direct"}
        | {"turns": [], "utt": ""},
        GOOD | {"id": "media_003", "file": "t.jsonl"},
    ]
    model = ScriptedChatModel(responses=[tool_call(RANGE_TOOL, {ARG: HIGH})])

    records = asyncio.run(run_cases(model, cases))

    assert len(model.seen) == 1  # 발화가 있는 한 건에서만 모델을 부른다
    assert [record.get("error") for record in records] == [
        "no utterance: neither utt nor turns",
        "no utterance: neither utt nor turns",
        None,
    ]
    assert records[0]["turn_results"] == [] and records[0]["actual"]["outcome"] == "error"
    assert records[2]["actual"]["outcome"] == "executed"


def test_every_turn_is_recorded():
    case = GOOD | {"id": "media_001", "file": "t.jsonl", "turns": ["그거 좀", "끝까지", "고마워"]}
    replies = [tool_call(RANGE_TOOL, {}), tool_call(RANGE_TOOL, {ARG: HIGH}), AIMessage("네.")]

    (record,) = asyncio.run(run_cases(ScriptedChatModel(responses=replies), [case]))

    turns = record["turn_results"]
    assert [turn["turn"] for turn in turns] == [0, 1, 2]
    assert [turn["utterance"] for turn in turns] == case["turns"]
    assert [turn["outcome"] for turn in turns] == ["asked", "executed", "no_tool"]
    assert [turn["selected_tool"] for turn in turns] == [RANGE_TOOL, RANGE_TOOL, None]
    assert [turn["executed_tool"] for turn in turns] == [None, RANGE_TOOL, None]
    assert turns[0]["code"] == "missing_arg" and turns[1]["selected_args"] == {ARG: HIGH}
    assert [len(turn["tool_calls"]) for turn in turns] == [1, 1, 0]
    # actual 은 지금처럼 마지막 턴의 결과다
    assert record["actual"]["outcome"] == "no_tool"
    assert turns[2]["final_answer"] == record["actual"]["final_answer"] == "네."


def test_all_tool_calls_of_a_turn_are_recorded_but_only_the_first_runs():
    power_arg, _ = required_rule(POWER_TOOL)
    both = AIMessage(
        "",
        tool_calls=[
            {"name": RANGE_TOOL, "args": {ARG: HIGH}, "id": "call_1"},
            {"name": POWER_TOOL, "args": {power_arg: True}, "id": "call_2"},
        ],
    )
    case = GOOD | {"id": "media_001", "file": "t.jsonl"}

    (record,) = asyncio.run(run_cases(ScriptedChatModel(responses=[both]), [case]))

    turn = record["turn_results"][0]
    assert turn["tool_calls"] == [
        {"name": RANGE_TOOL, "args": {ARG: HIGH}},
        {"name": POWER_TOOL, "args": {power_arg: True}},
    ]
    assert turn["executed_tool"] == RANGE_TOOL
    start, after = record["state_initial"], record["state_after"]
    assert {key for key in after if after[key] != start[key]} == {SPECS[RANGE_TOOL]["vss"]}
    summary = summarize([record], [score_record(record)])
    assert summary["multi_call_turns"] == 1
