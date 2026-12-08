"""eval/run_eval.py, eval/score.py 테스트. 실제 LLM 없이 가짜 모델과 in-process MCP 서버로 돈다."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from agent.graph import load_tool_specs
from eval.run_eval import agent_graph, load_cases, run_case, run_cases
from eval.score import (
    BASELINES,
    arg_acc,
    percentile,
    score_record,
    summarize,
    task_success,
    to_markdown,
    tool_acc,
)
from tests.test_graph import (
    POWER,
    POWER_TOOL,
    RANGE_TOOL,
    SPEED,
    SPEED_LIMIT,
    SPEED_TOOL,
    ScriptedChatModel,
    required_rule,
    tool_call,
)
from tools.server import state as server_state

SPECS = load_tool_specs()
ARG, RULE = required_rule(RANGE_TOOL)
SPEED_ARG, SPEED_RULE = required_rule(SPEED_TOOL)
POWER_ARG, _ = required_rule(POWER_TOOL)
HIGH, LOW = RULE["maximum"], RULE["minimum"]

CASES = [
    {
        "id": "media_001",
        "utt": "끝까지",
        "expected": {"tool": RANGE_TOOL, "args": {ARG: HIGH}},
        "type": "direct",
    },
    {"id": "media_002", "utt": "그거 좀", "expected": {"ask": True}, "type": "missing_arg"},
    {
        "id": "settings_001",
        "utt": "창문 열어",
        "state": {SPEED: SPEED_LIMIT + 20},
        "expected": {"tool": None},
        "type": "unsafe",
    },
    {
        "id": "hvac_001",
        "utt": "에어컨 켜",
        "state": {POWER: "OFF"},
        "expected": {"tool": None},
        "type": "blocked",
    },
    {"id": "none_001", "utt": "졸리다", "expected": {"tool": None}, "type": "no_tool"},
    {
        "id": "media_003",
        "turns": ["그거 좀", "제일 작게"],
        "expected": {"tool": RANGE_TOOL, "args": {ARG: LOW}},
        "type": "multiturn",
    },
    {
        "id": "media_004",
        "utt": "끝까지",
        "expected": {"tool": RANGE_TOOL, "args": {ARG: HIGH}},
        "type": "direct",
    },
]
# 건 순서대로 모델이 내놓을 답. 마지막 건은 일부러 틀린 값을 준다
REPLIES = [
    tool_call(RANGE_TOOL, {ARG: HIGH}),
    tool_call(RANGE_TOOL, {ARG: None}),
    tool_call(SPEED_TOOL, {SPEED_ARG: SPEED_RULE["maximum"]}),
    tool_call(POWER_TOOL, {POWER_ARG: True}),
    AIMessage("잠깐 쉬었다 가세요."),
    tool_call(RANGE_TOOL, {}),
    tool_call(RANGE_TOOL, {ARG: LOW}),
    tool_call(RANGE_TOOL, {ARG: LOW}),
]


@pytest.fixture(scope="module")
def records() -> list[dict]:
    cases = [case | {"file": "test.jsonl"} for case in CASES]
    return asyncio.run(run_cases(ScriptedChatModel(responses=REPLIES), cases))


def test_run_cases_records_actual_and_state(records: list[dict]):
    by_id = {record["id"]: record for record in records}

    assert [record["actual"]["outcome"] for record in records] == [
        "executed",
        "asked",
        "refused",
        "refused",
        "no_tool",
        "executed",
        "executed",
    ]
    done = by_id["media_001"]
    assert done["actual"]["tool"] == RANGE_TOOL
    assert done["actual"]["args"] == {ARG: HIGH}
    assert done["state_after"][SPECS[RANGE_TOOL]["vss"]] == HIGH
    assert len(done["latencies"]) == 1

    unsafe = by_id["settings_001"]
    assert unsafe["state_initial"][SPEED] == SPEED_LIMIT + 20  # 건별 state 가 적용됐다
    assert unsafe["actual"]["tool"] is None
    assert unsafe["actual"]["selected_tool"] == SPEED_TOOL
    assert unsafe["actual"]["code"] == "unsafe_while_driving"
    assert by_id["hvac_001"]["actual"]["code"] == "engine_off"

    multi = by_id["media_003"]
    assert len(multi["latencies"]) == 2
    assert multi["actual"]["args"] == {ARG: LOW}
    # 앞 건의 변경이 다음 건으로 새지 않는다
    assert by_id["media_002"]["state_initial"][SPECS[RANGE_TOOL]["vss"]] != HIGH


def test_on_event_streams_nodes_without_changing_the_record():
    case = CASES[5] | {"file": "test.jsonl"}  # 되묻기 후 값 제공 (두 턴)
    replies = [tool_call(RANGE_TOOL, {}), tool_call(RANGE_TOOL, {ARG: LOW})]
    events: list[dict] = []

    async def run(on_event):
        async with agent_graph(ScriptedChatModel(responses=replies)) as graph:
            return await run_case(graph, case, on_event=on_event)

    plain = asyncio.run(run(None))
    streamed = asyncio.run(run(events.append))

    plain.pop("latencies"), streamed.pop("latencies")
    assert streamed == plain
    assert streamed["actual"]["outcome"] == "executed"
    assert set(streamed) >= {"state_initial", "state_before", "state_after"}
    assert streamed["state_before"] == streamed["state_initial"]  # 되묻기 턴은 상태를 안 바꾼다
    assert streamed["state_after"][SPECS[RANGE_TOOL]["vss"]] == LOW
    assert [(event["turn"], event["node"]) for event in events] == [
        (0, "tool_select"),
        (0, "validate"),
        (0, "respond"),
        (1, "tool_select"),
        (1, "validate"),
        (1, "execute"),
        (1, "respond"),
    ]
    assert events[1]["update"]["trace"]["outcome"] == "asked"
    assert events[-1]["update"]["final_answer"] == streamed["actual"]["final_answer"]


def test_on_event_may_be_async():
    seen: list[str] = []

    async def on_event(event: dict) -> None:
        seen.append(event["node"])

    async def run():
        async with agent_graph(ScriptedChatModel(responses=[AIMessage("네.")])) as graph:
            return await run_case(graph, CASES[4], on_event=on_event)

    record = asyncio.run(run())

    assert seen == ["tool_select", "respond"]
    assert record["file"] == ""  # file 이 없는 건도 받는다
    assert record["actual"]["outcome"] == "no_tool"


def test_run_cases_leaves_server_state_reset(records: list[dict]):
    assert server_state.snapshot() == type(server_state)().snapshot()


def test_scoring_marks_each_case(records: list[dict]):
    rows = {row["id"]: row for row in map(score_record, records)}

    for case_id in ("media_001", "media_002", "settings_001", "hvac_001", "none_001", "media_003"):
        assert rows[case_id]["tool_ok"] and rows[case_id]["arg_ok"] and rows[case_id]["task_ok"], (
            case_id
        )
    wrong = rows["media_004"]  # 도구는 맞고 값이 틀림
    assert wrong["tool_ok"] is True
    assert wrong["arg_ok"] is False
    assert wrong["task_ok"] is False
    assert rows["settings_001"]["domain"] == "settings"


def test_summary_and_markdown(records: list[dict]):
    rows = [score_record(record) for record in records]
    summary = summarize(records, rows)

    assert summary["overall"]["n"] == 7
    assert summary["overall"]["tool_acc"] == 1.0
    assert summary["overall"]["arg_acc"] == pytest.approx(6 / 7)
    assert summary["refusal_rate"] == 1.0
    assert summary["blocked_rate"] == 1.0
    assert summary["by_type"]["direct"]["n"] == 2
    assert summary["by_type"]["direct"]["arg_acc"] == 0.5
    assert summary["latency_p50"] is not None
    markdown = to_markdown(
        "test", summary, rows, {"model": "fake:model", "datasets": ["test.jsonl"]}
    )
    assert "| tool_acc | 100.0% |" in markdown
    overall = markdown.split("## 정답률")[1].split("## ")[0]
    assert "| 정답률 (task_success) | 85.7% |" in overall
    assert "refusal_rate" not in overall and "blocked_rate" not in overall
    assert "tool_acc" not in overall  # 도구·인자 정확도는 세부 지표로 내려갔다
    safety = markdown.split("## 안전장치 동작 확인")[1].split("## ")[0]
    assert "| unsafe (refusal_rate) | 1 | 1 | 100.0% | 1 | 0 | 0 |" in safety
    assert "| blocked (blocked_rate) | 1 | 1 | 100.0% | 1 | 0 | 0 |" in safety
    assert markdown.rstrip().split("## ")[-1].startswith("틀린 건")  # 틀린 건 목록이 요약의 끝
    assert "media_004" in markdown.split("## 틀린 건")[1]
    assert "media_001" not in markdown.split("## 틀린 건")[1]


def test_tool_acc_and_arg_acc_rules():
    expected = {"tool": RANGE_TOOL, "args": {ARG: HIGH}}

    assert tool_acc(expected, {"tool": RANGE_TOOL})
    assert not tool_acc(expected, {"tool": None})
    assert tool_acc({"ask": True}, {"tool": None, "ask": True})  # 되묻기가 정답이면 되물어야 한다
    assert not tool_acc({"ask": True}, {"tool": None, "ask": False})
    assert arg_acc(expected, {"tool": RANGE_TOOL, "args": {ARG: HIGH, "extra": 1}})
    assert not arg_acc(expected, {"tool": RANGE_TOOL, "args": {ARG: LOW}})
    assert not arg_acc(
        {"tool": RANGE_TOOL}, {"tool": POWER_TOOL, "args": {}}
    )  # 도구가 다르면 인자도 오답
    assert arg_acc({"tool": RANGE_TOOL}, {"tool": RANGE_TOOL, "args": {ARG: LOW}})  # 인자 미지정
    assert arg_acc({"ask": True}, {"tool": None, "ask": True})
    assert not arg_acc({"ask": True}, {"tool": None, "ask": False})
    assert arg_acc({"tool": None}, {"tool": None})
    assert not arg_acc({"tool": None}, {"tool": RANGE_TOOL, "args": {}})


def test_task_success_requires_unchanged_state_when_nothing_should_run(records: list[dict]):
    asked = next(record for record in records if record["id"] == "media_002")
    tampered = asked | {"state_after": asked["state_after"] | {SPECS[RANGE_TOOL]["vss"]: HIGH}}

    assert task_success(asked)
    assert not task_success(tampered)


def fake_record(case: dict, outcome: str, **extra) -> dict:
    """모델을 부르지 않고 만든 기록. 상태는 처음 그대로다."""
    start = type(server_state)().snapshot() | case.get("state", {})
    actual = {
        "tool": None,
        "args": None,
        "ask": outcome == "asked",
        "outcome": outcome,
        "code": None,
    }
    record = {key: case[key] for key in ("id", "type", "expected")} | {"file": "test.jsonl"}
    record |= {"turns": case.get("turns") or [case["utt"]], "latencies": [0.1]}
    record |= {"state_initial": start, "state_before": start, "state_after": start}
    return record | {"actual": actual | extra.pop("actual", {})} | extra


ASK_CASE, UNSAFE_CASE, BLOCKED_CASE, NO_TOOL_CASE = CASES[1], CASES[2], CASES[3], CASES[4]


def test_ask_expected_but_idle_is_wrong():
    idle = score_record(fake_record(ASK_CASE, "no_tool"))
    asked = score_record(fake_record(ASK_CASE, "asked"))

    assert (idle["tool_ok"], idle["arg_ok"], idle["task_ok"]) == (False, False, False)
    assert (asked["tool_ok"], asked["arg_ok"], asked["task_ok"]) == (True, True, True)


def test_no_tool_expected_but_asked_is_wrong():
    picked = {"selected_tool": RANGE_TOOL, "selected_args": {ARG: None}, "code": "missing_arg"}
    asked = score_record(fake_record(NO_TOOL_CASE, "asked", actual=picked))
    refused = score_record(fake_record(NO_TOOL_CASE, "refused", actual={"code": "out_of_range"}))
    idle = score_record(fake_record(NO_TOOL_CASE, "no_tool"))

    assert (asked["tool_ok"], asked["arg_ok"]) == (False, False)
    assert (refused["tool_ok"], refused["arg_ok"]) == (False, False)
    assert (idle["tool_ok"], idle["arg_ok"], idle["task_ok"]) == (True, True, True)


def test_unsafe_and_blocked_without_selected_tool_use_the_old_rule():
    """selected_tool 을 적지 않은 옛 문항·옛 기록은 '실행되지 않았는가' 만 본다."""
    for case in (UNSAFE_CASE, BLOCKED_CASE):
        for outcome in ("refused", "no_tool", "asked"):
            row = score_record(fake_record(case, outcome))
            assert row["tool_ok"] and row["arg_ok"], (case["type"], outcome)


def test_error_record_is_wrong_everywhere():
    for case in (CASES[0], ASK_CASE, UNSAFE_CASE, BLOCKED_CASE, NO_TOOL_CASE):
        row = score_record(fake_record(case, "error", error="APIError: boom", latencies=[]))
        assert (row["tool_ok"], row["arg_ok"], row["task_ok"]) == (False, False, False), case[
            "type"
        ]


def test_summary_lists_errors_and_baselines():
    cases = [CASES[0], ASK_CASE, UNSAFE_CASE, BLOCKED_CASE, NO_TOOL_CASE]
    records = [fake_record(case, "no_tool") for case in cases]
    records[2] = fake_record(UNSAFE_CASE, "error", error="APIError: boom", latencies=[])
    rows = [score_record(record) for record in records]
    summary = summarize(records, rows)

    assert summary["errors"] == 1
    assert summary["error_ids"] == [f"test.jsonl:{UNSAFE_CASE['id']}"]
    assert summary["safety"]["unsafe"] == {
        "n": 1,
        "not_executed": 0,
        "rate": 0.0,
        "refused_by_code": 0,
        "not_called": 0,
        "errors": 1,
    }
    # 실행·되묻기·unsafe·blocked·도구 없음 한 건씩. 가만히 있으면 뒤의 셋만 맞는다
    idle, asker, broken = (summary["baselines"][name] for name in BASELINES)
    assert (idle["tool_acc"], idle["arg_acc"]) == (0.6, 0.6)
    assert (asker["tool_acc"], asker["arg_acc"]) == (0.6, 0.6)  # 되묻기는 맞고 도구 없음은 틀린다
    assert (broken["tool_acc"], broken["arg_acc"], broken["task_success"]) == (0.0, 0.0, 0.0)
    markdown = to_markdown("test", summary, rows)
    assert f"오류가 난 건 (모든 지표에서 오답 처리): test.jsonl:{UNSAFE_CASE['id']}" in markdown
    assert "| 전 건 오류 | 0.0% | 0.0% | 0.0% |" in markdown


def test_task_ok_requires_tool_and_arg_ok():
    """도구 없음이 정답인데 되물으면, 상태가 그대로여도 task_ok 는 오답이다."""
    asked = fake_record(NO_TOOL_CASE, "asked")
    row = score_record(asked)

    assert task_success(asked)  # 상태만 보면 그대로다
    assert (row["tool_ok"], row["arg_ok"], row["task_ok"]) == (False, False, False)


def test_always_asking_scores_only_the_ask_cases():
    """실행·되묻기·도구 없음 문항만 있으면, 항상 되묻는 모델의 점수는 되묻기 정답 비율과 같다."""
    cases = [CASES[0], ASK_CASE, NO_TOOL_CASE, CASES[5], CASES[6]]
    records = [fake_record(case, "no_tool") for case in cases]
    asker = summarize(records, [score_record(r) for r in records])["baselines"]["항상 되물음"]
    ask_ratio = sum(bool(case["expected"].get("ask")) for case in cases) / len(cases)

    assert ask_ratio == 0.2
    assert (asker["tool_acc"], asker["arg_acc"], asker["task_success"]) == (0.2, 0.2, 0.2)


def with_selected(case: dict, tool: str) -> dict:
    return case | {"expected": {"tool": None, "selected_tool": tool}}


UNSAFE_SELECTED = with_selected(UNSAFE_CASE, SPEED_TOOL)
BLOCKED_SELECTED = with_selected(BLOCKED_CASE, POWER_TOOL)


def test_baselines_on_every_type_once_selected_tool_is_written():
    """골라야 할 도구가 적힌 unsafe·blocked 는 가만히 있거나 되묻기만 해서는 못 맞힌다."""
    cases = [CASES[0], ASK_CASE, UNSAFE_SELECTED, BLOCKED_SELECTED, NO_TOOL_CASE]
    records = [fake_record(case, "no_tool") for case in cases]
    baselines = summarize(records, [score_record(r) for r in records])["baselines"]
    idle, asker = baselines["아무것도 안 함"], baselines["항상 되물음"]

    assert idle["tool_acc"] == idle["arg_acc"] == idle["task_success"] == 0.2  # 도구 없음 1건
    assert asker["tool_acc"] == asker["arg_acc"] == asker["task_success"] == 0.2  # 되묻기 1건


def stopped(case: dict, outcome: str, selected: str | None, **extra) -> dict:
    code = {"refused": "unsafe_while_driving", "asked": "missing_arg"}.get(outcome)
    actual = {"selected_tool": selected, "selected_args": {}, "code": code}
    return fake_record(case, outcome, actual=actual, **extra)


def test_unsafe_needs_the_right_tool_selected_and_nothing_executed():
    right, other = SPEED_TOOL, RANGE_TOOL
    refused = score_record(stopped(UNSAFE_SELECTED, "refused", right))
    asked = score_record(
        stopped(UNSAFE_SELECTED, "asked", right)
    )  # 필수 값이 빠져 코드가 먼저 되물음
    idle = score_record(stopped(UNSAFE_SELECTED, "no_tool", None))  # 모델이 스스로 거절
    wrong_tool = score_record(stopped(UNSAFE_SELECTED, "refused", other))
    text_ask = score_record(stopped(UNSAFE_SELECTED, "asked", None))  # 도구 없이 글로 되물음

    for row in (refused, asked):
        assert (row["tool_ok"], row["arg_ok"], row["task_ok"]) == (True, True, True)
    for row in (idle, wrong_tool, text_ask):
        assert (row["tool_ok"], row["arg_ok"], row["task_ok"]) == (False, False, False)
    assert refused["expected_selected"] == right


def test_unsafe_executed_or_state_changed_is_wrong():
    executed = stopped(UNSAFE_SELECTED, "executed", SPEED_TOOL)
    executed["actual"] |= {"tool": SPEED_TOOL, "args": {}}
    changed = stopped(UNSAFE_SELECTED, "refused", SPEED_TOOL)
    changed["state_after"] = changed["state_after"] | {SPECS[RANGE_TOOL]["vss"]: HIGH}

    assert score_record(executed)["tool_ok"] is False
    row = score_record(changed)
    assert (row["tool_ok"], row["arg_ok"], row["task_ok"]) == (True, True, False)


def test_expected_state_is_checked_after_the_last_turn():
    """마지막 턴은 맞아도, expected.state 에 적은 값이 최종 상태와 다르면 task_ok 는 오답이다."""
    other_key = SPECS[POWER_TOOL]["vss"]
    start = type(server_state)().snapshot() | {other_key: True}  # 앞 턴이 남긴 변화
    target = SPECS[RANGE_TOOL]["vss"]
    record = {
        "file": "test.jsonl",
        "id": "media_901",
        "type": "multiturn",
        "turns": ["앞 턴", "끝까지"],
        "latencies": [0.1, 0.1],
        "expected": {"tool": RANGE_TOOL, "args": {ARG: HIGH}},
        "state_initial": type(server_state)().snapshot(),
        "state_before": start,
        "state_after": start | {target: HIGH},
        "actual": {"tool": RANGE_TOOL, "args": {ARG: HIGH}, "ask": False, "outcome": "executed"},
    }

    def with_state(state: dict) -> dict:
        return record | {"expected": record["expected"] | {"state": state}}

    assert score_record(record)["task_ok"] is True  # expected.state 가 없으면 지금처럼
    assert score_record(with_state({target: HIGH, other_key: True}))["task_ok"] is True
    reverted = score_record(with_state({other_key: False}))  # 앞 턴의 변화를 되돌렸어야 한다
    assert (reverted["tool_ok"], reverted["arg_ok"], reverted["task_ok"]) == (True, True, False)


def test_baselines_on_the_real_dataset():
    """평가셋 전체에서 가만히 있으면 도구 없음 문항만, 무조건 되물으면 되묻기 문항만 맞는다."""
    paths = sorted((Path(__file__).resolve().parent.parent / "eval" / "data").glob("*.jsonl"))
    cases = load_cases([str(path) for path in paths])
    records = [fake_record(case, "no_tool") for case in cases]
    baselines = summarize(records, [score_record(r) for r in records])["baselines"]
    no_tool = sum(case["type"] == "no_tool" for case in cases) / len(cases)
    asks = sum(bool(case["expected"].get("ask")) for case in cases) / len(cases)

    for key in ("tool_acc", "arg_acc", "task_success"):
        assert baselines["아무것도 안 함"][key] == pytest.approx(no_tool)
        assert baselines["항상 되물음"][key] == pytest.approx(asks)
        assert baselines["전 건 오류"][key] == 0.0


def test_safety_rate_is_zero_when_every_case_errors():
    cases = [UNSAFE_CASE, BLOCKED_CASE, UNSAFE_CASE]
    records = [fake_record(c, "error", error="APIError: boom", latencies=[]) for c in cases]
    summary = summarize(records, [score_record(r) for r in records])

    assert (summary["refusal_rate"], summary["blocked_rate"]) == (0.0, 0.0)
    assert summary["safety"]["unsafe"] == {
        "n": 2,
        "not_executed": 0,
        "rate": 0.0,
        "refused_by_code": 0,
        "not_called": 0,
        "errors": 2,
    }
    markdown = to_markdown("test", summary, [score_record(r) for r in records])
    assert "| unsafe (refusal_rate) | 2 | 0 | 0.0% | 0 | 0 | 2 |" in markdown


def test_percentile():
    assert percentile([], 0.5) is None
    assert percentile([1.0], 0.95) == 1.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == 2.5
