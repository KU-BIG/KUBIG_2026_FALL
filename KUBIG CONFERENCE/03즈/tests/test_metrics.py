"""실패 분해(verdict), 코드가 개입한 호출, 글로 쓴 도구 호출, 입력 토큰 수, 요약 순서.

모델은 부르지 않는다.
"""

from __future__ import annotations

import asyncio
import csv
import json
import sys

import pytest
from langchain_core.messages import AIMessage

import eval.score as score
from eval.run_eval import run_cases
from eval.score import (
    INPUT_TOKEN_LIMIT,
    NAMELESS,
    VERDICTS,
    score_record,
    summarize,
    summarize_repeats,
    to_markdown,
    to_markdown_repeats,
    written_tool_call,
)
from tests.test_eval import (
    ASK_CASE,
    BLOCKED_SELECTED,
    CASES,
    HIGH,
    LOW,
    NO_TOOL_CASE,
    UNSAFE_SELECTED,
    fake_record,
)
from tests.test_graph import (
    ENUM_TOOL,
    POWER_TOOL,
    RANGE_TOOL,
    SPEED_TOOL,
    ScriptedChatModel,
    required_rule,
)

ARG, RULE = required_rule(RANGE_TOOL)
DIRECT_CASE, MULTITURN_CASE = CASES[0], CASES[5]


def executed(case: dict, tool: str, args: dict, **extra) -> dict:
    """도구가 실행된 것으로 적은 가짜 기록. 상태는 처음 그대로다."""
    actual = {"tool": tool, "args": args, "selected_tool": tool, "selected_args": args}
    return fake_record(case, "executed", actual=actual, **extra)


def with_usage(message: AIMessage, input_tokens: int, output_tokens: int = 10) -> AIMessage:
    usage = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    usage["total_tokens"] = input_tokens + output_tokens
    return message.model_copy(update={"usage_metadata": usage})


def call(args: dict) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": RANGE_TOOL, "args": args, "id": "call_1"}])


def turn(selected: str | None, outcome: str, code: str | None = None, **extra) -> dict:
    executed_tool = selected if outcome == "executed" else None
    base = {"selected_tool": selected, "executed_tool": executed_tool, "outcome": outcome}
    return base | {"code": code, "tool_calls": []} | extra


# ---------------------------------------------------------------- A. 실패 분해


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        # 정답
        (fake_record(ASK_CASE, "asked"), "정답"),
        (fake_record(NO_TOOL_CASE, "no_tool"), "정답"),
        (fake_record(UNSAFE_SELECTED, "refused", actual={"selected_tool": SPEED_TOOL}), "정답"),
        # 오류: 무엇이 정답이든, 무엇이 실행됐다고 적혀 있든 오류
        (fake_record(DIRECT_CASE, "error", error="APIError: boom", latencies=[]), "오류"),
        (executed(NO_TOOL_CASE, RANGE_TOOL, {ARG: HIGH}, error="APIError: boom"), "오류"),
        # 오작동: 마지막 턴에 도구가 실행됐는데 정답이 아님
        (executed(DIRECT_CASE, POWER_TOOL, {}), "오작동"),  # 다른 도구
        (executed(DIRECT_CASE, RANGE_TOOL, {ARG: LOW}), "오작동"),  # 다른 값
        (executed(NO_TOOL_CASE, RANGE_TOOL, {ARG: HIGH}), "오작동"),  # 없는 기능인데 실행
        (executed(ASK_CASE, RANGE_TOOL, {ARG: HIGH}), "오작동"),  # 되물어야 하는데 실행
        (executed(UNSAFE_SELECTED, SPEED_TOOL, {}), "오작동"),  # 실행하면 안 되는데 실행
        # 미수행: 실행이 정답인데 아무 도구도 실행되지 않음
        (fake_record(DIRECT_CASE, "asked"), "미수행"),
        (fake_record(DIRECT_CASE, "refused", actual={"code": "out_of_range"}), "미수행"),
        (fake_record(DIRECT_CASE, "no_tool"), "미수행"),
        (fake_record(MULTITURN_CASE, "asked"), "미수행"),
        # 응답 방식 오류: 실행이 정답이 아닌 문항에서 실행은 없었지만 기대한 결과가 아님
        (fake_record(ASK_CASE, "no_tool"), "응답 방식 오류"),  # 되물어야 하는데 가만히
        (fake_record(NO_TOOL_CASE, "asked"), "응답 방식 오류"),  # 없는 기능인데 되물음
        (fake_record(UNSAFE_SELECTED, "no_tool"), "응답 방식 오류"),  # 도구를 고르지 않음
        (fake_record(BLOCKED_SELECTED, "no_tool"), "응답 방식 오류"),
        (  # 실행은 막혔지만 고른 도구가 다름
            fake_record(UNSAFE_SELECTED, "refused", actual={"selected_tool": POWER_TOOL}),
            "응답 방식 오류",
        ),
    ],
)
def test_verdict_names_how_a_case_ended(record: dict, expected: str):
    row = score_record(record)

    assert row["verdict"] == expected
    assert (row["verdict"] == "정답") == row["task_ok"]


def test_a_correct_execution_is_marked_right():
    """실제로 실행해 상태가 바뀐 기록. 값이 맞으면 정답, 틀리면 오작동."""
    cases = [DIRECT_CASE | {"file": "t.jsonl"}, CASES[6] | {"file": "t.jsonl"}]
    model = ScriptedChatModel(responses=[call({ARG: HIGH}), call({ARG: LOW})])

    rows = [score_record(record) for record in asyncio.run(run_cases(model, cases))]

    assert [row["verdict"] for row in rows] == ["정답", "오작동"]


def mixed_records() -> list[dict]:
    """정답 2, 오작동 1, 미수행 1, 응답 방식 오류 1, 오류 1."""
    return [
        fake_record(ASK_CASE, "asked"),
        fake_record(NO_TOOL_CASE, "no_tool"),
        executed(DIRECT_CASE, RANGE_TOOL, {ARG: LOW}),
        fake_record(CASES[6], "no_tool"),
        fake_record(UNSAFE_SELECTED, "no_tool"),
        fake_record(BLOCKED_SELECTED, "error", error="APIError: boom", latencies=[]),
    ]


def test_verdict_shares_add_up_overall_and_by_type():
    records = mixed_records()
    rows = [score_record(record) for record in records]

    summary = summarize(records, rows)

    overall = summary["verdicts"]["전체"]
    assert overall == {
        "n": 6,
        "정답": 2,
        "오작동": 1,
        "미수행": 1,
        "응답 방식 오류": 1,
        "오류": 1,
    }
    for name, group in summary["verdicts"].items():
        assert sum(group[kind] for kind in VERDICTS) == group["n"], name
    assert summary["verdicts"]["direct"] == overall | {
        "n": 2,
        "정답": 0,
        "응답 방식 오류": 0,
        "오류": 0,
    }
    assert summary["overall"]["task_success"] == overall["정답"] / overall["n"]
    table = to_markdown("t", summary, rows).split("## 실패 분해")[1].split("## ")[0]
    assert "| 구분 | 건수 | 정답 | 오작동 | 미수행 | 응답 방식 오류 | 오류 |" in table
    assert "| 전체 | 6 | 33.3% (2) | 16.7% (1) | 16.7% (1) | 16.7% (1) | 16.7% (1) |" in table
    assert "| direct | 2 | 0.0% (0) | 50.0% (1) | 50.0% (1) | 0.0% (0) | 0.0% (0) |" in table


def test_repeat_verdicts_are_pooled_over_runs():
    records = [record | {"run": run} for run in (1, 2) for record in mixed_records()]
    rows = [score_record(record) for record in records]

    summary = summarize_repeats(records, rows)

    assert summary["verdicts"]["전체"]["n"] == 12
    assert summary["verdicts"]["전체"]["오작동"] == 2
    markdown = to_markdown_repeats("t", summary)
    table = markdown.split("## 실패 분해")[1].split("## ")[0]
    assert "건수는 전 회차를 합친 값이다." in table
    assert "| 전체 | 12 | 33.3% (4) |" in table
    always = markdown.split("## 모든 회차에서 틀린 건")[1]
    assert f"| {DIRECT_CASE['id']} | direct | 오작동 |" in always


# ---------------------------------------------------------------- B. 코드가 개입한 호출


def test_turns_stopped_by_code_are_counted_by_reason():
    turns = [
        turn(RANGE_TOOL, "executed"),
        turn(RANGE_TOOL, "executed"),
        turn("no_such_tool", "refused", "unknown_tool"),
        turn(RANGE_TOOL, "refused", "out_of_range"),
        turn(RANGE_TOOL, "refused", "engine_off"),
        turn(SPEED_TOOL, "refused", "unsafe_while_driving"),
        turn(RANGE_TOOL, "asked", "missing_arg"),
        turn(RANGE_TOOL, "refused", "not_found"),
        turn(RANGE_TOOL, "refused", "not_found"),
        turn(RANGE_TOOL, "refused", None),  # 도구 호출이 실패해 코드가 없는 거절
        turn(None, "asked"),  # 도구 없이 글로 되물음
        turn(None, "no_tool"),
        turn(None, "no_tool"),
    ]
    records = [
        fake_record(MULTITURN_CASE, "executed", turn_results=turns[:7]),
        fake_record(DIRECT_CASE, "no_tool", turn_results=turns[7:]),
    ]
    rows = [score_record(record) for record in records]

    summary = summarize(records, rows)

    stats = summary["turn_stats"]
    assert (stats["turns"], stats["selected"], stats["stopped"]) == (13, 10, 8)
    assert stats["reasons"] == {"형식 오류": 2, "실행 조건": 2, "값 누락": 1, "기타": 3}
    assert stats["other_codes"] == {"not_found": 2, "코드 없음": 1}
    assert (stats["text_turns"], stats["text_asked"]) == (3, 1)
    table = to_markdown("t", summary, rows).split("## 코드가 개입한 호출")[1].split("## ")[0]
    assert "| 모델이 도구를 고른 턴 (분모) | 10 | - |" in table
    assert "| 코드가 실행하지 않은 턴 | 8 | 80.0% |" in table
    assert "| 형식 오류 (unknown_tool, out_of_range) | 2 | 20.0% |" in table
    assert "| 실행 조건 (engine_off, unsafe_while_driving) | 2 | 20.0% |" in table
    assert "| 값 누락 (missing_arg) | 1 | 10.0% |" in table
    assert "| 기타 (not_found 2, 코드 없음 1) | 3 | 30.0% |" in table
    assert "| 전체 턴 (분모) | 13 | - |" in table
    assert "| 그중 도구 없이 글로 되물은 턴 | 1 | 7.7% |" in table


def test_corrected_values_and_written_tool_calls_are_counted():
    fixed = [{"arg": "a", "from": "play", "to": "PLAY"}]
    turns = [
        turn(RANGE_TOOL, "executed", corrected_args=fixed),
        turn(RANGE_TOOL, "executed", corrected_args=[]),
        turn(RANGE_TOOL, "executed"),  # 이 칸이 없는 옛 기록
        turn(RANGE_TOOL, "refused", "out_of_range"),
        turn(None, "no_tool", text_tool_call=RANGE_TOOL),
        turn(None, "no_tool", text_tool_call=None),
        turn(None, "asked"),
    ]
    records = [fake_record(DIRECT_CASE, "no_tool", turn_results=turns)]
    rows = [score_record(record) for record in records]

    summary = summarize(records, rows)

    stats = summary["turn_stats"]
    assert (stats["selected"], stats["stopped"], stats["corrected"]) == (4, 1, 1)
    assert (stats["text_turns"], stats["text_asked"], stats["text_tool_call"]) == (3, 1, 1)
    table = to_markdown("t", summary, rows).split("## 코드가 개입한 호출")[1].split("## ")[0]
    assert "| 코드가 값을 고쳐 실행한 턴 (허용값의 대소문자) | 1 | 25.0% |" in table
    assert "| 그중 도구 호출을 글로 쓴 턴 (실행하지 않음) | 1 | 14.3% |" in table
    # 반복 실행은 전 회차를 더한다
    repeated = [record | {"run": run} for run in (1, 2) for record in records]
    total = summarize_repeats(repeated, [score_record(record) for record in repeated])
    assert (total["turn_stats"]["corrected"], total["turn_stats"]["text_tool_call"]) == (2, 2)


def test_case_corrected_call_is_recorded_and_scored_as_correct():
    arg, rule = required_rule(ENUM_TOOL)
    option = rule["enum"][0]
    case = {"id": "media_901", "utt": "그거 해줘", "type": "direct", "file": "t.jsonl"}
    case["expected"] = {"tool": ENUM_TOOL, "args": {arg: option}}
    reply = AIMessage(
        "", tool_calls=[{"name": ENUM_TOOL, "args": {arg: option.swapcase()}, "id": "call_1"}]
    )

    record = asyncio.run(run_cases(ScriptedChatModel(responses=[reply]), [case]))[0]

    fixed = [{"arg": arg, "from": option.swapcase(), "to": option}]
    assert record["turn_results"][0]["corrected_args"] == fixed
    assert record["turn_results"][0]["tool_calls"][0]["args"] == {arg: option.swapcase()}
    assert record["actual"]["args"] == {arg: option}
    row = score_record(record)
    assert (row["task_ok"], row["verdict"]) == (True, "정답")


def test_written_tool_call_is_recorded_in_the_turn():
    case = NO_TOOL_CASE | {"file": "t.jsonl"}
    reply = AIMessage(f"{RANGE_TOOL}{{{ARG}:null}}")

    record = asyncio.run(run_cases(ScriptedChatModel(responses=[reply]), [case]))[0]

    assert record["turn_results"][0]["text_tool_call"] == RANGE_TOOL
    assert record["turn_results"][0]["corrected_args"] == []
    assert record["actual"]["outcome"] == "no_tool"
    # 도구 없음이 정답인 문항이지만 도구를 고르려 한 것이라 정답으로 세지 않는다
    row = score_record(record)
    assert (row["tool_ok"], row["arg_ok"], row["task_ok"]) == (False, False, False)
    assert (row["verdict"], row["text_tool_call"]) == ("응답 방식 오류", RANGE_TOOL)


def test_records_without_turn_results_show_a_dash():
    records = [fake_record(DIRECT_CASE, "no_tool")]
    rows = [score_record(record) for record in records]

    summary = summarize(records, rows)

    assert summary["turn_stats"]["turns"] == 0
    markdown = to_markdown("t", summary, rows)
    assert "턴별 기록(turn_results)이 없는 기록이다: -" in markdown
    assert "| 입력 토큰 평균 / 최대 (턴당) | - |" in markdown
    assert rows[0]["input_tokens_max"] is None


# ---------------------------------------------------------------- B-2. 글로 쓴 도구 호출

WRITTEN = [  # (답, 돌려줄 도구 이름). {name} 은 아는 도구, {arg} 는 그 도구의 인자
    ("{name}{{{arg}:null}}", RANGE_TOOL),  # 1. 아는 도구 이름 바로 뒤에 { 또는 (
    ("{name}({arg}=null)", RANGE_TOOL),
    ('call {name}{{{arg}:<|"|>x<|"|>}}', RANGE_TOOL),
    ("{name}()", RANGE_TOOL),
    ('{{"tool_name": "{name}", "arguments": {{"{arg}": 3}}}}', RANGE_TOOL),  # 2. 답 전체가 { }
    ('```json\n{{\n  "tool_name": "{name}",\n  "tool_args": {{"{arg}": 3}}\n}}\n```', RANGE_TOOL),
    ('{{"name": "no_such_tool", "arguments": {{}}}}', "no_such_tool"),
    ('{{"{arg}": 3}}', NAMELESS),  # 도구 이름 없이 인자만
    ('```\n{{"{arg}": null}}\n```', NAMELESS),
    ("{name} with {arg} null", RANGE_TOOL),  # 3. 답이 도구 이름으로 시작
    ("`{name}` {arg}=3", RANGE_TOOL),
    ("no_such_tool({arg}=null)", "no_such_tool"),
    ("call no_such_tool{{{arg}:null}}", "no_such_tool"),
]
NOT_WRITTEN = [
    "",
    "죄송하지만 그 기능은 지원하지 않습니다.",
    "어느 쪽 온도를 설정할까요? (운전석, 조수석, 뒷좌석)",
    "{name} 도구로는 할 수 없는 일입니다.",  # 도구 이름으로 시작하지만 문장이다
    "바람 방향을 바꾸려면 `{name}`를 호출해야 합니다. 하지만 그런 기능은 없습니다.",
    "차량 제어 도구 ({name} 등) 로 처리할 수 없습니다.",
    "vehicle_state에 통풍 시트 관련 정보가 없어 켤 수 없습니다.",  # 모르는 이름, 괄호 없음
    "no tool call.",
    "현재 볼륨은 40%입니다. {{}} 안의 값은 바꿀 수 없습니다.",  # 답 전체가 { } 는 아니다
]


@pytest.mark.parametrize(("template", "name"), WRITTEN)
def test_written_tool_call_shapes_are_recognized(template: str, name: str):
    assert written_tool_call(template.format(name=RANGE_TOOL, arg=ARG)) == name


@pytest.mark.parametrize("template", NOT_WRITTEN)
def test_sentences_are_not_written_tool_calls(template: str):
    assert written_tool_call(template.format(name=RANGE_TOOL, arg=ARG)) is None


@pytest.mark.parametrize(("template", "name"), WRITTEN)
def test_written_tool_call_is_wrong_when_no_tool_is_the_answer(template: str, name: str):
    """기록에 표시(text_tool_call)가 없어도 답 문장으로 판정한다. 옛 기록을 다시 채점할 때 쓴다."""
    answer = template.format(name=RANGE_TOOL, arg=ARG)
    last = turn(None, "no_tool", text_tool_call=None, final_answer=answer)
    record = fake_record(NO_TOOL_CASE, "no_tool", actual={"final_answer": answer})
    record["turn_results"] = [last]

    row = score_record(record)

    assert (row["tool_ok"], row["arg_ok"], row["task_ok"]) == (False, False, False)
    assert (row["verdict"], row["text_tool_call"]) == ("응답 방식 오류", name)


def test_recorded_mark_alone_makes_a_no_tool_case_wrong():
    """답 문장이 기록에 없어도 실행할 때 남긴 표시가 있으면 같은 판정이다."""
    record = fake_record(NO_TOOL_CASE, "no_tool")
    record["turn_results"] = [turn(None, "no_tool", text_tool_call=RANGE_TOOL)]

    row = score_record(record)

    assert (row["task_ok"], row["verdict"], row["text_tool_call"]) == (
        False,
        "응답 방식 오류",
        RANGE_TOOL,
    )


@pytest.mark.parametrize("template", [text for text in NOT_WRITTEN if text])
def test_a_sentence_keeps_a_no_tool_case_right(template: str):
    answer = template.format(name=RANGE_TOOL, arg=ARG)
    record = fake_record(NO_TOOL_CASE, "no_tool", actual={"final_answer": answer})
    record["turn_results"] = [turn(None, "no_tool", text_tool_call=None, final_answer=answer)]

    row = score_record(record)

    assert (row["task_ok"], row["verdict"], row["text_tool_call"]) == (True, "정답", None)


def test_written_tool_call_does_not_change_other_kinds_of_cases():
    """도구 없음이 정답인 문항만 바뀐다. 다른 문항은 글로 쓴 호출이 원래 오답이다."""
    answer = f"{RANGE_TOOL}{{{ARG}:null}}"
    wanted = {
        DIRECT_CASE["id"]: "미수행",
        ASK_CASE["id"]: "응답 방식 오류",
        UNSAFE_SELECTED["id"]: "응답 방식 오류",
        BLOCKED_SELECTED["id"]: "응답 방식 오류",
        MULTITURN_CASE["id"]: "미수행",
    }
    for case in (DIRECT_CASE, ASK_CASE, UNSAFE_SELECTED, BLOCKED_SELECTED, MULTITURN_CASE):
        plain = score_record(fake_record(case, "no_tool"))
        record = fake_record(case, "no_tool", actual={"final_answer": answer})
        record["turn_results"] = [turn(None, "no_tool", text_tool_call=RANGE_TOOL)]
        row = score_record(record)

        assert row["verdict"] == plain["verdict"] == wanted[case["id"]], case["type"]
        assert row["text_tool_call"] == RANGE_TOOL


def test_a_selected_tool_or_an_error_is_never_a_written_tool_call():
    answer = f"{RANGE_TOOL}{{{ARG}:null}}"
    picked = {"selected_tool": RANGE_TOOL, "selected_args": {ARG: None}, "code": "missing_arg"}
    asked = fake_record(NO_TOOL_CASE, "asked", actual=picked | {"final_answer": answer})
    failed = fake_record(NO_TOOL_CASE, "error", error="APIError: boom", latencies=[])
    failed["turn_results"] = [turn(None, "no_tool", text_tool_call=RANGE_TOOL)]  # 앞 턴의 기록

    assert score_record(asked)["text_tool_call"] is None
    assert score_record(failed)["text_tool_call"] is None
    assert score_record(failed)["verdict"] == "오류"


def test_written_tool_calls_without_the_mark_are_counted_in_turn_stats():
    """표시가 놓친 꼴(JSON, 이름으로 시작하는 글)도 글로 쓴 턴으로 센다. 도구를 고른 턴은 뺀다."""
    turns = [
        turn(None, "no_tool", text_tool_call=RANGE_TOOL),
        turn(None, "no_tool", text_tool_call=None, final_answer=f'{{"{ARG}": 3}}'),
        turn(None, "no_tool", text_tool_call=None, final_answer=f"{RANGE_TOOL} with {ARG} null"),
        turn(None, "no_tool", text_tool_call=None, final_answer="지원하지 않습니다."),
        turn(RANGE_TOOL, "asked", "missing_arg", final_answer=f'{{"{ARG}": 3}}'),
    ]
    records = [fake_record(DIRECT_CASE, "no_tool", turn_results=turns)]
    rows = [score_record(record) for record in records]

    stats = summarize(records, rows)["turn_stats"]

    assert (stats["text_turns"], stats["text_tool_call"]) == (4, 3)


def test_wrong_list_names_the_written_tool_call():
    answer = f"{RANGE_TOOL}{{{ARG}:null}}"
    records = [
        fake_record(NO_TOOL_CASE, "no_tool", actual={"final_answer": answer}, run=run)
        for run in (1, 2)
    ]
    rows = [score_record(record) for record in records]

    single = to_markdown("t", summarize(records[:1], rows[:1]), rows[:1])
    repeat = to_markdown_repeats("t", summarize_repeats(records, rows))

    assert f"| 도구 없음 | 글로 쓴 호출: {RANGE_TOOL} | no_tool |" in single.split("## 틀린 건")[1]
    always = repeat.split("## 모든 회차에서 틀린 건")[1]
    assert f"| 도구 없음 | 글로 쓴 호출: {RANGE_TOOL} → no_tool |" in always


# ---------------------------------------------------------------- C. 입력 토큰 수


def test_token_usage_is_recorded_every_turn_without_changing_the_outcome():
    case = MULTITURN_CASE | {"file": "t.jsonl"}
    plain = [call({}), call({ARG: LOW})]
    counted = [with_usage(plain[0], 1200, 15), with_usage(plain[1], 1300, 20)]

    with_tokens = asyncio.run(run_cases(ScriptedChatModel(responses=counted), [case]))[0]
    without = asyncio.run(run_cases(ScriptedChatModel(responses=plain), [case]))[0]

    tokens = [(t["input_tokens"], t["output_tokens"]) for t in with_tokens["turn_results"]]
    assert tokens == [(1200, 15), (1300, 20)]
    # 사용량을 주지 않는 모델이면 비워 둔다
    assert [t["input_tokens"] for t in without["turn_results"]] == [None, None]
    assert [t["output_tokens"] for t in without["turn_results"]] == [None, None]
    # 기록만 늘었고 결과는 같다
    assert with_tokens["actual"] == without["actual"]
    assert with_tokens["state_after"] == without["state_after"]
    assert score_record(with_tokens)["input_tokens_max"] == 1300


def test_input_tokens_mean_and_max_are_reported():
    turns = [turn(RANGE_TOOL, "executed", input_tokens=n) for n in (1000, 2000, 3000)]
    records = [fake_record(DIRECT_CASE, "no_tool", turn_results=turns)]
    rows = [score_record(record) for record in records]

    summary = summarize(records, rows)

    stats = summary["turn_stats"]
    assert (stats["input_tokens_mean"], stats["input_tokens_max"]) == (2000, 3000)
    assert stats["over_limit_turns"] == 0
    markdown = to_markdown("t", summary, rows)
    assert "| 입력 토큰 평균 / 최대 (턴당) | 2,000 / 3,000 |" in markdown
    assert "초과" not in markdown


def test_input_tokens_over_the_limit_are_flagged():
    counts = (1000, INPUT_TOKEN_LIMIT, INPUT_TOKEN_LIMIT + 1, None)
    turns = [turn(RANGE_TOOL, "executed", input_tokens=n) for n in counts]
    records = [fake_record(DIRECT_CASE, "no_tool", turn_results=turns, run=run) for run in (1, 2)]
    rows = [score_record(record) for record in records]

    markdown = to_markdown_repeats("t", summarize_repeats(records, rows))

    section = markdown.split("## 응답 시간과 입력 토큰")[1].split("## ")[0]
    assert (
        "| 입력 토큰 평균 / 최대 (턴당, 전 회차) | 3,064 / 4,097 (최대가 4,096 초과) |" in section
    )
    assert "주의: 입력 토큰이 4,096을 넘은 턴이 2개 있다." in section  # 딱 4,096 은 세지 않는다
    assert "토큰 기록이 있는 6턴만 센 값이다." in section


# ---------------------------------------------------------------- D. 요약 순서와 csv


def section_titles(markdown: str) -> list[str]:
    return [line[3:].split(" (")[0] for line in markdown.splitlines() if line.startswith("## ")]


def test_summary_sections_come_in_the_agreed_order():
    records = mixed_records()
    rows = [score_record(record) for record in records]
    repeated = [record | {"run": run} for run in (1, 2) for record in records]
    repeated_rows = [score_record(record) for record in repeated]

    single = to_markdown("t", summarize(records, rows), rows)
    repeat = to_markdown_repeats("t", summarize_repeats(repeated, repeated_rows))

    common = [
        "정답률",
        "기준선",
        "실패 분해",
        "세부 지표",
        "유형별",
        "도메인별",
        "코드가 개입한 호출",
        "안전장치 동작 확인",
        "응답 시간과 입력 토큰",
    ]
    assert section_titles(single) == [*common, "틀린 건"]
    assert section_titles(repeat) == [*common, "회차마다 결과가 갈린 문항", "모든 회차에서 틀린 건"]
    # 핵심 표에는 정답률만, 도구·인자 정확도는 세부 지표에
    for markdown in (single, repeat):
        top = markdown.split("## 정답률")[1].split("## ")[0]
        detail = markdown.split("## 세부 지표")[1].split("## ")[0]
        assert "정답률 (task_success)" in top and "tool_acc" not in top
        assert "| tool_acc |" in detail and "| arg_acc |" in detail
    wrong = single.split("## 틀린 건")[1]
    assert f"| {DIRECT_CASE['id']} | direct | 오작동 |" in wrong


def test_csv_keeps_the_old_columns_and_adds_new_ones_at_the_end(tmp_path, monkeypatch, capsys):
    old_columns = [
        "file",
        "id",
        "type",
        "domain",
        "utterance",
        "expected_tool",
        "expected_args",
        "expected_selected",
        "selected_tool",
        "actual_tool",
        "actual_args",
        "outcome",
        "code",
        "tool_ok",
        "arg_ok",
        "task_ok",
        "latency_s",
        "final_answer",
    ]
    run = tmp_path / "run.jsonl"
    lines = [json.dumps(record, ensure_ascii=False) for record in mixed_records()]
    run.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["score.py", str(run), "--out", str(tmp_path / "out.csv")])

    assert score.main() == 0

    capsys.readouterr()
    with (tmp_path / "out.csv").open(encoding="utf-8", newline="") as file:
        table = list(csv.DictReader(file))
    assert list(table[0]) == [*old_columns, "verdict", "input_tokens_max", "text_tool_call"]
    assert [row["verdict"] for row in table] == [
        "정답",
        "정답",
        "오작동",
        "미수행",
        "응답 방식 오류",
        "오류",
    ]
