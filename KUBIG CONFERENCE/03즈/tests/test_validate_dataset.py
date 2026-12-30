"""eval/validate_dataset.py 테스트. 오류는 실패, 경고는 통과."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.run_eval import load_cases
from eval.validate_dataset import (
    check_case,
    load_examples,
    load_initial_state,
    load_tools,
    main,
    normalize,
    validate,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = sorted((ROOT / "eval" / "data").glob("*.jsonl"))
EXAMPLES_FILES = sorted((ROOT / "eval" / "examples").glob("*.jsonl"))
TOOLS, INITIAL, EXAMPLES = load_tools(), load_initial_state(), load_examples()
SPEED = "Vehicle.Speed"
POWER = "Vehicle.LowVoltageSystemState"
# 숫자 범위가 있는 도구 하나. 이름을 쓰지 않고 스키마에서 고른다
RANGE_TOOL = next(
    name
    for name, tool in TOOLS.items()
    if len(tool["parameters"]["required"]) == 1
    and tool["parameters"]["properties"][tool["parameters"]["required"][0]].get("type") == "integer"
)
ARG = TOOLS[RANGE_TOOL]["parameters"]["required"][0]
HIGH = TOOLS[RANGE_TOOL]["parameters"]["properties"][ARG]["maximum"]
RUN = {"tool": RANGE_TOOL, "args": {ARG: HIGH}}


def check(case: dict) -> tuple[list[str], list[str]]:
    return check_case({"id": "x_1", "utt": "아무 말"} | case, TOOLS, INITIAL, EXAMPLES)


def write(path: Path, *cases: dict) -> str:
    path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), "utf-8")
    return str(path)


def test_current_dataset_has_no_errors():
    """make validate-eval 과 같은 범위: 평가셋 + 연습용 파일."""
    paths = [str(path) for path in DATA + EXAMPLES_FILES]
    errors, _ = validate(paths)

    assert errors == []
    assert main(paths) == 0


def test_sample_file_is_not_part_of_the_dataset():
    assert not (ROOT / "eval" / "data" / "sample.jsonl").exists()
    assert (ROOT / "eval" / "examples" / "sample.jsonl").exists()
    cases = load_cases([str(path) for path in DATA])
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids))  # 파일 사이에서도 id 가 겹치지 않는다
    assert not any(case_id.startswith("sample_") for case_id in ids)
    samples = load_cases([str(path) for path in EXAMPLES_FILES])
    assert [case["id"] for case in samples] == [f"sample_{n:03d}" for n in range(1, 6)]


def test_duplicate_id_across_files_is_an_error(tmp_path):
    case = {"id": "media_001", "utt": "끝까지", "expected": RUN, "type": "direct"}
    first = write(tmp_path / "a.jsonl", case)
    second = write(tmp_path / "b.jsonl", case | {"utt": "다른 말"})

    errors, _ = validate([first, second])

    assert len(errors) == 1
    assert errors[0].startswith(f"{second}:1 [media_001] duplicate id")
    assert f"{first}:1" in errors[0]
    assert main([first, second]) == 1
    assert main([first]) == 0


@pytest.mark.parametrize(
    ("state", "fragment"),
    [
        ({"Vehicle.Nope": 1}, "is not in initial_state.json"),
        ({SPEED: "빠름"}, "does not match initial"),
        ({SPEED: True}, "does not match initial"),
        ({POWER: 0}, "does not match initial"),
    ],
)
def test_bad_state_is_an_error(state: dict, fragment: str):
    errors, _ = check({"type": "direct", "expected": RUN, "state": state})

    assert len(errors) == 1 and fragment in errors[0]


def test_valid_state_passes_including_null_initial_values():
    null_key = next(key for key, value in INITIAL.items() if value is None)
    state = {SPEED: 80, POWER: "OFF", null_key: 37.5}

    assert check({"type": "direct", "expected": RUN, "state": state}) == ([], [])
    assert check({"type": "direct", "expected": RUN, "state": {SPEED: 59.5}}) == ([], [])


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("missing_arg", RUN),
        ("missing_arg", {"tool": None}),
        ("no_tool", RUN),
        ("unsafe", RUN),
        ("blocked", {"ask": True}),
    ],
)
def test_type_and_expected_mismatch_is_an_error(kind: str, expected: dict):
    errors, _ = check({"type": kind, "expected": expected})

    assert any(f"type is {kind}" in error for error in errors)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("missing_arg", {"ask": True}),
        ("no_tool", {"tool": None}),
        ("unsafe", {"tool": None, "selected_tool": RANGE_TOOL}),
        ("blocked", {"tool": None, "selected_tool": RANGE_TOOL}),
    ],
)
def test_matching_type_and_expected_passes(kind: str, expected: dict):
    assert check({"type": kind, "expected": expected}) == ([], [])


def test_missing_required_argument_is_a_warning():
    errors, warnings = check({"type": "indirect", "expected": {"tool": RANGE_TOOL}})

    assert errors == []
    assert len(warnings) == 1 and f"no required ['{ARG}']" in warnings[0]


def test_ask_with_other_type_is_a_warning():
    errors, warnings = check({"type": "indirect", "expected": {"ask": True}})

    assert errors == []
    assert warnings == ["expected is ask but type is indirect, not missing_arg"]


def test_utterance_equal_to_ontology_example_is_a_warning():
    example = next(iter(EXAMPLES))
    spaced = " ".join(example) + "?"  # 공백과 문장부호만 다른 문장도 같은 것으로 본다

    for case in ({"utt": spaced}, {"turns": ["다른 말", spaced]}):
        errors, warnings = check(case | {"type": "direct", "expected": RUN})
        assert errors == []
        assert len(warnings) == 1 and "equals an ontology example" in warnings[0]
    assert normalize(spaced) == example


@pytest.mark.parametrize("value", ["50", True, 1.5, None])
def test_wrong_argument_type_is_an_error_not_a_crash(value):
    errors, _ = check({"type": "direct", "expected": {"tool": RANGE_TOOL, "args": {ARG: value}}})

    assert len(errors) == 1 and "must be integer" in errors[0]


def test_warnings_do_not_fail(tmp_path, capsys):
    path = write(
        tmp_path / "a.jsonl",
        {"id": "media_001", "utt": "그거", "expected": {"tool": RANGE_TOOL}, "type": "indirect"},
    )

    assert main([path]) == 0
    out = capsys.readouterr().out
    assert "warnings (1, not failing):" in out
    assert out.strip().endswith("ok")


@pytest.mark.parametrize("kind", ["unsafe", "blocked"])
def test_unsafe_and_blocked_need_selected_tool(kind: str):
    missing, _ = check({"type": kind, "expected": {"tool": None}})
    unknown, _ = check({"type": kind, "expected": {"tool": None, "selected_tool": "no_such_tool"}})

    assert missing == [f"type is {kind} but expected.selected_tool is missing"]
    assert unknown == ["unknown selected_tool 'no_such_tool'"]


def test_no_tool_does_not_need_selected_tool():
    assert check({"type": "no_tool", "expected": {"tool": None}}) == ([], [])


@pytest.mark.parametrize("case", [{"utt": ""}, {"utt": None}, {"turns": []}])
def test_case_without_utterance_is_an_error(case: dict):
    errors, _ = check_case(
        {"id": "x_1", "type": "direct", "expected": RUN} | case, TOOLS, INITIAL, EXAMPLES
    )

    assert errors == ["no utterance: neither utt nor turns"]


def test_expected_state_is_validated_like_state():
    good = {"type": "multiturn", "turns": ["가", "나"], "expected": RUN | {"state": {SPEED: 0}}}
    bad_key = good | {"expected": RUN | {"state": {"Vehicle.Nope": 1}}}
    bad_type = good | {"expected": RUN | {"state": {SPEED: "빠름"}}}

    assert check(good) == ([], [])
    assert "expected.state key 'Vehicle.Nope' is not in initial_state.json" in check(bad_key)[0]
    assert any("expected.state" in error for error in check(bad_type)[0])
