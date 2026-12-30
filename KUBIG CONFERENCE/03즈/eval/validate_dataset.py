"""평가셋이 온톨로지와 맞는지 검사한다.

    python eval/validate_dataset.py eval/data/*.jsonl

오류 (하나라도 있으면 실패)
  - type 이 정해진 7가지가 아님
  - 없는 도구, 없는 인자, enum 밖 값, 범위 밖 값, 인자 타입 불일치
  - id 중복 (같은 파일 안, 파일 사이 모두)
  - state 의 키가 initial_state.json 에 없음, state 값의 타입이 초기값과 다름
  - type 과 expected 불일치: missing_arg 인데 되묻기가 아님 /
    no_tool·unsafe·blocked 인데 tool 이 null 이 아님
  - unsafe·blocked 인데 expected.selected_tool(모델이 골라야 하는 도구)이 없거나 없는 도구
  - expected.state(마지막 턴 뒤에 확인할 상태)의 키·타입이 초기 상태와 안 맞음
  - utt 와 turns 가 둘 다 없음

경고 (통과. 목록만 출력해 평가셋 담당이 확인한다)
  - 실행이 정답인데 필수 인자가 expected.args 에 없음 (어떤 값이 와도 통과하게 된다)
  - 되묻기가 정답인데 type 이 missing_arg 가 아님
  - 기능 사전(vehicle.yaml)의 예시 문장(ko)과 같은 발화
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "ontology" / "generated" / "tools.json"
INITIAL_STATE = ROOT / "ontology" / "generated" / "initial_state.json"
ONTOLOGY = ROOT / "ontology" / "vehicle.yaml"
TYPES = {"direct", "indirect", "missing_arg", "multiturn", "unsafe", "blocked", "no_tool"}
NO_EXECUTION_TYPES = {"no_tool", "unsafe", "blocked"}  # 정답이 {"tool": null} 이어야 하는 유형
SELECTED_TOOL_TYPES = {"unsafe", "blocked"}  # 모델이 골라야 하는 도구를 정답에 적는 유형
JSON_TYPES = {"integer": (int,), "number": (int, float), "string": (str,), "boolean": (bool,)}


def load_tools() -> dict[str, dict]:
    with TOOLS.open(encoding="utf-8") as f:
        return {t["name"]: t for t in json.load(f)}


def load_initial_state() -> dict[str, object]:
    with INITIAL_STATE.open(encoding="utf-8") as f:
        return json.load(f)


def normalize(text: str) -> str:
    """발화 비교용. 공백과 문장부호를 지운다."""
    return re.sub(r"[\s.,?!~]", "", text)


def load_examples() -> dict[str, str]:
    """기능 사전의 예시 문장. {정규화한 문장: 도구 이름}"""
    with ONTOLOGY.open(encoding="utf-8") as f:
        functions = yaml.safe_load(f)["functions"]
    return {normalize(sentence): fn["id"] for fn in functions for sentence in fn.get("ko", [])}


def _same_kind(value: object, reference: object) -> bool:
    """state 값이 초기값과 같은 종류인지. 초기값이 null 인 키는 숫자나 null 을 받는다."""
    is_number = isinstance(value, int | float) and not isinstance(value, bool)
    if reference is None:
        return value is None or is_number
    if isinstance(reference, bool):
        return isinstance(value, bool)
    if isinstance(reference, int | float):
        return is_number
    return isinstance(value, type(reference))


def _check_args(tool: dict, args: dict) -> list[str]:
    errs = []
    props = tool["parameters"]["properties"]
    for k, v in args.items():
        if k not in props:
            errs.append(f"unknown arg {k!r} for {tool['name']}")
            continue
        p = props[k]
        if "enum" in p:
            if v not in p["enum"]:
                errs.append(f"{k}={v!r} not in {p['enum']}")
            continue
        kind = p["type"]
        if isinstance(v, bool) != (kind == "boolean") or not isinstance(v, JSON_TYPES[kind]):
            errs.append(f"{k}={v!r} must be {kind}")
            continue
        if "minimum" in p and v < p["minimum"] or "maximum" in p and v > p["maximum"]:
            errs.append(f"{k}={v} out of range")
    return errs


def check_case(
    case: dict,
    tools: dict[str, dict],
    initial_state: dict[str, object] | None = None,
    examples: dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """한 건을 검사한다. (오류 목록, 경고 목록). id 중복은 파일을 넘나들어서 main 이 본다."""
    errs, warns = [], []
    kind = case.get("type")
    if kind not in TYPES:
        errs.append(f"type must be one of {sorted(TYPES)}")
    exp = case.get("expected") or {}
    asks = bool(exp.get("ask"))
    tool_name = exp.get("tool")

    if kind == "missing_arg" and not asks:
        errs.append("type is missing_arg but expected is not {'ask': true}")
    if kind in NO_EXECUTION_TYPES and (asks or tool_name is not None):
        errs.append(f"type is {kind} but expected is not {{'tool': null}}")
    if asks and kind in TYPES and kind != "missing_arg":
        warns.append(f"expected is ask but type is {kind}, not missing_arg")

    if not (case.get("turns") or case.get("utt")):
        errs.append("no utterance: neither utt nor turns")
    if kind in SELECTED_TOOL_TYPES:
        selected = exp.get("selected_tool")
        if not selected:
            errs.append(f"type is {kind} but expected.selected_tool is missing")
        elif selected not in tools:
            errs.append(f"unknown selected_tool {selected!r}")

    if initial_state is not None:
        for name, values in (("state", case.get("state")), ("expected.state", exp.get("state"))):
            for key, value in (values or {}).items():
                if key not in initial_state:
                    errs.append(f"{name} key {key!r} is not in initial_state.json")
                elif not _same_kind(value, initial_state[key]):
                    initial = initial_state[key]
                    errs.append(f"{name} {key}={value!r} does not match initial {initial!r}")

    if examples:
        for utterance in case.get("turns") or [case.get("utt") or ""]:
            if normalize(utterance) in examples:
                tool = examples[normalize(utterance)]
                warns.append(f"utterance {utterance!r} equals an ontology example of {tool}")

    if asks or tool_name is None:
        return errs, warns
    tool = tools.get(tool_name)
    if tool is None:
        return [*errs, f"unknown tool {tool_name!r}"], warns
    args = exp.get("args") or {}
    errs += _check_args(tool, args)
    missing = [name for name in tool["parameters"]["required"] if name not in args]
    if missing:
        warns.append(f"expected.args has no required {missing} for {tool_name}; any value passes")
    return errs, warns


def validate(paths: list[str]) -> tuple[list[str], list[str]]:
    """여러 파일을 검사한다. (오류 줄 목록, 경고 줄 목록). id 는 파일을 넘나들어 유일해야 한다."""
    tools, initial_state, examples = load_tools(), load_initial_state(), load_examples()
    errors, warnings = [], []
    seen: dict[str, str] = {}  # id → 처음 나온 위치
    for path in paths:
        for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            case = json.loads(line)
            where = f"{path}:{lineno} [{case['id']}]"
            errs, warns = check_case(case, tools, initial_state, examples)
            if case["id"] in seen:
                errs.append(f"duplicate id (first at {seen[case['id']]})")
            else:
                seen[case["id"]] = f"{path}:{lineno}"
            errors += [f"{where} {e}" for e in errs]
            warnings += [f"{where} {w}" for w in warns]
    return errors, warnings


def main(paths: list[str]) -> int:
    errors, warnings = validate(paths)
    for line in errors:
        print(line)
    if warnings:
        print(f"warnings ({len(warnings)}, not failing):")
        for line in warnings:
            print(f"  {line}")
    print(f"{len(errors)} problems" if errors else "ok")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
