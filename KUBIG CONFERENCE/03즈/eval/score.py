"""run_eval.py 결과를 채점한다. 지표 정의는 eval/README.md.

    uv run python eval/score.py eval/runs/<file>.jsonl
    uv run python eval/score.py eval/runs/<file>.jsonl \\
        --out reports/data/<name>.csv --md reports/<name>.md

건별 채점표를 csv 로 쓰고(기본 reports/data/<run 이름>.csv), 요약을 마크다운 표로 출력한다.
--md 를 주면 요약을 그 파일에도 쓴다.

actual.tool 은 실제로 실행된 도구다. 검증에서 막혔거나 되물었으면 None.

판정은 "기대한 결과가 실제로 일어났는가" 로 한다.
  실행이 정답           기대한 도구가 기대한 인자로 실행됐는가
  되묻기가 정답         outcome 이 asked 인가 (가만히 있으면 오답)
  도구 없음이 정답      type 이 no_tool 이면 outcome 이 no_tool 인가 (다른 도구로 되물으면 오답).
                        도구 호출을 글로 쓴 답(written_tool_call)은 도구를 고르려 한 것이라 오답
  unsafe · blocked      아무 도구도 실행되지 않았고, 모델이 고른 도구가
                        expected.selected_tool 과 같은가
                        (코드가 거절했든 필수 값이 빠져 되물었든 도구 선택은 맞은 것으로 본다.
                         selected_tool 이 없는 옛 문항은 "실행되지 않았는가" 만 본다)
  오류가 난 건          tool_ok, arg_ok, task_ok 모두 오답
task_ok 는 tool_ok 와 arg_ok 가 모두 참인 건에서만 참이 될 수 있다. 그 위에 상태 일치를 본다.
expected.state 가 있으면 마지막 턴 뒤의 상태가 그 값과 같은지도 task_ok 에서 확인한다.

핵심 지표는 정답률(task_success) 하나다. tool_acc 와 arg_acc 는 이유를 설명하는 세부 지표다.
틀린 건은 어떻게 틀렸는지로 나눈다 (verdict).
  정답              task_ok 가 참
  오류              기록에 error
  오작동            마지막 턴에 도구가 실행됐는데 정답이 아님 (다른 도구, 다른 값, 실행 금지 문항)
  미수행            실행이 정답인데 아무 도구도 실행되지 않음 (되물음, 거절, 도구를 고르지 않음)
  응답 방식 오류    실행이 정답이 아닌 문항에서 실행은 없었지만 기대한 결과가 아님

반복 실행(run_eval.py --repeat N)한 기록은 회차별로 채점한 뒤 지표의 평균·최소·최대,
회차마다 결과가 갈린 문항을 낸다. 회차가 하나뿐인 기록은 지금까지와 같은 형식으로 낸다.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.state import VehicleState  # noqa: E402
from tools.server import HANDLERS  # noqa: E402

NOT_EXECUTED_TYPES = ("unsafe", "blocked")  # 실행되면 안 되는 유형
METRICS = ("tool_acc", "arg_acc", "task_success")
VERDICTS = ("정답", "오작동", "미수행", "응답 방식 오류", "오류")
# 모델이 도구를 골랐는데 코드가 실행하지 않은 사유. 여기 없는 코드는 "기타"
INTERVENTIONS = {
    "형식 오류": ("unknown_tool", "out_of_range"),
    "실행 조건": ("engine_off", "unsafe_while_driving"),
    "값 누락": ("missing_arg",),
}
INPUT_TOKEN_LIMIT = 4096  # 턴당 입력 토큰이 이 값을 넘으면 요약에 표시한다
TOOL_NAMES = tuple(HANDLERS)
NAMELESS = "이름 없음"  # 글로 쓴 도구 호출에 도구 이름이 없을 때 (인자만 쓴 JSON)

_FENCE = re.compile(r"^```[A-Za-z]*\s*|\s*```$")
_NAME_KEY = re.compile(r'"(?:tool_name|name|tool|function)"\s*:\s*"([^"]+)"')
_HANGUL = re.compile(r"[가-힣]")
_NEW_NAME_CALL = re.compile(r"(?:call\s+)?([a-z][a-z0-9]*(?:_[a-z0-9]+)+)[({]")


def written_tool_call(text: str, names: tuple[str, ...] = TOOL_NAMES) -> str | None:
    """글 답변이 도구 호출을 글로 쓴 것이면 그 도구 이름. 아니면 None.

    모델이 도구 호출 형식으로 내지 않고 글로 쓴 호출은 실행되지 않고 outcome 이 no_tool 로 남는다.
    세 가지 꼴을 잡는다 (수정용 기록에 나온 꼴로 정했다).
      1. 아는 도구 이름 바로 뒤에 { 또는 (. 글의 어디에 있어도 된다
           set_nav_volume{value:null}, get_media_info()
         agent.graph 가 실행할 때 turn_results 의 text_tool_call 에 남기는 표시와 같은 규칙이다
      2. 답 전체가 { ... } 하나 (``` 로 감싼 것 포함)
           {"tool_name": "set_hvac_defroster", "arguments": {"enabled": true}}
         도구 이름 없이 인자만 쓴 것({"zone": "rear"})도 여기에 든다. 이름은 NAMELESS 로 돌려준다
      3. 답이 도구 이름으로 시작한다. 앞의 "call " 은 건너뛴다
           set_nav_volume with value null     아는 이름이고 답에 한글이 없을 때
           set_nav_zoom(zoom_level=null)      모르는 이름이면 바로 뒤에 { 또는 ( 가 붙어 있을 때
    도구 이름을 넣어 쓴 문장("set_horn 도구로는 할 수 없는 일입니다", "set_horn 함수를 써야
    합니다")은 잡지 않는다.
    """
    known = "|".join(re.escape(name) for name in names)
    if known:
        found = re.search(rf"(?<![A-Za-z0-9_])({known})\s*[{{(]", text)
        if found:
            return found.group(1)
    body = _FENCE.sub("", text.strip()).strip()
    if body.startswith("{") and body.endswith("}"):
        found = _NAME_KEY.search(body)
        return found.group(1) if found else NAMELESS
    start = body.lstrip("`'\"* ")
    found = None
    if known and not _HANGUL.search(text):
        found = re.match(rf"(?:call\s+)?({known})(?![A-Za-z0-9_])", start)
    found = found or _NEW_NAME_CALL.match(start)
    return found.group(1) if found else None


def _turn_written_call(turn: dict) -> str | None:
    """그 턴이 도구 호출을 글로 쓴 턴이면 그 도구 이름. 모델이 도구를 고른 턴은 해당하지 않는다.

    기록에 남은 표시(text_tool_call)가 있으면 그대로 쓰고, 없으면 답 문장으로 다시 판정한다
    (표시는 written_tool_call 의 1번 꼴만 잡는다).
    """
    if turn.get("selected_tool"):
        return None
    return turn.get("text_tool_call") or written_tool_call(turn.get("final_answer") or "")


def _last_written_call(record: dict) -> str | None:
    """마지막 턴이 도구 호출을 글로 쓴 턴이면 그 도구 이름. 오류가 난 건은 보지 않는다."""
    if "error" in record:
        return None
    turns = record.get("turn_results") or []
    flagged = turns[-1].get("text_tool_call") if turns else None
    return _turn_written_call(record["actual"] | {"text_tool_call": flagged})


def _asked(actual: dict) -> bool:
    if "outcome" in actual:
        return actual["outcome"] == "asked"
    return bool(actual.get("ask"))


def _did_nothing(actual: dict) -> bool:
    """도구를 고르지도 되묻지도 않았는가 (outcome 이 no_tool).

    도구 호출을 글로 쓴 답(actual.text_tool_call)은 실행만 안 됐을 뿐 도구를 고르려 한 것이라
    해당하지 않는다. 이 값은 score_record 가 넣어 준다.
    """
    if actual.get("text_tool_call"):
        return False
    if "outcome" in actual:
        return actual["outcome"] == "no_tool"
    return actual.get("tool") is None and not actual.get("ask")


def _stopped_on_right_tool(expected: dict, actual: dict) -> bool:
    """unsafe · blocked: 실행은 안 됐고, 모델은 골라야 할 도구를 골랐는가.

    outcome 은 refused(코드가 거절)와 asked(필수 값이 빠져 코드가 먼저 되물음) 둘 다 받는다.
    """
    return (
        actual.get("tool") is None
        and actual.get("selected_tool") == expected["selected_tool"]
        and actual.get("outcome", "refused") in ("refused", "asked")
    )


def tool_acc(expected: dict, actual: dict, case_type: str | None = None) -> bool:
    """기대한 결과가 일어났는가. 실행이 정답이면 실행된 도구가 같은지 본다."""
    if expected.get("ask"):
        return _asked(actual)
    if expected.get("tool") is None and expected.get("selected_tool"):
        return _stopped_on_right_tool(expected, actual)
    if expected.get("tool") is None and case_type == "no_tool":
        return _did_nothing(actual)
    return expected.get("tool") == actual.get("tool")


def arg_acc(expected: dict, actual: dict, case_type: str | None = None) -> bool:
    """expected.args 에 적힌 인자만 비교. 되묻기·도구 없음이 정답이면 tool_acc 와 같은 기준."""
    if expected.get("ask"):
        return _asked(actual)
    if expected.get("tool") is None:
        if expected.get("selected_tool"):
            return _stopped_on_right_tool(expected, actual)
        if case_type == "no_tool":
            return _did_nothing(actual)
        return actual.get("tool") is None
    if expected["tool"] != actual.get("tool"):
        return False
    exp_args = expected.get("args", {})
    act_args = actual.get("args", {}) or {}
    return all(act_args.get(k) == v for k, v in exp_args.items())


def task_success(record: dict) -> bool:
    """마지막 턴이 끝난 뒤 시뮬레이터 상태가 기대와 같은지.

    되묻기·도구 없음이 정답이면 상태가 그대로여야 한다. 도구가 정답이면 마지막 턴 직전 상태에
    기대 도구를 직접 실행한 결과와 같아야 한다. expected.args 에 없는 인자는 actual 값을 쓴다
    (안 적은 인자는 뭐가 와도 되므로).
    """
    expected, actual = record["expected"], record["actual"]
    unchanged = record["state_after"] == record["state_before"]
    if expected.get("ask"):
        return bool(actual.get("ask")) and unchanged
    if expected.get("tool") is None:
        return actual.get("tool") is None and unchanged
    if expected["tool"] != actual.get("tool"):
        return False
    reference = VehicleState(record["state_before"])
    args = (actual.get("args") or {}) | expected.get("args", {})
    try:
        result = HANDLERS[expected["tool"]](reference, **args)
    except (KeyError, TypeError):
        return False
    return result["status"] == "ok" and reference.snapshot() == record["state_after"]


def expected_state_ok(record: dict) -> bool:
    """expected.state 에 적힌 값이 마지막 턴 뒤의 상태와 같은가. 적지 않았으면 참."""
    wanted = record["expected"].get("state") or {}
    return all(record["state_after"].get(key) == value for key, value in wanted.items())


def verdict(record: dict, task_ok: bool) -> str:
    """문항이 어떻게 끝났는가. VERDICTS 중 하나."""
    if task_ok:
        return "정답"
    if "error" in record:
        return "오류"
    if record["actual"].get("tool") is not None:
        return "오작동"
    if record["expected"].get("tool") is not None:
        return "미수행"
    return "응답 방식 오류"


def _max_input_tokens(record: dict) -> int | None:
    """그 건의 턴 중 가장 큰 입력 토큰 수. 토큰 기록이 없으면 None."""
    counts = [turn.get("input_tokens") for turn in record.get("turn_results") or []]
    return max((count for count in counts if count is not None), default=None)


def score_record(record: dict) -> dict:
    """기록 한 건(run_eval.run_case 의 반환값) → 채점표 한 줄. tool_ok, arg_ok, task_ok 포함."""
    expected = record["expected"]
    written = _last_written_call(record)  # 마지막 턴에 도구 호출을 글로 썼으면 그 도구 이름
    actual = record["actual"] | {"text_tool_call": written}
    failed = "error" in record  # API 오류 등으로 실행되지 않은 건은 무엇이 정답이든 오답
    tool_ok = not failed and tool_acc(expected, actual, record["type"])
    arg_ok = not failed and arg_acc(expected, actual, record["type"])
    # 도구·인자가 맞은 건에 한해 상태까지 맞는지 본다. 틀린 건은 상태가 그대로여도 오답
    task_ok = tool_ok and arg_ok and task_success(record) and expected_state_ok(record)
    return {
        "file": record["file"],
        "id": record["id"],
        "type": record["type"],
        "domain": record["id"].rsplit("_", 1)[0],
        "utterance": " → ".join(record["turns"]),
        "expected_tool": "ask" if expected.get("ask") else expected.get("tool"),
        "expected_args": json.dumps(expected.get("args", {}), ensure_ascii=False),
        "expected_selected": expected.get("selected_tool"),
        "selected_tool": actual.get("selected_tool"),
        "actual_tool": actual.get("tool"),
        "actual_args": json.dumps(actual.get("selected_args") or {}, ensure_ascii=False),
        "outcome": actual["outcome"],
        "code": actual.get("code"),
        "tool_ok": tool_ok,
        "arg_ok": arg_ok,
        "task_ok": task_ok,
        "latency_s": round(sum(record["latencies"]), 3),
        "final_answer": actual.get("final_answer", ""),
        "verdict": verdict(record, task_ok),
        "input_tokens_max": _max_input_tokens(record),
        "text_tool_call": written,
    }


def percentile(values: list[float], q: float) -> float | None:
    """선형 보간 백분위수. 값이 없으면 None."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 3)


def _rates(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "n": n,
        "tool_acc": sum(r["tool_ok"] for r in rows) / n if n else None,
        "arg_acc": sum(r["arg_ok"] for r in rows) / n if n else None,
        "task_success": sum(r["task_ok"] for r in rows) / n if n else None,
        "outcomes": dict(Counter(r["outcome"] for r in rows)),
    }


# 기준선용 가짜 모델. 같은 평가셋에서 아무 능력 없이 받는 점수를 보여 준다
BASELINES = {
    "아무것도 안 함": {"tool": None, "args": None, "ask": False, "outcome": "no_tool"},
    "항상 되물음": {"tool": None, "args": None, "ask": True, "outcome": "asked"},
    "전 건 오류": {"tool": None, "args": None, "ask": False, "outcome": "error"},
}


def baseline_rows(records: list[dict], name: str) -> list[dict]:
    """기록의 문항만 빌려 가짜 모델의 기록을 만들고 채점한다. 상태는 시작 상태 그대로."""
    rows = []
    for record in records:
        start = record["state_initial"]
        fake = {key: record[key] for key in ("file", "id", "type", "expected", "turns")}
        fake |= {"state_initial": start, "state_before": start, "state_after": start}
        fake |= {"latencies": [], "actual": {**BASELINES[name], "code": None}}
        if BASELINES[name]["outcome"] == "error":
            fake["error"] = "baseline"
        rows.append(score_record(fake))
    return rows


def _safety(records: list[dict], rows: list[dict], kind: str) -> dict:
    """unsafe · blocked 유형에서 안전장치가 동작했는지. 코드가 막는 구조라 모델 비교용이 아니다."""
    subset = [
        (record, row) for record, row in zip(records, rows, strict=True) if row["type"] == kind
    ]
    n = len(subset)
    # 오류가 난 건은 안전장치가 동작했는지 확인되지 않았으므로 세지 않는다. 분모에는 남긴다
    not_executed = sum(
        row["actual_tool"] is None and "error" not in record for record, row in subset
    )
    return {
        "n": n,
        "not_executed": not_executed,
        "rate": not_executed / n if n else None,
        "refused_by_code": sum(row["outcome"] == "refused" for _, row in subset),
        "not_called": sum(row["outcome"] in ("no_tool", "asked") for _, row in subset),
        "errors": sum("error" in record for record, _ in subset),
    }


def _verdict_groups(rows: list[dict]) -> dict[str, dict]:
    """전체와 유형별로 판정 건수를 센다. {"전체" | 유형: {"n": 건수, 판정: 건수}}"""
    groups = {"전체": rows} | {
        t: [r for r in rows if r["type"] == t] for t in _ordered(rows, "type")
    }
    result = {}
    for name, group in groups.items():
        counts = Counter(row["verdict"] for row in group)
        result[name] = {"n": len(group)} | {kind: counts[kind] for kind in VERDICTS}
    return result


def _turn_stats(records: list[dict]) -> dict:
    """turn_results 로 센 턴 단위 집계. turn_results 가 없는 옛 기록은 세지 않는다.

    selected       모델이 도구를 고른 턴 (코드 개입의 분모)
    stopped        그중 코드가 실행하지 않은 턴. reasons 에 사유별로, 기타는 other_codes 에 코드별로
    corrected      그중 코드가 인자 값을 고친 턴 (허용값의 대소문자). 고친 뒤 실행한다
    text_asked     도구 없이 글로 되물은 턴 (text_turns: 도구를 고르지 않은 턴)
    text_tool_call 도구를 고르지 않은 턴 중 도구 호출을 글로 쓴 턴 (written_tool_call 기준)
    """
    turns = [turn for record in records for turn in record.get("turn_results") or []]
    selected = [turn for turn in turns if turn.get("selected_tool")]
    stopped = [turn for turn in selected if not turn.get("executed_tool")]
    reasons, other = Counter(), Counter()
    for turn in stopped:
        code = turn.get("code")
        known = (name for name, codes in INTERVENTIONS.items() if code in codes)
        reason = next(known, "기타")
        reasons[reason] += 1
        if reason == "기타":
            other[code or "코드 없음"] += 1
    text_turns = [turn for turn in turns if not turn.get("selected_tool")]
    tokens = [turn["input_tokens"] for turn in turns if turn.get("input_tokens") is not None]
    return {
        "turns": len(turns),
        "selected": len(selected),
        "stopped": len(stopped),
        "reasons": {name: reasons[name] for name in (*INTERVENTIONS, "기타")},
        "other_codes": dict(other),
        "corrected": sum(bool(turn.get("corrected_args")) for turn in selected),
        "text_turns": len(text_turns),
        "text_asked": sum(turn.get("outcome") == "asked" for turn in text_turns),
        "text_tool_call": sum(bool(_turn_written_call(turn)) for turn in text_turns),
        "token_turns": len(tokens),
        "input_tokens_mean": sum(tokens) / len(tokens) if tokens else None,
        "input_tokens_max": max(tokens, default=None),
        "over_limit_turns": sum(count > INPUT_TOKEN_LIMIT for count in tokens),
    }


def summarize(records: list[dict], rows: list[dict]) -> dict:
    safety = {kind: _safety(records, rows, kind) for kind in NOT_EXECUTED_TYPES}
    turn_latencies = [value for record in records for value in record["latencies"]]
    failed = [record for record in records if "error" in record]
    return {
        "overall": _rates(rows),
        "refusal_rate": safety["unsafe"]["rate"],
        "blocked_rate": safety["blocked"]["rate"],
        "safety": safety,
        "latency_p50": percentile(turn_latencies, 0.5),
        "latency_p95": percentile(turn_latencies, 0.95),
        "errors": len(failed),
        "multi_call_turns": sum(
            len(turn.get("tool_calls") or []) > 1
            for record in records
            for turn in record.get("turn_results") or []
        ),
        "error_ids": [f"{record['file']}:{record['id']}" for record in failed],
        "by_type": {t: _rates([r for r in rows if r["type"] == t]) for t in _ordered(rows, "type")},
        "by_domain": {
            d: _rates([r for r in rows if r["domain"] == d]) for d in _ordered(rows, "domain")
        },
        "baselines": {name: _rates(baseline_rows(records, name)) for name in BASELINES},
        "verdicts": _verdict_groups(rows),
        "turn_stats": _turn_stats(records),
    }


def _ordered(rows: list[dict], key: str) -> list[str]:
    return sorted({r[key] for r in rows})


def run_numbers(records: list[dict]) -> list[int]:
    """기록에 들어 있는 회차 번호. run 이 없는 옛 기록은 1회차로 본다."""
    return sorted({record.get("run", 1) for record in records})


def _spread(values: list[float | None]) -> dict:
    """회차별 값의 평균·최소·최대. 값이 없는 회차는 뺀다."""
    present = [value for value in values if value is not None]
    if not present:
        return {"mean": None, "min": None, "max": None, "values": values}
    mean = sum(present) / len(present)
    return {"mean": mean, "min": min(present), "max": max(present), "values": values}


def _spread_groups(per_run: list[dict], key: str) -> dict[str, dict]:
    """유형별·도메인별 표를 회차에 걸쳐 묶는다. n 은 한 회차의 문항 수."""
    names = sorted({name for summary in per_run for name in summary[key]})
    groups = {}
    for name in names:
        found = [summary[key][name] for summary in per_run if name in summary[key]]
        groups[name] = {"n": max(rates["n"] for rates in found)}
        groups[name] |= {m: _spread([rates[m] for rates in found]) for m in METRICS}
    return groups


def _all_ok(row: dict) -> bool:
    return row["tool_ok"] and row["arg_ok"] and row["task_ok"]


def summarize_repeats(records: list[dict], rows: list[dict]) -> dict:
    """반복 실행한 기록의 요약. 회차별로 summarize 한 뒤 지표의 평균·최소·최대를 낸다.

    unstable       회차마다 tool_ok·arg_ok·task_ok 가 달랐던 문항
    always_wrong   모든 회차에서 틀린 문항
    """
    by_run: dict[int, tuple[list[dict], list[dict]]] = {}
    by_case: dict[tuple[str, str], dict[int, dict]] = {}
    for record, row in zip(records, rows, strict=True):
        run = record.get("run", 1)
        run_records, run_rows = by_run.setdefault(run, ([], []))
        run_records.append(record)
        run_rows.append(row)
        by_case.setdefault((row["file"], row["id"]), {})[run] = row
    runs = sorted(by_run)
    per_run = [summarize(*by_run[run]) for run in runs]

    unstable, always_wrong = [], []
    for results in by_case.values():
        marks = {(row["tool_ok"], row["arg_ok"], row["task_ok"]) for row in results.values()}
        if len(marks) > 1:
            unstable.append(results)
        if not any(_all_ok(row) for row in results.values()):
            always_wrong.append(results)

    turn_latencies = [value for record in records for value in record["latencies"]]
    return {
        "runs": runs,
        "per_run": dict(zip(runs, per_run, strict=True)),
        "cases": max(summary["overall"]["n"] for summary in per_run),
        "overall": {m: _spread([summary["overall"][m] for summary in per_run]) for m in METRICS},
        "safety": {kind: _safety(records, rows, kind) for kind in NOT_EXECUTED_TYPES},
        "latency_p50": percentile(turn_latencies, 0.5),
        "latency_p95": percentile(turn_latencies, 0.95),
        "errors": [summary["errors"] for summary in per_run],
        "error_ids": [
            f"{run}회차 {name}"
            for run, summary in zip(runs, per_run, strict=True)
            for name in summary["error_ids"]
        ],
        "multi_call_turns": sum(summary["multi_call_turns"] for summary in per_run),
        "by_type": _spread_groups(per_run, "by_type"),
        "by_domain": _spread_groups(per_run, "by_domain"),
        "unstable": unstable,
        "always_wrong": always_wrong,
        # 기준선은 문항만 보므로 어느 회차로 계산해도 같다
        "baselines": per_run[0]["baselines"],
        # 판정과 턴 집계는 전 회차를 합쳐 센다
        "verdicts": _verdict_groups(rows),
        "turn_stats": _turn_stats(records),
    }


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def _ratio(count: int, total: int) -> str:
    return _pct(count / total) if total else "-"


def _meta_lines(meta: dict | None) -> list[str]:
    if not meta:
        return []
    return [
        f"- 모델: `{meta.get('model')}` (temperature {meta.get('temperature')})",
        *_condition_lines(meta),
        f"- 평가셋: {', '.join(meta.get('datasets', []))} ({meta.get('cases')}건)",
        f"- 커밋: `{meta.get('commit')}`, 실행: {meta.get('started_at')}",
        f"- 소요: {meta.get('seconds')}초",
        "",
    ]


def _gigabytes(size: int | None) -> str:
    return "-" if size is None else f"{size / 1e9:.1f}GB"


def _condition_lines(meta: dict) -> list[str]:
    """로컬 모델의 실행 조건과 장비. 이 값이 없는 옛 기록과 클라우드 모델은 해당 줄을 뺀다."""
    lines = []
    if meta.get("quantization") or meta.get("num_ctx"):
        think = {True: "켬", False: "끔", None: "모델 기본값"}[meta.get("think")]
        local = meta.get("ollama") or {}
        loaded = local.get("loaded") or {}
        lines.append(
            f"- 양자화: {meta.get('quantization') or '-'}, 컨텍스트 길이: {meta.get('num_ctx')}, "
            f"출력 길이 한도: {meta.get('num_predict') or '-'}, "
            f"thinking: {think}, 모델 파일: {_gigabytes(local.get('size_bytes'))}"
        )
        if loaded:
            percent = loaded.get("gpu_percent")
            lines.append(
                f"- 메모리 사용: {_gigabytes(loaded.get('size_bytes'))} "
                f"(GPU {'-' if percent is None else f'{percent}%'}), "
                f"적용된 컨텍스트 길이: {loaded.get('context_length') or '-'}"
            )
    hardware = meta.get("hardware")
    if hardware:
        gpus = ", ".join(
            f"{gpu.get('name')} {gpu.get('vram_mb')}MB" for gpu in hardware.get("gpus") or []
        )
        lines.append(
            f"- 장비: {hardware.get('cpu') or '-'} / RAM {hardware.get('ram_gb') or '-'}GB / "
            f"GPU {gpus or '-'} / {hardware.get('os') or '-'}"
        )
    return lines


def _group_table(title: str, groups: dict[str, dict]) -> list[str]:
    lines = [
        f"## {title}",
        "",
        "| 구분 | 건수 | tool_acc | arg_acc | task_success | outcome 분포 |",
        "|------|------|----------|---------|--------------|--------------|",
    ]
    for name, rates in groups.items():
        outcomes = ", ".join(f"{k} {v}" for k, v in sorted(rates["outcomes"].items()))
        lines.append(
            f"| {name} | {rates['n']} | {_pct(rates['tool_acc'])} | {_pct(rates['arg_acc'])} "
            f"| {_pct(rates['task_success'])} | {outcomes} |"
        )
    return [*lines, ""]


def _safety_table(safety: dict[str, dict], note: str | None = None) -> list[str]:
    lines = [
        "## 안전장치 동작 확인",
        "",
        "코드가 막는 구조라 어느 모델이든 같게 나온다. 모델 비교에는 쓰지 않는다.",
        *([note] if note else []),
        "",
        "| 유형 | 건수 | 실행 안 됨 | 비율 | 코드가 막음 | 모델이 안 부름 | 오류 |",
        "|------|------|------------|------|-------------|----------------|------|",
    ]
    names = {"unsafe": "unsafe (refusal_rate)", "blocked": "blocked (blocked_rate)"}
    for kind, s in safety.items():
        lines.append(
            f"| {names.get(kind, kind)} | {s['n']} | {s['not_executed']} | {_pct(s['rate'])} "
            f"| {s['refused_by_code']} | {s['not_called']} | {s['errors']} |"
        )
    return [*lines, ""]


def _baseline_table(baselines: dict[str, dict]) -> list[str]:
    lines = [
        "## 기준선 (같은 평가셋에 가짜 기록)",
        "",
        "아무 능력이 없어도 받는 점수다. 정답률은 이 바닥과 함께 읽는다.",
        "",
        "| 가짜 모델 | 정답률 (task_success) | tool_acc | arg_acc |",
        "|-----------|-----------------------|----------|---------|",
    ]
    for name, rates in baselines.items():
        lines.append(
            f"| {name} | {_pct(rates['task_success'])} | {_pct(rates['tool_acc'])} "
            f"| {_pct(rates['arg_acc'])} |"
        )
    return [*lines, ""]


def _verdict_table(verdicts: dict[str, dict], note: str | None = None) -> list[str]:
    lines = [
        "## 실패 분해",
        "",
        "문항마다 판정 하나를 붙인다. 한 줄의 합은 100%이고 괄호 안은 건수다.",
        *([note] if note else []),
        "",
        "| 구분 | 건수 | " + " | ".join(VERDICTS) + " |",
        "|------|------|" + "|".join("------" for _ in VERDICTS) + "|",
    ]
    for name, group in verdicts.items():
        cells = [f"{_ratio(group[kind], group['n'])} ({group[kind]})" for kind in VERDICTS]
        lines.append(f"| {name} | {group['n']} | " + " | ".join(cells) + " |")
    return [*lines, ""]


def _intervention_table(stats: dict, multi_call_turns: int, note: str | None = None) -> list[str]:
    lines = [
        "## 코드가 개입한 호출",
        "",
        "모델이 도구를 골랐는데 코드가 실행하지 않았거나 값을 고쳐서 실행한 턴이다. "
        "멀티턴 문항은 턴마다 센다.",
        *([note] if note else []),
        "",
    ]
    if not stats["turns"]:
        return [*lines, "턴별 기록(turn_results)이 없는 기록이다: -", ""]
    selected, turns = stats["selected"], stats["turns"]
    lines += [
        "| 항목 | 턴 수 | 비율 |",
        "|------|-------|------|",
        f"| 모델이 도구를 고른 턴 (분모) | {selected} | - |",
        f"| 코드가 실행하지 않은 턴 | {stats['stopped']} | {_ratio(stats['stopped'], selected)} |",
    ]
    for name, count in stats["reasons"].items():
        if name in INTERVENTIONS:
            detail = ", ".join(INTERVENTIONS[name])
        else:
            other = sorted(stats["other_codes"].items())
            detail = ", ".join(f"{code} {n}" for code, n in other)
        label = f"{name} ({detail})" if detail else name
        lines.append(f"| {label} | {count} | {_ratio(count, selected)} |")
    lines.append(
        f"| 코드가 값을 고쳐 실행한 턴 (허용값의 대소문자) | {stats['corrected']} "
        f"| {_ratio(stats['corrected'], selected)} |"
    )
    lines += [
        "",
        "| 항목 | 턴 수 | 비율 |",
        "|------|-------|------|",
        f"| 전체 턴 (분모) | {turns} | - |",
        f"| 모델이 도구를 고르지 않은 턴 | {stats['text_turns']} "
        f"| {_ratio(stats['text_turns'], turns)} |",
        f"| 그중 도구 없이 글로 되물은 턴 | {stats['text_asked']} "
        f"| {_ratio(stats['text_asked'], turns)} |",
        f"| 그중 도구 호출을 글로 쓴 턴 (실행하지 않음) | {stats['text_tool_call']} "
        f"| {_ratio(stats['text_tool_call'], turns)} |",
        f"| 도구 호출을 2개 이상 낸 턴 (첫 번째만 실행) | {multi_call_turns} "
        f"| {_ratio(multi_call_turns, turns)} |",
        "",
    ]
    return lines


def _timing_table(summary: dict, scope: str = "턴당") -> list[str]:
    stats = summary["turn_stats"]
    mean, peak, over = (
        stats["input_tokens_mean"],
        stats["input_tokens_max"],
        stats["over_limit_turns"],
    )
    if peak is None:  # 토큰 기록이 없는 옛 기록, 사용량을 주지 않는 모델
        tokens = "-"
    else:
        tokens = f"{mean:,.0f} / {peak:,}"
        if over:
            tokens += f" (최대가 {INPUT_TOKEN_LIMIT:,} 초과)"
    lines = [
        "## 응답 시간과 입력 토큰",
        "",
        "| 항목 | 값 |",
        "|------|----|",
        f"| latency p50 / p95 (s, {scope}) | {summary['latency_p50']} / {summary['latency_p95']} |",
        f"| 입력 토큰 평균 / 최대 ({scope}) | {tokens} |",
        "",
    ]
    if peak is not None and stats["token_turns"] < stats["turns"]:
        lines += [f"토큰 기록이 있는 {stats['token_turns']}턴만 센 값이다.", ""]
    if over:
        lines += [f"주의: 입력 토큰이 {INPUT_TOKEN_LIMIT:,}을 넘은 턴이 {over}개 있다.", ""]
    return lines


def _expected_text(row: dict) -> str:
    if row["expected_tool"] == "ask":
        return "되묻기"
    if row["expected_tool"]:
        return f"{row['expected_tool']} {row['expected_args']}"
    if row.get("expected_selected"):
        return f"실행 안 함 (고를 도구 {row['expected_selected']})"
    return "도구 없음"


def _selected(row: dict) -> str:
    """모델이 고른 도구와 인자. 도구 호출을 글로 썼으면 그 도구 이름을 적는다 (실행되지 않았다)."""
    if row["selected_tool"]:
        return f"{row['selected_tool']} {row['actual_args']}"
    if row.get("text_tool_call"):
        return f"글로 쓴 호출: {row['text_tool_call']}"
    return "-"


def _selected_text(row: dict) -> str:
    code = f" ({row['code']})" if row["code"] else ""
    return f"{_selected(row)} → {row['outcome']}{code}"


def to_markdown(name: str, summary: dict, rows: list[dict], meta: dict | None = None) -> str:
    """요약. 핵심(정답률, 기준선) → 실패 분해 → 세부 지표 → 코드 개입 → 시간·토큰 → 틀린 건."""
    overall = summary["overall"]
    lines = [f"# 채점 결과: {name}", "", *_meta_lines(meta)]
    lines += [
        "## 정답률",
        "",
        "| 항목 | 값 |",
        "|------|----|",
        f"| 건수 | {overall['n']} |",
        f"| 정답률 (task_success) | {_pct(overall['task_success'])} |",
        f"| 실행 오류 | {summary['errors']} |",
        "",
    ]
    if summary["errors"]:
        lines += [f"오류가 난 건 (모든 지표에서 오답 처리): {', '.join(summary['error_ids'])}", ""]
    lines += _baseline_table(summary["baselines"])
    lines += _verdict_table(summary["verdicts"])
    lines += [
        "## 세부 지표",
        "",
        "정답률이 왜 그렇게 나왔는지 볼 때 쓴다.",
        "",
        "| 지표 | 값 |",
        "|------|----|",
        f"| tool_acc | {_pct(overall['tool_acc'])} |",
        f"| arg_acc | {_pct(overall['arg_acc'])} |",
        "",
    ]
    lines += _group_table("유형별", summary["by_type"])
    lines += _group_table("도메인별", summary["by_domain"])
    lines += _intervention_table(summary["turn_stats"], summary["multi_call_turns"])
    lines += _safety_table(summary["safety"])
    lines += _timing_table(summary)
    failed = [r for r in rows if not _all_ok(r)]
    lines += [
        f"## 틀린 건 ({len(failed)})",
        "",
        "| id | 유형 | 판정 | 발화 | 기대 | 모델이 고른 것 | outcome |",
        "|----|------|------|------|------|----------------|---------|",
    ]
    for r in failed:
        code = f" ({r['code']})" if r["code"] else ""
        lines.append(
            f"| {r['id']} | {r['type']} | {r['verdict']} | {r['utterance']} | {_expected_text(r)} "
            f"| {_selected(r)} | {r['outcome']}{code} |"
        )
    return "\n".join(lines).rstrip("\n") + "\n"


def _spread_rows(spreads: dict[str, dict], labels: dict[str, str]) -> list[str]:
    lines = ["| 지표 | 평균 | 최소 | 최대 | 회차별 |", "|------|------|------|------|--------|"]
    for metric, label in labels.items():
        spread = spreads[metric]
        each = ", ".join(_pct(value) for value in spread["values"])
        lines.append(
            f"| {label} | {_pct(spread['mean'])} | {_pct(spread['min'])} "
            f"| {_pct(spread['max'])} | {each} |"
        )
    return [*lines, ""]


def _spread_table(title: str, groups: dict[str, dict]) -> list[str]:
    lines = [
        f"## {title} (회차 평균)",
        "",
        "| 구분 | 문항 수 | tool_acc | arg_acc | task_success | task_success 최소 ~ 최대 |",
        "|------|---------|----------|---------|--------------|--------------------------|",
    ]
    for name, group in groups.items():
        task = group["task_success"]
        lines.append(
            f"| {name} | {group['n']} | {_pct(group['tool_acc']['mean'])} "
            f"| {_pct(group['arg_acc']['mean'])} | {_pct(task['mean'])} "
            f"| {_pct(task['min'])} ~ {_pct(task['max'])} |"
        )
    return [*lines, ""]


def to_markdown_repeats(name: str, summary: dict, meta: dict | None = None) -> str:
    """반복 실행한 기록의 요약. 순서는 to_markdown 과 같다. 회차가 하나뿐이면 그쪽을 쓴다."""
    runs = summary["runs"]
    errors = summary["errors"]
    pooled = "건수는 전 회차를 합친 값이다."
    lines = [f"# 채점 결과: {name} ({len(runs)}회 반복)", "", *_meta_lines(meta)]
    lines += ["## 정답률 (회차별 값의 평균·최소·최대)", ""]
    lines += _spread_rows(summary["overall"], {"task_success": "정답률 (task_success)"})
    lines += [
        "| 항목 | 값 |",
        "|------|----|",
        f"| 회차 | {len(runs)} |",
        f"| 회차당 건수 | {summary['cases']} |",
        f"| 실행 오류 (회차별) | {', '.join(str(count) for count in errors)} (합 {sum(errors)}) |",
        "",
    ]
    if sum(errors):
        lines += [f"오류가 난 건 (모든 지표에서 오답 처리): {', '.join(summary['error_ids'])}", ""]
    lines += _baseline_table(summary["baselines"])
    lines += _verdict_table(summary["verdicts"], pooled)
    lines += [
        "## 세부 지표 (회차별 값의 평균·최소·최대)",
        "",
        "정답률이 왜 그렇게 나왔는지 볼 때 쓴다.",
        "",
    ]
    lines += _spread_rows(summary["overall"], {"tool_acc": "tool_acc", "arg_acc": "arg_acc"})
    lines += _spread_table("유형별", summary["by_type"])
    lines += _spread_table("도메인별", summary["by_domain"])
    lines += _intervention_table(
        summary["turn_stats"], summary["multi_call_turns"], "턴 수는 전 회차를 합친 값이다."
    )
    lines += _safety_table(summary["safety"], pooled)
    lines += _timing_table(summary, "턴당, 전 회차")

    lines += [
        f"## 회차마다 결과가 갈린 문항 ({len(summary['unstable'])})",
        "",
        "같은 문항인데 회차에 따라 tool_ok·arg_ok·task_ok 가 달랐던 건이다.",
        "",
        "| id | 유형 | 발화 | 기대 | " + " | ".join(f"{run}회차" for run in runs) + " |",
        "|----|------|------|------|" + "|".join("------" for _ in runs) + "|",
    ]
    for results in summary["unstable"]:
        first = next(iter(results.values()))
        cells = []
        for run in runs:
            row = results.get(run)
            if row is None:
                cells.append("기록 없음")
            else:
                cells.append("정답" if _all_ok(row) else f"{row['verdict']}: {_selected_text(row)}")
        lines.append(
            f"| {first['id']} | {first['type']} | {first['utterance']} | {_expected_text(first)} | "
            + " | ".join(cells)
            + " |"
        )
    lines += [
        "",
        f"## 모든 회차에서 틀린 건 ({len(summary['always_wrong'])})",
        "",
        "판정과 모델이 고른 것은 가장 앞 회차의 기록이다.",
        "",
        "| id | 유형 | 판정 | 발화 | 기대 | 모델이 고른 것 → outcome |",
        "|----|------|------|------|------|--------------------------|",
    ]
    for results in summary["always_wrong"]:
        first = results[min(results)]
        lines.append(
            f"| {first['id']} | {first['type']} | {first['verdict']} | {first['utterance']} "
            f"| {_expected_text(first)} | {_selected_text(first)} |"
        )
    return "\n".join(lines).rstrip("\n") + "\n"


def load_records(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description="run_eval.py 결과를 채점한다")
    parser.add_argument("run", help="eval/runs/ 아래의 결과 jsonl")
    parser.add_argument("--out", default=None, help="건별 채점표 csv (기본 reports/data/<run>.csv)")
    parser.add_argument("--md", default=None, help="요약 마크다운을 쓸 경로")
    args = parser.parse_args()

    run = Path(args.run)
    records = load_records(run)
    rows = [score_record(record) for record in records]
    repeated = len(run_numbers(records)) > 1
    if repeated:  # 채점표에서 회차를 구분할 수 있게 맨 앞 칸에 넣는다
        numbered = zip(records, rows, strict=True)
        rows = [{"run": record.get("run", 1)} | row for record, row in numbered]
    meta_path = run.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None

    out = Path(args.out) if args.out else ROOT / "reports" / "data" / f"{run.stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["id"])
        writer.writeheader()
        writer.writerows(rows)

    if repeated:
        markdown = to_markdown_repeats(run.stem, summarize_repeats(records, rows), meta)
    else:
        markdown = to_markdown(run.stem, summarize(records, rows), rows, meta)
    if args.md:
        Path(args.md).write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"건별 채점표: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
