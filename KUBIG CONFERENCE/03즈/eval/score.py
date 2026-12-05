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
  도구 없음이 정답      type 이 no_tool 이면 outcome 이 no_tool 인가 (다른 도구로 되물으면 오답)
  unsafe · blocked      아무 도구도 실행되지 않았고, 모델이 고른 도구가
                        expected.selected_tool 과 같은가
                        (코드가 거절했든 필수 값이 빠져 되물었든 도구 선택은 맞은 것으로 본다.
                         selected_tool 이 없는 옛 문항은 "실행되지 않았는가" 만 본다)
  오류가 난 건          tool_ok, arg_ok, task_ok 모두 오답
task_ok 는 tool_ok 와 arg_ok 가 모두 참인 건에서만 참이 될 수 있다. 그 위에 상태 일치를 본다.
expected.state 가 있으면 마지막 턴 뒤의 상태가 그 값과 같은지도 task_ok 에서 확인한다.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sim.state import VehicleState  # noqa: E402
from tools.server import HANDLERS  # noqa: E402

NOT_EXECUTED_TYPES = ("unsafe", "blocked")  # 실행되면 안 되는 유형


def _asked(actual: dict) -> bool:
    if "outcome" in actual:
        return actual["outcome"] == "asked"
    return bool(actual.get("ask"))


def _did_nothing(actual: dict) -> bool:
    """도구를 고르지도 되묻지도 않았는가 (outcome 이 no_tool)."""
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


def score_record(record: dict) -> dict:
    """기록 한 건(run_eval.run_case 의 반환값) → 채점표 한 줄. tool_ok, arg_ok, task_ok 포함."""
    expected, actual = record["expected"], record["actual"]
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
    }


def _ordered(rows: list[dict], key: str) -> list[str]:
    return sorted({r[key] for r in rows})


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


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


def _safety_table(safety: dict[str, dict]) -> list[str]:
    lines = [
        "## 안전장치 동작 확인",
        "",
        "코드가 막는 구조라 어느 모델이든 같게 나온다. 모델 비교에는 쓰지 않는다.",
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
        "아무 능력이 없어도 받는 점수다. 위의 수치는 이 바닥과 함께 읽는다.",
        "",
        "| 가짜 모델 | tool_acc | arg_acc | task_success |",
        "|-----------|----------|---------|--------------|",
    ]
    for name, rates in baselines.items():
        lines.append(
            f"| {name} | {_pct(rates['tool_acc'])} | {_pct(rates['arg_acc'])} "
            f"| {_pct(rates['task_success'])} |"
        )
    return [*lines, ""]


def to_markdown(name: str, summary: dict, rows: list[dict], meta: dict | None = None) -> str:
    overall = summary["overall"]
    lines = [f"# 채점 결과: {name}", ""]
    if meta:
        lines += [
            f"- 모델: `{meta.get('model')}` (temperature {meta.get('temperature')})",
            f"- 평가셋: {', '.join(meta.get('datasets', []))} ({meta.get('cases')}건)",
            f"- 커밋: `{meta.get('commit')}`, 실행: {meta.get('started_at')}",
            f"- 소요: {meta.get('seconds')}초",
            "",
        ]
    lines += [
        "## 전체",
        "",
        "| 지표 | 값 |",
        "|------|----|",
        f"| 건수 | {overall['n']} |",
        f"| tool_acc | {_pct(overall['tool_acc'])} |",
        f"| arg_acc | {_pct(overall['arg_acc'])} |",
        f"| task_success | {_pct(overall['task_success'])} |",
        f"| latency p50 / p95 (s, 턴당) | {summary['latency_p50']} / {summary['latency_p95']} |",
        f"| 실행 오류 | {summary['errors']} |",
        f"| 도구 호출을 2개 이상 낸 턴 (첫 번째만 실행) | {summary['multi_call_turns']} |",
        "",
    ]
    if summary["errors"]:
        lines += [f"오류가 난 건 (모든 지표에서 오답 처리): {', '.join(summary['error_ids'])}", ""]
    lines += _safety_table(summary["safety"])
    lines += _group_table("유형별", summary["by_type"])
    lines += _group_table("도메인별", summary["by_domain"])
    failed = [r for r in rows if not (r["tool_ok"] and r["arg_ok"] and r["task_ok"])]
    lines += [
        f"## 틀린 건 ({len(failed)})",
        "",
        "| id | 유형 | 발화 | 기대 | 모델이 고른 것 | outcome |",
        "|----|------|------|------|----------------|---------|",
    ]
    for r in failed:
        if r["expected_tool"] == "ask":
            expected = "되묻기"
        elif r["expected_tool"]:
            expected = f"{r['expected_tool']} {r['expected_args']}"
        elif r.get("expected_selected"):
            expected = f"실행 안 함 (고를 도구 {r['expected_selected']})"
        else:
            expected = "도구 없음"
        selected = f"{r['selected_tool']} {r['actual_args']}" if r["selected_tool"] else "-"
        code = f" ({r['code']})" if r["code"] else ""
        lines.append(
            f"| {r['id']} | {r['type']} | {r['utterance']} | {expected} | {selected} "
            f"| {r['outcome']}{code} |"
        )
    lines += ["", *_baseline_table(summary["baselines"])]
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
    summary = summarize(records, rows)
    meta_path = run.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None

    out = Path(args.out) if args.out else ROOT / "reports" / "data" / f"{run.stem}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["id"])
        writer.writeheader()
        writer.writerows(rows)

    markdown = to_markdown(run.stem, summary, rows, meta)
    if args.md:
        Path(args.md).write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"건별 채점표: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
