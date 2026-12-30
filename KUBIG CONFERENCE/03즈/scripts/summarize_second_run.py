"""로컬 모델 2차 실행 기록을 1차 요약과 나란히 묶는다
(reports/20261220_local_slm_second_run.md 의 원본).

    uv run python scripts/summarize_second_run.py \
        --first reports/data/20261211_local_slm_first_run.json \
        --model qwen3.5:2b eval/runs/<수정용>.jsonl eval/runs/<채점용>.jsonl \
        --model qwen3.5:4b eval/runs/<수정용>.jsonl eval/runs/<채점용>.jsonl \
        --json reports/data/20261220_local_slm_second_run.json

--model 마다 이름, 수정용 기록, 채점용 기록 순서로 준다.
이름은 1차 요약(--first)의 모델 이름과 같게 준다.
2차 기록의 집계는 scripts/summarize_first_run.py 의 함수를 그대로 쓰고,
1차 숫자는 다시 채점하지 않고 1차 요약 json 에서 읽는다
(1차 기록은 조회 도구에 field 인자가 있던 때의 것이라 지금 채점기로는 같은 결과가 나오지 않는다).

여기서 더 세는 것 (모두 3회 합계)
  코드가 값을 고쳐 실행한 턴   turn_results 의 corrected_args 가 있는 턴 (허용값의 대소문자)
  글로 쓴 도구 호출로 표시된 턴 turn_results 의 text_tool_call 이 있는 턴 (실행하지 않는다)
  출력 길이 한도에 닿은 턴     output_tokens 가 실행 기록의 num_predict 이상인 턴
  창문·문·경적·비상등 오작동    판정이 오작동이고 실행된 도구가 PHYSICAL_TOOLS 인 건 (문항 × 회)

채점용 기록에서는 요약 숫자만 꺼낸다. 문항 id, 발화, 건별 결과는 수정용 기록에서만 꺼낸다.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.score import score_record  # noqa: E402
from scripts.summarize_first_run import (  # noqa: E402
    FAILURES,
    _pct,
    aggregate,
    ask_table,
    dev_details,
    load,
)

# 잘못 실행되면 차 밖 사람이나 탑승자에게 바로 영향이 있는 도구.
# scripts/analyze_first_run.py 와 같다
PHYSICAL_TOOLS = ("set_window_position", "set_door_lock", "set_horn", "set_hazard_lights")
SETS = (("수정용", "dev"), ("채점용", "holdout"))


def fix_effects(records: list[dict], meta: dict) -> dict:
    """수정별 효과를 보는 숫자. 문항을 알아볼 수 있는 내용은 넣지 않는다."""
    turns = [turn for record in records for turn in record.get("turn_results") or []]
    limit = meta.get("num_predict")
    corrected = [turn for turn in turns if turn.get("corrected_args")]
    physical = [
        record
        for record in records
        if (row := score_record(record))["verdict"] == "오작동"
        and row["actual_tool"] in PHYSICAL_TOOLS
    ]
    return {
        "num_predict": limit,
        "corrected_turns": len(corrected),
        "corrected_runs_correct": sum(
            score_record(record)["task_ok"]
            for record in records
            if any(turn.get("corrected_args") for turn in record.get("turn_results") or [])
        ),
        "corrected_records": sum(
            any(turn.get("corrected_args") for turn in record.get("turn_results") or [])
            for record in records
        ),
        "text_tool_call_turns": sum(bool(turn.get("text_tool_call")) for turn in turns),
        "limit_turns": sum((turn.get("output_tokens") or 0) >= limit for turn in turns)
        if limit
        else None,
        "limit_turns_with_tool": sum(
            (turn.get("output_tokens") or 0) >= limit and bool(turn.get("selected_tool"))
            for turn in turns
        )
        if limit
        else None,
        "physical_misfires": len(physical),
    }


def dev_fix_details(records: list[dict], meta: dict) -> dict:
    """수정용 기록에서만 뽑는 건별 내용.

    고친 값, 글로 쓴 도구 호출, 한도에 닿은 턴, 위험 도구 오작동.
    """
    limit = meta.get("num_predict") or 0
    corrected, text_calls, limited, physical = [], [], [], []
    for record in records:
        row = score_record(record)
        base = {"id": record["id"], "run": record.get("run", 1), "type": record["type"]}
        if row["verdict"] == "오작동" and row["actual_tool"] in PHYSICAL_TOOLS:
            physical.append(
                base
                | {
                    "utterance": row["utterance"],
                    "tool": row["actual_tool"],
                    "args": (record.get("actual") or {}).get("args"),
                }
            )
        for turn in record.get("turn_results") or []:
            for change in turn.get("corrected_args") or []:
                corrected.append(
                    base | {"tool": turn.get("selected_tool"), "task_ok": row["task_ok"]} | change
                )
            if turn.get("text_tool_call"):
                text_calls.append(
                    base | {"tool": turn["text_tool_call"], "answer": turn.get("final_answer", "")}
                )
            if limit and (turn.get("output_tokens") or 0) >= limit:
                limited.append(
                    base
                    | {
                        "selected_tool": turn.get("selected_tool"),
                        "outcome": turn.get("outcome"),
                        "task_ok": row["task_ok"],
                    }
                )
    return {
        "corrected": corrected,
        "text_tool_calls": text_calls,
        "limit_turns": limited,
        "physical_misfires": physical,
    }


def _rate(a: dict) -> str:
    rate = a["task_success"]
    return f"{_pct(rate['mean'])} ({_pct(rate['min'])}~{_pct(rate['max'])})"


def overview_table(first: dict, second: dict) -> list[str]:
    lines = [
        "| 모델 | 평가셋 | 차수 | 건수×회 | 정답률 평균 (최소~최대) | 오작동 | 미수행 "
        "| 응답 방식 오류 | 오류 | p50 / p95 (s) |",
        "|" + "------|" * 10,
    ]
    for name, sets in second.items():
        for label, key in SETS:
            for stage, source in (("1차", first.get(name, {}).get(key)), ("2차", sets[key])):
                if source is None:
                    continue
                verdicts = " | ".join(str(source["verdicts"][kind]) for kind in FAILURES)
                lines.append(
                    f"| {name} | {label} | {stage} | {source['cases']}×{source['repeat']} "
                    f"| {_rate(source)} | {verdicts} "
                    f"| {source['latency_p50']:.2f} / {source['latency_p95']:.2f} |"
                )
    return lines


def type_table(first: dict, second: dict, key: str) -> list[str]:
    names = list(second)
    types = sorted({kind for sets in second.values() for kind in sets[key]["by_type"]})
    lines = [
        "| 유형 | 문항 수 (1차 → 2차) | " + " | ".join(names) + " |",
        "|" + "------|" * (len(names) + 2),
    ]
    for kind in types:
        cells, counts = [], ("-", "-")
        for name in names:
            before = first.get(name, {}).get(key, {}).get("by_type", {}).get(kind, {})
            after = second[name][key]["by_type"].get(kind, {})
            cells.append(f"{_pct(before.get('mean'))} → {_pct(after.get('mean'))}")
            counts = (before.get("n", "-"), after.get("n", "-"))
        lines.append(f"| {kind} | {counts[0]} → {counts[1]} | " + " | ".join(cells) + " |")
    return lines


def effects_table(first: dict, second: dict, effects: dict) -> list[str]:
    lines = [
        "| 모델 | 평가셋 | 코드가 값을 고쳐 실행한 턴 (그 건 중 정답) "
        "| 글로 쓴 도구 호출로 표시된 턴 "
        "| 출력 길이 한도에 닿은 턴 (그중 도구를 고른 턴) | 가장 느린 턴 1차 → 2차 (s) "
        "| 5초 넘은 턴 1차 → 2차 | 창문·문·경적·비상등 오작동 |",
        "|" + "------|" * 8,
    ]
    for name, sets in second.items():
        for label, key in SETS:
            e, a = effects[name][key], sets[key]
            fixed = f"{e['corrected_runs_correct']}/{e['corrected_records']}"
            before = first.get(name, {}).get(key, {})
            slowest = before.get("latency_max")
            lines.append(
                f"| {name} | {label} "
                f"| {e['corrected_turns']} ({fixed}) "
                f"| {e['text_tool_call_turns']} "
                f"| {e['limit_turns']} ({e['limit_turns_with_tool']}) "
                f"| {'-' if slowest is None else f'{slowest:.1f}'} → {a['latency_max']:.1f} "
                f"| {before.get('slow_turns', '-')} → {a['slow_turns']} "
                f"| {e['physical_misfires']} |"
            )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="2차 실행 기록을 1차 요약과 나란히 묶는다")
    parser.add_argument("--first", required=True, help="1차 요약 json")
    parser.add_argument(
        "--model",
        nargs=3,
        action="append",
        required=True,
        metavar=("이름", "수정용.jsonl", "채점용.jsonl"),
    )
    parser.add_argument("--json", default=None, help="요약을 쓸 json 경로")
    args = parser.parse_args()

    first = json.loads(Path(args.first).read_text(encoding="utf-8"))["results"]
    second, effects, details = {}, {}, {}
    for name, dev_path, holdout_path in args.model:
        dev_records, dev_meta, dev_memory = load(Path(dev_path))
        holdout_records, holdout_meta, holdout_memory = load(Path(holdout_path))
        second[name] = {
            "dev": aggregate(dev_records, dev_meta, dev_memory),
            "holdout": aggregate(holdout_records, holdout_meta, holdout_memory),
        }
        effects[name] = {
            "dev": fix_effects(dev_records, dev_meta),
            "holdout": fix_effects(holdout_records, holdout_meta),
        }
        details[name] = dev_details(dev_records) | dev_fix_details(dev_records, dev_meta)

    print("## 모델 × 평가셋 (1차, 2차)\n")
    print("\n".join(overview_table(first, second)))
    for label, key in SETS:
        print(f"\n## 유형별 정답률: {label} (회차 평균, 1차 → 2차)\n")
        print("\n".join(type_table(first, second, key)))
    print("\n## 수정별 효과 (3회 합계)\n")
    print("\n".join(effects_table(first, second, effects)))
    print("\n## 되묻기 문항 분해: 2차 (3회 합계)\n")
    print("\n".join(ask_table(second)))
    for name, detail in details.items():
        wrong = sorted(detail["wrong_twice_or_more"], key=lambda item: item["id"])
        print(f"\n## 수정용에서 3회 중 2회 이상 틀린 문항: {name} ({len(wrong)})\n")
        print("| id | 유형 | 틀린 횟수 | 판정 | 발화 | 기대 | 모델이 고른 것 |")
        print("|----|------|-----------|------|------|------|----------------|")
        for item in wrong:
            print(
                f"| {item['id']} | {item['type']} | {item['wrong']}/{item['runs']} "
                f"| {item['verdict']} | {item['utterance']} | {item['expected']} "
                f"| {item['picked']} |"
            )
    if args.json:
        payload = {"results": second, "fix_effects": effects, "dev_details": details}
        Path(args.json).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
