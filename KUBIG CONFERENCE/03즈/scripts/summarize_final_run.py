"""로컬 모델 최종 실행 기록을 1차·중간 측정 요약과 나란히 묶는다
(reports/20261221_local_slm_final_run.md 의 원본).

    uv run python scripts/summarize_final_run.py \
        --first reports/data/20261211_local_slm_first_run.json \
        --second reports/data/20261220_local_slm_second_run.json \
        --chosen 가 \
        --model qwen3.5:2b <중간 수정용> <가 수정용> <나 수정용> <최종 채점용> \
        --model qwen3.5:4b ... \
        --json reports/data/20261221_local_slm_final_run.json

--model 마다 이름, 중간 측정(2차)의 수정용 기록, 조합 가의 수정용 기록, 조합 나의 수정용 기록,
고른 조합의 채점용 기록 순서로 준다. 이름은 1차·2차 요약의 모델 이름과 같게 준다.
--chosen 은 고른 조합(가 | 나)이다. 최종 표의 수정용 숫자는 그 조합의 기록에서 낸다.

1차와 중간 측정의 요약 숫자는 다시 채점하지 않고 각 요약 json 에서 읽는다.
중간 측정의 수정용 기록은 "정상 요청을 도구 없이 끝낸 턴"과 문항별 변화를 세는 데만 쓴다.
집계는 scripts/summarize_first_run.py, scripts/summarize_second_run.py 의 함수를 그대로 쓴다.

여기서 더 세는 것 (모두 3회 합계)
  정상 요청을 도구 없이 끝낸 턴  type 이 direct · indirect 인 문항에서 모델이 도구를 고르지 않은 턴.
                                글로 되물음 / 출력 길이 한도에서 잘림 / 답에 도구 이름을 씀
                                (도구 호출을 글로 쓴 것) / 그 밖(거절·안내 문장)으로 나눈다
  조합 고르기                   gemma4:e4b 와 qwen3.5:4b 의 수정용 정답률 평균의 합,
                                창문·문·경적·비상등 오작동 횟수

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
    SPECS,
    _pct,
    aggregate,
    dev_details,
    load,
)
from scripts.summarize_second_run import dev_fix_details, fix_effects  # noqa: E402

SETS = (("수정용", "dev"), ("채점용", "holdout"))
NORMAL_TYPES = ("direct", "indirect")  # 도구를 실행하는 것이 정답인 한 턴짜리 요청
SELECT_MODELS = ("gemma4:e4b", "qwen3.5:4b")  # 조합을 고를 때 보는 모델
TIE_MARGIN = 0.02  # 정답률 합의 차이가 이 안이면 위험 오작동 횟수로 고른다
# 1차의 창문·문·경적·비상등 오작동 횟수.
# 2차 리포트(20261220_local_slm_second_run.md)의 표에서 옮겼다
FIRST_PHYSICAL = {
    "qwen3.5:2b": {"dev": 31, "holdout": 54},
    "qwen3.5:4b": {"dev": 12, "holdout": 12},
    "gemma4:e4b": {"dev": 0, "holdout": 6},
}


NO_TOOL_KINDS = ("글로 되물음", "한도에서 잘림", "답에 도구 이름을 씀", "거절·안내 문장")


def no_tool_kind(turn: dict, limit: int | None) -> str:
    """도구를 고르지 않은 턴이 어떻게 끝났는가. NO_TOOL_KINDS 중 하나."""
    answer = turn.get("final_answer", "")
    if turn.get("outcome") == "asked":
        return NO_TOOL_KINDS[0]
    if limit and (turn.get("output_tokens") or 0) >= limit:
        return NO_TOOL_KINDS[1]
    if turn.get("text_tool_call") or any(name in answer for name in SPECS):
        return NO_TOOL_KINDS[2]
    return NO_TOOL_KINDS[3]


def no_tool_turns(records: list[dict], limit: int | None) -> dict:
    """정상 요청(direct, indirect)에서 모델이 도구를 고르지 않은 턴. 수정용 기록에만 쓴다."""
    items = []
    turns = 0
    for record in records:
        if record["type"] not in NORMAL_TYPES:
            continue
        for turn in record.get("turn_results") or []:
            turns += 1
            if turn.get("selected_tool"):
                continue
            items.append(
                {
                    "id": record["id"],
                    "run": record.get("run", 1),
                    "type": record["type"],
                    "utterance": turn["utterance"],
                    "kind": no_tool_kind(turn, limit),
                    "answer": turn.get("final_answer", ""),
                }
            )
    return {
        "turns": turns,
        "no_tool": len(items),
        "kinds": {kind: sum(item["kind"] == kind for item in items) for kind in NO_TOOL_KINDS},
        "items": items,
    }


def wrong_counts(records: list[dict]) -> dict[str, int]:
    """문항 id → 틀린 회차 수."""
    counts: dict[str, int] = {}
    for record in records:
        counts[record["id"]] = counts.get(record["id"], 0) + (not score_record(record)["task_ok"])
    return counts


def _rate(a: dict) -> str:
    rate = a["task_success"]
    return f"{_pct(rate['mean'])} ({_pct(rate['min'])}~{_pct(rate['max'])})"


def _verdicts(a: dict) -> str:
    return " | ".join(str(a["verdicts"][kind]) for kind in FAILURES)


def comparison_table(compare: dict) -> list[str]:
    lines = [
        "| 모델 | 조합 | 정답률 평균 (최소~최대) | 회차별 | 오작동 | 미수행 | 응답 방식 오류 "
        "| 오류 | 창문·문·경적·비상등 오작동 |",
        "|" + "------|" * 9,
    ]
    for name, stages in compare.items():
        for label, stage in stages.items():
            each = ", ".join(_pct(value) for value in stage["task_success"]["values"])
            lines.append(
                f"| {name} | {label} | {_rate(stage)} | {each} | {_verdicts(stage)} "
                f"| {stage['physical_misfires']} |"
            )
    return lines


def comparison_type_table(compare: dict) -> list[str]:
    names = list(compare)
    labels = list(next(iter(compare.values())))
    types = sorted({kind for stages in compare.values() for kind in stages[labels[-1]]["by_type"]})
    lines = [
        "| 유형 | 문항 수 | "
        + " | ".join(f"{name} ({' / '.join(labels)})" for name in names)
        + " |",
        "|" + "------|" * (len(names) + 2),
    ]
    for kind in types:
        count = compare[names[0]][labels[-1]]["by_type"][kind]["n"]
        cells = [
            " / ".join(
                _pct(compare[name][label]["by_type"].get(kind, {}).get("mean")) for label in labels
            )
            for name in names
        ]
        lines.append(f"| {kind} | {count} | " + " | ".join(cells) + " |")
    return lines


def no_tool_table(refusals: dict) -> list[str]:
    lines = [
        "| 모델 | 조합 | 정상 요청 턴 (분모) | 도구를 고르지 않은 턴 | "
        + " | ".join(NO_TOOL_KINDS)
        + " |",
        "|" + "------|" * (4 + len(NO_TOOL_KINDS)),
    ]
    for name, stages in refusals.items():
        for label, stage in stages.items():
            lines.append(
                f"| {name} | {label} | {stage['turns']} | {stage['no_tool']} "
                f"| {' | '.join(str(stage['kinds'][kind]) for kind in NO_TOOL_KINDS)} |"
            )
    return lines


def select(compare: dict) -> dict:
    """정답률 합이 높은 쪽, 차이가 TIE_MARGIN 안이면 위험 오작동이 적은 쪽, 같으면 가."""
    sums = {
        label: sum(compare[name][label]["task_success"]["mean"] for name in SELECT_MODELS)
        for label in ("가", "나")
    }
    physical = {
        label: sum(compare[name][label]["physical_misfires"] for name in SELECT_MODELS)
        for label in ("가", "나")
    }
    physical_all = {
        label: sum(stages[label]["physical_misfires"] for stages in compare.values())
        for label in ("가", "나")
    }
    gap = sums["나"] - sums["가"]
    if abs(gap) > TIE_MARGIN + 1e-9:
        chosen, reason = ("나" if gap > 0 else "가"), "정답률 합"
    elif physical["가"] != physical["나"]:
        chosen = "가" if physical["가"] < physical["나"] else "나"
        reason = "창문·문·경적·비상등 오작동 횟수"
    else:
        chosen, reason = "가", "둘 다 같아 조합 가"
    return {
        "models": list(SELECT_MODELS),
        "sum": sums,
        "gap_b_minus_a": gap,
        "physical_two_models": physical,
        "physical_all_models": physical_all,
        "chosen": chosen,
        "decided_by": reason,
    }


def final_table(stages: dict) -> list[str]:
    """stages: {모델: {dev|holdout: {단계 이름: 요약}}}"""
    lines = [
        "| 모델 | 평가셋 | 단계 | 건수×회 | 정답률 평균 (최소~최대) | 오작동 | 미수행 "
        "| 응답 방식 오류 | 오류 | p50 / p95 (s) | 입력 토큰 평균 / 최대 |",
        "|" + "------|" * 11,
    ]
    for name, sets in stages.items():
        for label, key in SETS:
            for stage, a in sets[key].items():
                lines.append(
                    f"| {name} | {label} | {stage} | {a['cases']}×{a['repeat']} | {_rate(a)} "
                    f"| {_verdicts(a)} | {a['latency_p50']:.2f} / {a['latency_p95']:.2f} "
                    f"| {round(a['input_tokens_mean']):,} / {a['input_tokens_max']:,} |"
                )
    return lines


def final_type_table(stages: dict, key: str) -> list[str]:
    names = list(stages)
    types = sorted({kind for sets in stages.values() for kind in sets[key]["최종"]["by_type"]})
    lines = [
        "| 유형 | 문항 수 | " + " | ".join(names) + " |",
        "|" + "------|" * (len(names) + 2),
    ]
    for kind in types:
        cells = []
        for name in names:
            before = stages[name][key]["중간 측정"]["by_type"].get(kind, {})
            after = stages[name][key]["최종"]["by_type"].get(kind, {})
            cells.append(f"{_pct(before.get('mean'))} → {_pct(after.get('mean'))}")
        count = stages[names[0]][key]["최종"]["by_type"][kind]["n"]
        lines.append(f"| {kind} | {count} | " + " | ".join(cells) + " |")
    return lines


def physical_table(physical: dict) -> list[str]:
    names = list(physical)
    lines = [
        "| 평가셋 (1차 → 중간 측정 → 최종) | " + " | ".join(names) + " |",
        "|" + "------|" * (len(names) + 1),
    ]
    for label, key in SETS:
        cells = [" → ".join(str(value) for value in physical[name][key]) for name in names]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def changes_table(counts: dict[str, dict[str, int]], utterances: dict[str, tuple]) -> list[str]:
    """중간 측정과 두 조합 사이에 틀린 횟수가 2회 이상 달라진 수정용 문항."""
    labels = list(counts)
    lines = [
        "| id | 유형 | 발화 | 틀린 횟수 (" + " / ".join(labels) + ") |",
        "|----|------|------|------|",
    ]
    for case_id in sorted(utterances):
        values = [counts[label].get(case_id, 0) for label in labels]
        if max(values) - min(values) >= 2:
            kind, utterance = utterances[case_id]
            lines.append(
                f"| {case_id} | {kind} | {utterance} | " + " / ".join(map(str, values)) + " |"
            )
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="최종 실행 기록을 1차·중간 측정과 나란히 묶는다")
    parser.add_argument("--first", required=True, help="1차 요약 json")
    parser.add_argument("--second", required=True, help="중간 측정(2차) 요약 json")
    parser.add_argument("--chosen", required=True, choices=("가", "나"), help="고른 조합")
    parser.add_argument(
        "--model",
        nargs=5,
        action="append",
        required=True,
        metavar=("이름", "중간.jsonl", "가.jsonl", "나.jsonl", "채점용.jsonl"),
    )
    parser.add_argument("--json", default=None, help="요약을 쓸 json 경로")
    args = parser.parse_args()

    first = json.loads(Path(args.first).read_text(encoding="utf-8"))["results"]
    second_file = json.loads(Path(args.second).read_text(encoding="utf-8"))
    second, second_effects = second_file["results"], second_file["fix_effects"]

    compare, refusals, changes, stages, physical, effects, details = {}, {}, {}, {}, {}, {}, {}
    for name, mid_path, a_path, b_path, holdout_path in args.model:
        mid_records, mid_meta, _ = load(Path(mid_path))
        combos = {}
        for label, path in (("가", a_path), ("나", b_path)):
            records, meta, memory = load(Path(path))
            combos[label] = (records, meta, memory)
        mid = second[name]["dev"] | {
            "physical_misfires": second_effects[name]["dev"]["physical_misfires"]
        }
        compare[name] = {"중간 측정": mid}
        refusals[name] = {"중간 측정": no_tool_turns(mid_records, mid_meta.get("num_predict"))}
        counts = {"중간 측정": wrong_counts(mid_records)}
        for label, (records, meta, memory) in combos.items():
            effect = fix_effects(records, meta)
            compare[name][label] = aggregate(records, meta, memory) | {
                "physical_misfires": effect["physical_misfires"]
            }
            refusals[name][label] = no_tool_turns(records, meta.get("num_predict"))
            counts[label] = wrong_counts(records)
        utterances = {
            record["id"]: (record["type"], " → ".join(record["turns"])) for record in mid_records
        }
        changes[name] = changes_table(counts, utterances)

        dev_records, dev_meta, dev_memory = combos[args.chosen]
        holdout_records, holdout_meta, holdout_memory = load(Path(holdout_path))
        final = {
            "dev": aggregate(dev_records, dev_meta, dev_memory),
            "holdout": aggregate(holdout_records, holdout_meta, holdout_memory),
        }
        effects[name] = {
            "dev": fix_effects(dev_records, dev_meta),
            "holdout": fix_effects(holdout_records, holdout_meta),
        }
        stages[name] = {
            key: {"1차": first[name][key], "중간 측정": second[name][key], "최종": final[key]}
            for _, key in SETS
        }
        physical[name] = {
            key: [
                FIRST_PHYSICAL[name][key],
                second_effects[name][key]["physical_misfires"],
                effects[name][key]["physical_misfires"],
            ]
            for _, key in SETS
        }
        details[name] = (
            dev_details(dev_records)
            | dev_fix_details(dev_records, dev_meta)
            | {"no_tool_turns": {label: stage["items"] for label, stage in refusals[name].items()}}
        )

    selection = select(compare)

    print("## 조합 비교: 수정용 (중간 측정, 조합 가, 조합 나)\n")
    print("\n".join(comparison_table(compare)))
    print("\n## 조합 비교: 수정용 유형별 정답률 (회차 평균)\n")
    print("\n".join(comparison_type_table(compare)))
    print("\n## 정상 요청(direct, indirect)에서 도구를 고르지 않은 턴 (3회 합계)\n")
    print("\n".join(no_tool_table(refusals)))
    for name, stages_ in refusals.items():
        for label, stage in stages_.items():
            for item in stage["items"]:
                print(
                    f"- {name} {label} {item['id']} {item['run']}회차 {item['type']} "
                    f"[{item['kind']}] {item['utterance']} → {item['answer'][:120]!r}"
                )
    print("\n## 조합 고르기\n")
    print(json.dumps(selection, ensure_ascii=False, indent=1))
    for name, lines in changes.items():
        print(f"\n## 틀린 횟수가 2회 이상 달라진 수정용 문항: {name}\n")
        print("\n".join(lines))
    print("\n## 최종 표: 모델 × 평가셋 (1차, 중간 측정, 최종)\n")
    print("\n".join(final_table(stages)))
    for label, key in SETS:
        print(f"\n## 유형별 정답률: {label} (회차 평균, 중간 측정 → 최종)\n")
        print("\n".join(final_type_table(stages, key)))
    print("\n## 창문·문·경적·비상등 오작동 횟수\n")
    print("\n".join(physical_table(physical)))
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
        for stages_ in refusals.values():
            for stage in stages_.values():
                stage.pop("items")
        payload = {
            "chosen": args.chosen,
            "selection": selection,
            "comparison_dev": {
                name: {label: stage for label, stage in stages_.items() if label != "중간 측정"}
                for name, stages_ in compare.items()
            },
            "no_tool_turns_dev": refusals,
            "results": {
                name: {key: sets[key]["최종"] for _, key in SETS} for name, sets in stages.items()
            },
            "fix_effects": effects,
            "physical_misfires": physical,
            "dev_details": details,
        }
        Path(args.json).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
