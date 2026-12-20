"""글로 쓴 도구 호출의 채점을 고친 뒤, 중간 측정과 최종 실행의 기록을 다시 채점해 전후를 나란히 낸다
(reports/20261221_local_slm_final_run.md 의 "재채점" 절의 원본). 모델은 부르지 않는다.

    uv run python scripts/rescore_written_tool_calls.py \
        --model qwen3.5:2b <중간 수정용> <중간 채점용> <최종 수정용> <최종 채점용> <나 수정용> \
        --model qwen3.5:4b ... \
        --json reports/data/20261221_local_slm_rescore.json \
        --changed reports/data/20261221_rescore_dev_changed.csv

고친 것 (eval/score.py)
  도구 없음이 정답인 문항(type 이 no_tool)에서 마지막 턴이 도구 호출을 글로 쓴 답이면
  정답으로 세지 않고 응답 방식 오류로 센다. 글로 쓴 호출의 판정은 eval.score.written_tool_call.

고치기 전 숫자는 같은 기록을 "글로 쓴 호출을 보지 않는" 채점으로 다시 낸 값이다
(고치기 전 채점기와 같다. 리포트에 실린 숫자와 같은지는 리포트에 적었다).

세는 것 (모두 3회 합계)
  바뀐 건      고치기 전에는 정답, 고친 뒤에는 응답 방식 오류인 기록
  글로 쓴 턴   모델이 도구를 고르지 않은 턴 중 written_tool_call 이 잡는 턴. 꼴로 나눈다
                 기존 표시     기록의 text_tool_call 이 있는 턴 (아는 도구 이름 바로 뒤에 { 또는 ( )
                 JSON, 이름    답 전체가 { } 이고 도구 이름이 들어 있다
                 JSON, 인자만  답 전체가 { } 이고 도구 이름이 없다
                 이름으로 시작 답이 아는 도구 이름으로 시작하고 한글이 없다
                 없는 도구     없는 도구 이름 바로 뒤에 { 또는 (
  이름만 나온 턴 답에 도구 이름이 들어 있지만 위 규칙에 걸리지 않은 턴 (문장 속에 이름을 쓴 글)

채점용 기록에서는 요약 숫자만 꺼낸다. 문항 id, 발화, 답은 수정용 기록에서만 꺼낸다.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import eval.score as score  # noqa: E402
from eval.score import NAMELESS, TOOL_NAMES, load_records, score_record  # noqa: E402

STAGES = ("중간 측정", "최종")
SETS = (("수정용", "dev"), ("채점용", "holdout"))
FORMS = ("기존 표시", "JSON, 이름", "JSON, 인자만", "이름으로 시작", "없는 도구")
SELECT_MODELS = ("gemma4:e4b", "qwen3.5:4b")  # 조합을 고를 때 본 모델 (최종 실행 리포트)


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


def score_both(records: list[dict]) -> tuple[list[dict], list[dict]]:
    """(고치기 전, 고친 뒤) 채점표. 고치기 전은 글로 쓴 호출을 보지 않고 채점한 것이다."""
    with mock.patch.object(score, "_last_written_call", return_value=None):
        before = [score_record(record) for record in records]
    return before, [score_record(record) for record in records]


def spread(records: list[dict], rows: list[dict], only_type: str | None = None) -> dict:
    """회차별 정답률의 평균·최소·최대와 정답 건수."""
    per_run: dict[int, list[bool]] = {}
    for record, row in zip(records, rows, strict=True):
        if only_type is None or row["type"] == only_type:
            per_run.setdefault(record.get("run", 1), []).append(row["task_ok"])
    rates = [sum(marks) / len(marks) for marks in per_run.values()]
    return {
        "mean": sum(rates) / len(rates) if rates else None,
        "min": min(rates, default=None),
        "max": max(rates, default=None),
        "correct": sum(sum(marks) for marks in per_run.values()),
        "n": sum(len(marks) for marks in per_run.values()),
    }


def form_of(turn: dict) -> str | None:
    """글로 쓴 호출의 꼴. 글로 쓴 턴이 아니면 None."""
    if turn.get("selected_tool"):
        return None
    if turn.get("text_tool_call"):
        return FORMS[0]
    answer = turn.get("final_answer") or ""
    name = score.written_tool_call(answer)
    if name is None:
        return None
    if score._FENCE.sub("", answer.strip()).strip().startswith("{"):  # 답 전체가 { }
        return FORMS[2] if name == NAMELESS else FORMS[1]
    return FORMS[3] if name in TOOL_NAMES else FORMS[4]


def written_turns(records: list[dict]) -> dict:
    """글로 쓴 턴을 유형별·꼴별로 센다. 규칙에 걸리지 않았지만 도구 이름이 나온 턴도 센다."""
    by_type, by_form, asked, name_only, turns = Counter(), Counter(), 0, 0, 0
    for record in records:
        for turn in record.get("turn_results") or []:
            turns += 1
            form = form_of(turn)
            if form:
                by_type[record["type"]] += 1
                by_form[form] += 1
                asked += turn.get("outcome") == "asked"
            elif not turn.get("selected_tool"):
                answer = turn.get("final_answer") or ""
                name_only += any(name in answer for name in TOOL_NAMES)
    return {
        "turns": turns,
        "written": sum(by_type.values()),
        "by_type": dict(by_type),
        "by_form": {form: by_form[form] for form in FORMS},
        "asked": asked,  # 글로 쓴 턴인데 되묻기로 판정된 턴
        "name_only": name_only,
    }


def rescore(path: str) -> dict:
    """기록 하나의 전후 요약. 건별 내용은 넣지 않는다."""
    records = load_records(Path(path))
    before, after = score_both(records)
    types = sorted({row["type"] for row in after})
    pairs = list(zip(before, after, strict=True))
    changed = [(old, new) for old, new in pairs if old["verdict"] != new["verdict"]]
    moves = Counter(f"{old['verdict']} → {new['verdict']}" for old, new in changed)
    return {
        "records": len(records),
        "before": spread(records, before),
        "after": spread(records, after),
        "by_type": {
            kind: {"before": spread(records, before, kind), "after": spread(records, after, kind)}
            for kind in types
        },
        "changed": len(changed),
        "changed_moves": dict(moves),
        "verdicts_after": dict(Counter(row["verdict"] for row in after)),
        "verdicts_before": dict(Counter(row["verdict"] for row in before)),
        "written_turns": written_turns(records),
    }


def changed_rows(stage: str, model: str, path: str) -> list[dict]:
    """수정용 기록에서 판정이 바뀐 건. 수정용 기록에만 쓴다."""
    records = load_records(Path(path))
    before, after = score_both(records)
    rows = []
    for record, old, new in zip(records, before, after, strict=True):
        if old["verdict"] != new["verdict"]:
            rows.append(
                {
                    "stage": stage,
                    "model": model,
                    "run": record.get("run", 1),
                    "id": new["id"],
                    "type": new["type"],
                    "utterance": new["utterance"],
                    "verdict_before": old["verdict"],
                    "verdict_after": new["verdict"],
                    "text_tool_call": new["text_tool_call"],
                    "form": form_of(record["actual"] | record["turn_results"][-1]),
                    "final_answer": new["final_answer"],
                }
            )
    return rows


def _acc(cell: dict) -> str:
    return f"{_pct(cell['mean'])} ({_pct(cell['min'])} ~ {_pct(cell['max'])})"


def accuracy_table(results: dict) -> list[str]:
    lines = [
        "| 모델 | 평가셋 | 단계 | 고치기 전: 평균 (최소 ~ 최대) | 고친 뒤: 평균 (최소 ~ 최대) "
        "| 차이 | 바뀐 건 (3회 합계) |",
        "|------|--------|------|------|------|------|------|",
    ]
    for model, sets in results.items():
        for label, key in SETS:
            for stage in STAGES:
                cell = sets[key][stage]
                diff = (cell["after"]["mean"] - cell["before"]["mean"]) * 100
                lines.append(
                    f"| {model} | {label} | {stage} | {_acc(cell['before'])} "
                    f"| {_acc(cell['after'])} | {diff:+.1f}%p "
                    f"| {cell['changed']} / {cell['records']} |"
                )
    return lines


def type_table(results: dict) -> list[str]:
    """유형별 정답률. 고치기 전 → 고친 뒤. 바뀌지 않은 칸은 값 하나만 적는다."""
    lines = []
    for label, key in SETS:
        types = sorted({kind for sets in results.values() for kind in sets[key]["최종"]["by_type"]})
        heads = [f"{model} {stage}" for model in results for stage in STAGES]
        lines += [
            f"**{label}** (회차 평균. 바뀐 칸은 고치기 전 → 고친 뒤)",
            "",
            "| 유형 | " + " | ".join(heads) + " |",
            "|------|" + "|".join("------" for _ in heads) + "|",
        ]
        for kind in types:
            cells = []
            for sets in results.values():
                for stage in STAGES:
                    cell = sets[key][stage]["by_type"][kind]
                    old, new = _pct(cell["before"]["mean"]), _pct(cell["after"]["mean"])
                    cells.append(new if old == new else f"{old} → {new}")
            lines.append(f"| {kind} | " + " | ".join(cells) + " |")
        lines.append("")
    return lines


def written_table(results: dict) -> list[str]:
    cells = [sets[key]["최종"] for sets in results.values() for _, key in SETS]
    types = sorted({kind for cell in cells for kind in cell["by_type"]})
    lines = [
        "| 모델 | 평가셋 | 단계 | 전체 턴 | 글로 쓴 턴 | "
        + " | ".join(types)
        + " | "
        + " | ".join(FORMS)
        + " | 이름만 나온 턴 |",
        "|------|--------|------|------|------|"
        + "|".join("------" for _ in (*types, *FORMS))
        + "|------|",
    ]
    for model, sets in results.items():
        for label, key in SETS:
            for stage in STAGES:
                stats = sets[key][stage]["written_turns"]
                by_type = " | ".join(str(stats["by_type"].get(kind, 0)) for kind in types)
                by_form = " | ".join(str(stats["by_form"][form]) for form in FORMS)
                lines.append(
                    f"| {model} | {label} | {stage} | {stats['turns']} | {stats['written']} "
                    f"| {by_type} | {by_form} | {stats['name_only']} |"
                )
    return lines


def selection_table(alt: dict, results: dict) -> list[str]:
    """조합 고르기를 고친 채점으로 다시 본다 (수정용, SELECT_MODELS 의 정답률 평균의 합)."""
    lines = [
        "| 조합 | 모델 | 고치기 전 | 고친 뒤 | 바뀐 건 |",
        "|------|------|------|------|------|",
    ]
    sums = {}
    for name, source in (("가", {m: results[m]["dev"]["최종"] for m in results}), ("나", alt)):
        for model, cell in source.items():
            lines.append(
                f"| {name} | {model} | {_pct(cell['before']['mean'])} "
                f"| {_pct(cell['after']['mean'])} | {cell['changed']} |"
            )
        sums[name] = {
            when: sum(source[model][when]["mean"] for model in SELECT_MODELS)
            for when in ("before", "after")
        }
    lines += [
        "",
        "| 정답률 합 (gemma4:e4b + qwen3.5:4b) | 고치기 전 | 고친 뒤 |",
        "|------|------|------|",
    ]
    for name, cell in sums.items():
        lines.append(f"| 조합 {name} | {cell['before'] * 100:.2f} | {cell['after'] * 100:.2f} |")
    gap = {when: (sums["가"][when] - sums["나"][when]) * 100 for when in ("before", "after")}
    lines.append(f"| 가 - 나 | {gap['before']:+.2f}%p | {gap['after']:+.2f}%p |")
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="글로 쓴 도구 호출 재채점의 전후 요약")
    parser.add_argument(
        "--model",
        nargs=6,
        action="append",
        required=True,
        metavar=("이름", "중간수정용", "중간채점용", "최종수정용", "최종채점용", "나수정용"),
    )
    parser.add_argument("--json", default=None, help="요약 숫자를 쓸 json 경로")
    parser.add_argument("--changed", default=None, help="수정용에서 판정이 바뀐 건을 쓸 csv 경로")
    args = parser.parse_args()

    results, alt, changed = {}, {}, []
    for name, mid_dev, mid_holdout, final_dev, final_holdout, alt_dev in args.model:
        results[name] = {
            "dev": {"중간 측정": rescore(mid_dev), "최종": rescore(final_dev)},
            "holdout": {"중간 측정": rescore(mid_holdout), "최종": rescore(final_holdout)},
        }
        alt[name] = rescore(alt_dev)
        # 건별 내용은 수정용 기록에서만 꺼낸다
        changed += changed_rows("중간 측정", name, mid_dev)
        changed += changed_rows("최종 (조합 가)", name, final_dev)
        changed += changed_rows("최종 (조합 나)", name, alt_dev)

    lines = ["## 정답률: 고치기 전과 후", "", *accuracy_table(results), ""]
    lines += ["## 유형별 정답률", "", *type_table(results)]
    lines += ["## 글로 쓴 도구 호출의 턴 수 (3회 합계)", "", *written_table(results), ""]
    lines += ["## 조합 고르기 다시 보기 (수정용)", "", *selection_table(alt, results), ""]
    lines += [
        f"## 수정용에서 판정이 바뀐 건 ({len(changed)})",
        "",
        "| 단계 | 모델 | 회차 | id | 유형 | 발화 | 글로 쓴 도구 | 꼴 | 답 |",
        "|------|------|------|----|------|------|------|------|------|",
    ]
    for row in changed:
        answer = row["final_answer"].replace("\n", " ").replace("|", "\\|")
        lines.append(
            f"| {row['stage']} | {row['model']} | {row['run']} | {row['id']} | {row['type']} "
            f"| {row['utterance']} | {row['text_tool_call']} | {row['form']} | `{answer}` |"
        )
    print("\n".join(lines))

    if args.json:
        payload = {"results": results, "alt_dev": alt, "forms": list(FORMS)}
        Path(args.json).write_text(
            json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )
    if args.changed:
        with Path(args.changed).open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(changed[0]) if changed else ["id"])
            writer.writeheader()
            writer.writerows(changed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
