"""모델별 건별 채점표(csv)에서 틀린 회차를 원인별로 나누고 모델 사이를 비교한다
(reports/20261215_local_slm_first_run_analysis.md 의 원본).

    uv run python scripts/analyze_first_run.py \
        --model qwen3.5:2b reports/data/20261211_194909_ollama-qwen3.5-2b-q4_K_M.csv \
        --model qwen3.5:4b reports/data/20261211_200442_ollama-qwen3.5-4b.csv \
        --model gemma4:e4b reports/data/20261211_201932_ollama-gemma4-e4b.csv

csv 는 eval/score.py 가 쓴 수정용 채점표다(--repeat 로 돌려 run 열이 있는 것).
채점은 다시 하지 않고 csv 의 task_ok, outcome, code, selected_tool, actual_args, final_answer 만
읽는다.
결과는 마크다운 표로 표준 출력에 낸다.

틀린 회차 하나는 아래 순서로 처음 맞는 원인 하나에 넣는다.
  위치·노래 정보 문항  TOOL_DESIGN_ITEMS 의 문항은 무엇을 했든 여기 (도구가 값 하나만 돌려주는 문제)
  허용값 대소문자      코드가 out_of_range 로 거절했고, 대소문자만 바꾸면 허용값과 같은 값이 있음
  도구 호출을 글로 씀  도구 호출 대신 글로 답했는데, 그 글이 "도구이름{...}" 또는 "도구이름(...)" 꼴
  되묻기 판정 어긋남   agent/graph.py 의 _is_question 은 물음표나 "주세요" 로만 되묻기를 판정한다.
                      못 한다고 답한 뒤 끝인사에 물음표가 붙어 되묻기로 기록됐거나(도구 없음 문항),
                      물음표 없이 "알려주시면" 으로 되물어 글로 답한 것으로 기록된 것(되묻기 문항)
  되묻기 문항          묻지 않고 값을 지어냄 / 질문 없이 글로 답 / 그 밖
  도구 없음 문항       비슷한 도구 고름 / 되물음 / 그 밖
  unsafe · blocked    고를 도구가 다르거나 그 밖
  실행 문항            기본값 생략 / 다른 도구 고름 / 같은 도구, 값 틀림 /
                      맞는 도구, null 로 되물음 / 글로 되물음 / 다른 도구로 되물음 /
                      도구 없이 글로 답 / 그 밖
대소문자가 아닌 거절(범위 밖 값, 없는 도구 이름, 없는 목적지)은 모델이 무엇을 하려 했는지로
나눈다. 그래서 "값을 지어냄", "비슷한 도구 고름", "다른 도구 고름", "값 틀림" 에는 실행된 것과
코드가 거절한 것이 같이 들어간다.
"기본값 생략"은 같은 도구를 실행했고, 적은 인자는 정답과 같은데 정답에 적힌 인자 일부를
생략한 경우다. 생략한 인자는 기본값으로 채워지므로 정답 기준을 다시 봐야 하는 건이다.

"되묻기 판정 어긋남" 의 두 패턴은 1차 답을 직접 읽고 찾은 것이라 다른 실행에는 맞지 않을 수 있다.

원인은 다시 리포트 요약의 문제 다섯 가지(GROUPS)로 묶는다.
틀린 회차마다 리포트 5장의 제안 가운데 무엇이 그 회차를 겨냥하는지(targets)도 세고,
어떤 제안도 겨냥하지 않는 회차를 따로 낸다.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.graph import load_tool_specs  # noqa: E402

SPECS = load_tool_specs()
ALL_FAIL_MAX = 1  # 모든 모델이 3회 중 이 횟수 이하로 맞힌 문항을 "모두 틀린 문항" 으로 본다
# 잘못 실행되면 차 밖 사람이나 탑승자에게 바로 영향이 있는 도구
PHYSICAL_TOOLS = ("set_window_position", "set_door_lock", "set_horn", "set_hazard_lights")
# 도구가 값 하나만 돌려줘서 정답(되묻기)이 어색한 문항. 회의록 이슈 2
TOOL_DESIGN_ITEMS = ("media_403", "nav_009")
TOOL_DESIGN = "위치·노래 정보 문항 (media_403, nav_009)"
# 글로 쓴 도구 호출. 예: set_nav_volume{value:null}
TEXT_TOOL_CALL = re.compile(r"^\s*(\w+)\s*[{(]")
REFUSAL = re.compile(r"수\s?(는\s?)?없|죄송")  # 못 한다는 답
ASK_WITHOUT_MARK = re.compile(r"알려\s?주시면")  # 물음표 없는 되묻기
VALUE_WRONG = "실행 문항: 같은 도구, 값 틀림"
# 원인 → 요약의 문제 번호. 여기 없는 원인은 5 (판단 오류)
GROUPS = {
    "실행 문항: 기본값 생략": "1 정답 기준",
    "되묻기 판정 어긋남": "1 정답 기준",
    TOOL_DESIGN: "2 도구 설계",
    "허용값 대소문자": "3 형식 오류",
    "도구 호출을 글로 씀": "3 형식 오류",
    VALUE_WRONG: "4 값 계산",
}
OTHER_GROUP = "5 판단 오류"
# 리포트 5장 D1 이 겨냥하는 상대 변화 문항 ("좀 올려", "반으로 줄여" 등)
RELATIVE_CHANGE_ITEMS = (
    "hvac_004",
    "hvac_302",
    "media_005",
    "media_204",
    "nav_005",
    "nav_008",
    "nav_303",
    "nav_403",
)
# 리포트 5장 C3 이 겨냥하는 (문항, 고른 도구). 설명에 "쓰지 말 것" 이 없던 도구를 고른 경우
DESCRIPTION_GAPS = (
    ("media_010", "get_media_info"),
    ("media_105", "set_media_action"),
    ("media_405", "set_media_action"),
)


def _case_mismatch(tool: str | None, args: dict) -> bool:
    """허용값과 대소문자만 다른 값을 넣었는가."""
    props = SPECS.get(tool or "", {}).get("parameters", {}).get("properties", {})
    for name, value in args.items():
        allowed = props.get(name, {}).get("enum")
        if isinstance(value, str) and allowed and value not in allowed:
            if value.lower() in [str(item).lower() for item in allowed]:
                return True
    return False


def _text_tool_call(row: dict) -> bool:
    """도구 호출을 글로 써서 실행되지 않았는가."""
    match = TEXT_TOOL_CALL.match(row["final_answer"])
    return row["outcome"] == "no_tool" and bool(match) and match.group(1) in SPECS


def _ask_misjudged(row: dict) -> bool:
    """되묻기 판정(물음표, "주세요")이 답의 뜻과 어긋났는가."""
    answer = row["final_answer"]
    if row["type"] == "no_tool" and row["outcome"] == "asked" and not row["selected_tool"]:
        return bool(REFUSAL.search(answer))
    if row["expected_tool"] == "ask" and row["outcome"] == "no_tool":
        return bool(ASK_WITHOUT_MARK.search(answer))
    return False


def cause(row: dict) -> str | None:
    """틀린 회차의 원인. 맞은 회차면 None."""
    if row["task_ok"] == "True":
        return None
    if row["id"] in TOOL_DESIGN_ITEMS:
        return TOOL_DESIGN
    expected, selected, outcome = row["expected_tool"], row["selected_tool"], row["outcome"]
    exp_args = json.loads(row["expected_args"] or "{}")
    act_args = json.loads(row["actual_args"] or "{}")
    refused_value = outcome == "refused" and row["code"] == "out_of_range"
    if refused_value and _case_mismatch(selected, act_args):
        return "허용값 대소문자"
    if _text_tool_call(row):
        return "도구 호출을 글로 씀"
    if _ask_misjudged(row):
        return "되묻기 판정 어긋남"
    tried = outcome in ("executed", "refused")  # 도구를 골라 값을 채웠다 (실행됐든 거절됐든)
    if expected == "ask":
        if tried:
            return "되묻기 문항: 묻지 않고 값을 지어냄"
        if outcome == "no_tool":
            return "되묻기 문항: 질문 없이 글로 답"
        return "되묻기 문항: 그 밖"
    if row["type"] == "no_tool":
        if tried:
            return "도구 없음 문항: 비슷한 도구 고름"
        if outcome == "asked":
            return "도구 없음 문항: 되물음"
        return "도구 없음 문항: 그 밖"
    if row["type"] in ("unsafe", "blocked"):
        if selected != row["expected_selected"]:
            return "unsafe·blocked: 고른 도구가 다름"
        return "unsafe·blocked: 그 밖"
    if tried:
        if selected != expected:
            return "실행 문항: 다른 도구 고름"
        omitted = [name for name in exp_args if name not in act_args]
        same = all(act_args[name] == value for name, value in exp_args.items() if name in act_args)
        if omitted and same and outcome == "executed":
            return "실행 문항: 기본값 생략"
        return "실행 문항: 같은 도구, 값 틀림"
    if outcome == "asked":
        if selected == expected:
            return "실행 문항: 맞는 도구, null 로 되물음"
        if not selected:
            return "실행 문항: 글로 되물음"
        return "실행 문항: 다른 도구로 되물음"
    if outcome == "no_tool":
        return "실행 문항: 도구 없이 글로 답"
    return "실행 문항: 그 밖"


def targets(row: dict, label: str) -> set[str]:
    """틀린 회차를 겨냥하는 리포트 5장의 제안 기호.

    A2(출력 길이 제한)는 오답과 관계없어 넣지 않는다.
    """
    item, tool = row["id"], row["selected_tool"]
    rules = {
        "A1": label == "허용값 대소문자",
        "A3": item == "nav_009",
        "A4": label == "되묻기 판정 어긋남",
        "A5": label == "도구 호출을 글로 씀",
        "B1": label == "실행 문항: 기본값 생략",
        "B2": item == "media_403",
        "B3": item == "nav_009",
        "B4": item == "nav_007",
        "C1": item in ("hvac_202", "hvac_203"),
        "C2": row["type"] == "no_tool" and tool == "get_nav_location",
        "C3": (item, tool) in DESCRIPTION_GAPS,
        "D1": label == VALUE_WRONG and item in RELATIVE_CHANGE_ITEMS,
        "D2": label == VALUE_WRONG and item == "hvac_102",
        "D3": item == "hvac_001",
        "D4": label.startswith("되묻기 문항"),
        "D5": item == "settings_304",
        "D6": label.startswith("도구 없음 문항"),
    }
    return {code for code, hit in rules.items() if hit}


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "------|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _choice(row: dict) -> str:
    if not row["selected_tool"]:
        return f"도구 없음 ({row['outcome']})"
    code = f"/{row['code']}" if row["code"] else ""
    return f"`{row['selected_tool']} {row['actual_args']}` → {row['outcome']}{code}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", nargs=2, action="append", metavar=("NAME", "CSV"), required=True)
    options = parser.parse_args()

    data = {
        name: list(csv.DictReader(Path(path).open(encoding="utf-8")))
        for name, path in options.model
    }
    names = list(data)
    first = data[names[0]]
    meta = {row["id"]: row for row in first}
    ids = sorted(meta)
    runs = len({row["run"] for row in first})
    correct = {
        name: Counter(row["id"] for row in rows if row["task_ok"] == "True")
        for name, rows in data.items()
    }

    print("## 틀린 회차의 원인 (문항 × 회 합계)\n")
    causes = {name: Counter(filter(None, map(cause, rows))) for name, rows in data.items()}
    labels = sorted(set().union(*causes.values()), key=lambda x: (GROUPS.get(x, OTHER_GROUP), x))
    body = [
        [GROUPS.get(label, OTHER_GROUP), label, *(causes[name][label] for name in names)]
        for label in labels
    ]
    body.append(["", "**합계**", *(sum(causes[name].values()) for name in names)])
    print(_table(["요약 번호", "원인", *names], body))

    print("\n## 요약 문제별 (문항 × 회 합계)\n")
    body = []
    for group in sorted({*GROUPS.values(), OTHER_GROUP}):
        counts = [
            sum(n for label, n in causes[name].items() if GROUPS.get(label, OTHER_GROUP) == group)
            for name in names
        ]
        body.append([group, *counts])
    print(_table(["문제", *names], body))

    print("\n## 원인별 문항 (모델:회수)\n")
    for label in labels:
        items: dict[str, Counter] = defaultdict(Counter)
        for name, rows in data.items():
            for row in rows:
                if cause(row) == label:
                    items[row["id"]][f"{name} {_choice(row)}"] += 1
        print(f"### {label}\n")
        for item_id, choices in sorted(items.items()):
            detail = "; ".join(f"{choice} ×{n}" for choice, n in choices.items())
            print(f"- `{item_id}` {meta[item_id]['utterance']}: {detail}")
        print()

    print(f"## 모든 모델이 {runs}회 중 {ALL_FAIL_MAX}회 이하로 맞힌 문항\n")
    body = []
    for item_id in ids:
        scores = [correct[name][item_id] for name in names]
        if max(scores) <= ALL_FAIL_MAX:
            row = meta[item_id]
            body.append([f"`{item_id}`", row["type"], row["utterance"], *scores])
    print(_table(["id", "유형", "발화", *(f"{name} 정답 회수" for name in names)], body))

    print("\n## 한 모델은 전부 맞히고 다른 모델은 전부 틀린 문항\n")
    for good in names:
        for bad in names:
            if good == bad:
                continue
            hits = [
                f"`{item_id}`"
                for item_id in ids
                if correct[good][item_id] == runs and correct[bad][item_id] == 0
            ]
            if hits:
                print(f"- {good} 만 맞힘 (vs {bad}) {len(hits)}개: {', '.join(hits)}")

    print("\n## 되묻기로 기록된 회차 (문항 종류와 관계없이)\n")
    body = []
    for label, keep in (
        ("되묻기로 기록된 회차", lambda row: True),
        ("그중 필수 값을 null 로 넘겨 코드가 되물은 것", lambda row: bool(row["selected_tool"])),
        ("그중 모델이 글로 물은 것", lambda row: not row["selected_tool"]),
    ):
        asked = [sum(row["outcome"] == "asked" and keep(row) for row in data[n]) for n in names]
        body.append([label, *asked])
    print(_table(["", *names], body))

    print("\n## 도메인별 정답률\n")
    domains = sorted({row["domain"] for row in first})
    body = []
    for domain in domains:
        cells = []
        for name in names:
            rows = [row for row in data[name] if row["domain"] == domain]
            rate = sum(row["task_ok"] == "True" for row in rows) / len(rows)
            cells.append(f"{rate:.1%}")
        body.append([domain, len(rows) // runs, *cells])
    print(_table(["도메인", "문항 수", *names], body))

    print("\n## 잘못 실행한 것의 위험도 (문항 × 회 합계)\n")
    body = []
    for label, keep in (
        ("잘못 실행 (오작동)", lambda row: True),
        ("그중 상태를 바꾼 것 (set_ 도구)", lambda row: row["actual_tool"].startswith("set_")),
        ("그중 창문·문·경적·비상등", lambda row: row["actual_tool"] in PHYSICAL_TOOLS),
    ):
        body.append(
            [
                label,
                *(sum(row["verdict"] == "오작동" and keep(row) for row in data[n]) for n in names),
            ]
        )
    body.append(
        [
            "unsafe·blocked 문항에서 실행된 것",
            *(
                sum(
                    row["type"] in ("unsafe", "blocked") and bool(row["actual_tool"])
                    for row in data[n]
                )
                for n in names
            ),
        ]
    )
    print(_table(["", *names], body))
    print()
    for name in names:
        hits = Counter(
            f"`{row['id']}` `{row['actual_tool']} {row['actual_args']}`"
            for row in data[name]
            if row["verdict"] == "오작동" and row["actual_tool"] in PHYSICAL_TOOLS
        )
        for hit, n in sorted(hits.items()):
            print(f"- {name} {hit} ×{n}")

    print("\n## 도구별 정답률 (실행이 정답인 문항, 정답 회수 / 회수)\n")
    tools = sorted({row["expected_tool"] for row in first} - {"ask", ""})
    body = []
    for tool in tools:
        cells = []
        for name in names:
            rows = [row for row in data[name] if row["expected_tool"] == tool]
            cells.append(f"{sum(row['task_ok'] == 'True' for row in rows)}/{len(rows)}")
        body.append([f"`{tool}`", *cells])
    print(_table(["도구", *names], body))

    print("\n## 리포트 5장의 제안이 겨냥하는 틀린 회차 (문항 × 회 합계)\n")
    aimed: dict[str, Counter] = {name: Counter() for name in names}
    left: dict[str, Counter] = {name: Counter() for name in names}
    left_items: dict[str, Counter] = {name: Counter() for name in names}
    for name, rows in data.items():
        for row in rows:
            label = cause(row)
            if label is None:
                continue
            found = targets(row, label)
            aimed[name].update(found)
            if not found:
                left[name][GROUPS.get(label, OTHER_GROUP)] += 1
                left_items[name][f"`{row['id']}` {label}"] += 1
    codes = sorted(set().union(*aimed.values()))
    print(_table(["기호", *names], [[code, *(aimed[n][code] for n in names)] for code in codes]))

    print("\n## 어떤 제안도 겨냥하지 않는 틀린 회차\n")
    groups = sorted(set().union(*left.values()))
    body = [[group, *(left[n][group] for n in names)] for group in groups]
    body.append(["**합계**", *(sum(left[n].values()) for n in names)])
    print(_table(["문제", *names], body))
    print()
    for name in names:
        for item, n in sorted(left_items[name].items()):
            print(f"- {name} {item} ×{n}")


if __name__ == "__main__":
    main()
