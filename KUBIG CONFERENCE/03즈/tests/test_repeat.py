"""반복 실행(run_eval.py --repeat)과 그 채점. 모델은 부르지 않는다."""

from __future__ import annotations

import asyncio
import csv
import json
import sys

import pytest

import eval.run_eval as run_eval
import eval.score as score
from eval.run_eval import run_cases
from eval.score import run_numbers, score_record, summarize_repeats, to_markdown_repeats
from tests.test_eval import ASK_CASE, CASES, NO_TOOL_CASE, fake_record
from tests.test_graph import RANGE_TOOL, ScriptedChatModel, required_rule, tool_call

ARG, RULE = required_rule(RANGE_TOOL)
DIRECT_CASE = CASES[0]


def test_repeat_runs_the_whole_set_each_time_in_a_fresh_conversation():
    cases = [ASK_CASE | {"file": "t.jsonl"}, DIRECT_CASE | {"file": "t.jsonl"}]
    replies = [tool_call(RANGE_TOOL, {ARG: None}), tool_call(RANGE_TOOL, {ARG: RULE["maximum"]})]
    model = ScriptedChatModel(responses=replies)
    seen_indexes = []

    records = asyncio.run(
        run_cases(model, cases, on_record=lambda i, _: seen_indexes.append(i), repeat=3)
    )

    assert [record["run"] for record in records] == [1, 1, 2, 2, 3, 3]
    assert [record["id"] for record in records] == [ASK_CASE["id"], DIRECT_CASE["id"]] * 3
    assert seen_indexes == [0, 1, 2, 3, 4, 5]
    assert [record["actual"]["outcome"] for record in records] == ["asked", "executed"] * 3
    # 회차가 바뀌어도 앞 회차의 대화가 이어지지 않는다: 모델이 받는 메시지 수가 같다
    assert len(model.seen) == 6
    assert len({len(messages) for messages in model.seen[0::2]}) == 1
    # 앞 회차에서 바뀐 상태가 다음 회차로 새지 않는다
    assert records[1]["state_initial"] == records[3]["state_initial"] == records[5]["state_initial"]


def test_without_repeat_every_record_is_run_1():
    model = ScriptedChatModel(responses=[tool_call(RANGE_TOOL, {ARG: RULE["maximum"]})])

    records = asyncio.run(run_cases(model, [DIRECT_CASE | {"file": "t.jsonl"}]))

    assert [record["run"] for record in records] == [1]


def test_run_eval_main_writes_runs_and_repeat_count(tmp_path, monkeypatch, capsys):
    dataset = tmp_path / "set.jsonl"
    dataset.write_text(json.dumps(DIRECT_CASE, ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    model = ScriptedChatModel(responses=[tool_call(RANGE_TOOL, {ARG: RULE["maximum"]})])
    monkeypatch.setattr(run_eval, "load_dotenv", lambda *_: None)
    monkeypatch.setattr(run_eval, "resolve_model_id", lambda _: "fake:model")
    monkeypatch.setattr(run_eval, "make_llm", lambda _: model)
    argv = ["run_eval.py", "--dataset", str(dataset), "--repeat", "2", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)

    assert run_eval.main() == 0

    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [line["run"] for line in lines] == [1, 2]
    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert (meta["cases"], meta["repeat"], meta["records"]) == (1, 2, 2)
    assert "2회차" in capsys.readouterr().out


def repeated_records() -> list[dict]:
    """세 문항을 3회. 되묻기 문항만 2회차에서 틀리고, 실행 문항은 매번 틀린다."""
    outcomes = {1: ("asked", "no_tool"), 2: ("no_tool", "no_tool"), 3: ("asked", "no_tool")}
    records = []
    for run, (ask_outcome, idle) in outcomes.items():
        records.append(fake_record(ASK_CASE, ask_outcome, run=run))
        records.append(fake_record(NO_TOOL_CASE, idle, run=run))
        records.append(fake_record(DIRECT_CASE, idle, run=run))
    return records


def test_repeat_summary_has_mean_min_max_and_unstable_cases():
    records = repeated_records()
    rows = [score_record(record) for record in records]

    summary = summarize_repeats(records, rows)

    assert summary["runs"] == [1, 2, 3]
    assert summary["cases"] == 3
    for metric in ("tool_acc", "arg_acc", "task_success"):
        spread = summary["overall"][metric]
        assert spread["values"] == pytest.approx([2 / 3, 1 / 3, 2 / 3])
        assert spread["mean"] == pytest.approx(5 / 9)
        assert (spread["min"], spread["max"]) == pytest.approx((1 / 3, 2 / 3))
    # 유형별 표는 회차 평균
    asks = summary["by_type"]["missing_arg"]
    assert asks["n"] == 1
    assert asks["task_success"]["mean"] == pytest.approx(2 / 3)
    assert (asks["task_success"]["min"], asks["task_success"]["max"]) == (0.0, 1.0)
    assert summary["by_type"]["no_tool"]["tool_acc"]["mean"] == 1.0
    assert summary["by_type"]["direct"]["tool_acc"]["mean"] == 0.0
    # 갈린 문항은 되묻기 문항 하나, 매번 틀린 문항은 실행 문항 하나
    assert [next(iter(r.values()))["id"] for r in summary["unstable"]] == [ASK_CASE["id"]]
    unstable = summary["unstable"][0]
    assert [unstable[run]["tool_ok"] for run in (1, 2, 3)] == [True, False, True]
    assert [r[1]["id"] for r in summary["always_wrong"]] == [DIRECT_CASE["id"]]
    assert summary["errors"] == [0, 0, 0]
    # 기준선은 문항 수 기준이라 회차를 합치지 않는다
    assert summary["baselines"]["아무것도 안 함"]["n"] == 3


def test_repeat_markdown_lists_runs_and_split_cases():
    records = repeated_records()
    records[5] = fake_record(DIRECT_CASE, "error", error="APIError: boom", latencies=[], run=2)
    rows = [score_record(record) for record in records]

    markdown = to_markdown_repeats("test", summarize_repeats(records, rows), {"cases": 3})

    assert markdown.startswith("# 채점 결과: test (3회 반복)")
    assert "| tool_acc | 55.6% | 33.3% | 66.7% | 66.7%, 33.3%, 66.7% |" in markdown
    assert "| 실행 오류 (회차별) | 0, 1, 0 (합 1) |" in markdown
    assert f"2회차 test.jsonl:{DIRECT_CASE['id']}" in markdown
    by_type = markdown.split("## 유형별 (회차 평균)")[1].split("## ")[0]
    assert "| missing_arg | 1 | 66.7% | 66.7% | 66.7% | 0.0% ~ 100.0% |" in by_type
    split = markdown.split("## 회차마다 결과가 갈린 문항 (1)")[1].split("## ")[0]
    assert "| 1회차 | 2회차 | 3회차 |" in split
    assert f"| {ASK_CASE['id']} | missing_arg |" in split
    assert "| 정답 | 응답 방식 오류: - → no_tool | 정답 |" in split
    always = markdown.split("## 모든 회차에서 틀린 건 (1)")[1].split("## ")[0]
    assert DIRECT_CASE["id"] in always and ASK_CASE["id"] not in always
    assert markdown.rstrip().split("## ")[-1].startswith("모든 회차에서 틀린 건")


def write_run(path, records: list[dict]) -> None:
    lines = [json.dumps(record, ensure_ascii=False) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_score(monkeypatch, capsys, run, out) -> tuple[str, list[dict]]:
    monkeypatch.setattr(sys, "argv", ["score.py", str(run), "--out", str(out)])
    assert score.main() == 0
    with out.open(encoding="utf-8", newline="") as file:
        return capsys.readouterr().out, list(csv.DictReader(file))


def test_score_main_keeps_the_old_format_for_a_single_run(tmp_path, monkeypatch, capsys):
    """run 이 없는 옛 기록과 --repeat 없이 돌린 기록(run 1)은 지금까지와 같은 요약이 나온다."""
    old = [fake_record(ASK_CASE, "asked"), fake_record(DIRECT_CASE, "no_tool")]
    new = [record | {"run": 1} for record in old]
    assert run_numbers(old) == run_numbers(new) == [1]
    write_run(tmp_path / "old.jsonl", old)
    write_run(tmp_path / "new.jsonl", new)

    old_out, old_csv = run_score(monkeypatch, capsys, tmp_path / "old.jsonl", tmp_path / "old.csv")
    new_out, new_csv = run_score(monkeypatch, capsys, tmp_path / "new.jsonl", tmp_path / "new.csv")

    rows = [score_record(record) for record in old]
    expected = score.to_markdown("old", score.summarize(old, rows), rows)
    assert old_out.startswith(expected)
    assert new_out.replace("new", "old").startswith(expected)
    assert "회 반복" not in old_out and "## 틀린 건 (1)" in old_out
    assert "run" not in old_csv[0] and "run" not in new_csv[0]
    assert old_csv == new_csv


def test_score_main_reports_repeats(tmp_path, monkeypatch, capsys):
    write_run(tmp_path / "rep.jsonl", repeated_records())

    out, table = run_score(monkeypatch, capsys, tmp_path / "rep.jsonl", tmp_path / "rep.csv")

    assert out.startswith("# 채점 결과: rep (3회 반복)")
    assert "## 회차마다 결과가 갈린 문항 (1)" in out
    assert [row["run"] for row in table] == ["1"] * 3 + ["2"] * 3 + ["3"] * 3
    assert len(table) == 9
