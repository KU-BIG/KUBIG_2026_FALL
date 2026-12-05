"""eval/run_eval.py: 한 건의 state 가 잘못돼도 전체 실행이 멈추지 않는다."""

from __future__ import annotations

import asyncio

from eval.run_eval import run_cases
from eval.score import score_record
from tests.test_graph import RANGE_TOOL, ScriptedChatModel, required_rule, tool_call
from tools.server import state as server_state

ARG, RULE = required_rule(RANGE_TOOL)
HIGH = RULE["maximum"]
GOOD = {"utt": "끝까지", "expected": {"tool": RANGE_TOOL, "args": {ARG: HIGH}}, "type": "direct"}


def test_bad_state_fails_only_that_case():
    cases = [
        GOOD | {"id": "media_001", "file": "t.jsonl"},
        GOOD | {"id": "media_002", "file": "t.jsonl", "state": {"Vehicle.Nope": 1}},
        GOOD | {"id": "media_003", "file": "t.jsonl"},
    ]
    # 모델은 정상인 두 건에서만 불린다
    model = ScriptedChatModel(responses=[tool_call(RANGE_TOOL, {ARG: HIGH})])

    records = asyncio.run(run_cases(model, cases))

    assert [record["id"] for record in records] == ["media_001", "media_002", "media_003"]
    assert len(model.seen) == 2
    good, bad, after = records
    assert "error" not in good and "error" not in after
    assert good["actual"]["outcome"] == after["actual"]["outcome"] == "executed"
    assert bad["error"] == "invalid state key: Vehicle.Nope"
    assert bad["actual"]["outcome"] == "error"
    assert bad["latencies"] == []
    assert bad["state_initial"] == bad["state_before"] == bad["state_after"]
    assert bad["state_initial"] == type(server_state)().snapshot()  # 반쯤 덮어쓴 상태가 남지 않는다
    rows = [score_record(record) for record in records]
    assert [row["arg_ok"] for row in rows] == [True, False, True]
