"""평가셋을 에이전트에 넣고 선택·실행된 도구, 인자, 소요시간을 기록한다.

    uv run python eval/run_eval.py --dataset eval/data/*.jsonl --model openai:gpt-4o-mini
    uv run python eval/run_eval.py --dataset eval/examples/sample.jsonl   # 연습용, 모델은 .env
    uv run python eval/run_eval.py --dataset eval/data/*.jsonl --repeat 3  # 같은 평가셋을 3번

--model 은 provider:model (openai | google | ollama). 생략하면 .env 의 LLM_PROVIDER, LLM_MODEL.
--repeat N 은 평가셋 전체를 N 번 돈다 (1회차 전체, 2회차 전체, ...). 기본 1.

출력
  eval/runs/<timestamp>_<model>.jsonl      한 줄에 한 건 (입력 + actual + 상태 + latency + run)
  eval/runs/<timestamp>_<model>.meta.json  모델, 평가셋, 반복 횟수, 커밋 해시 등 리포트에 적을 조건.
                                           모델 태그, 양자화 등급, 컨텍스트 길이, thinking 여부,
                                           장비 사양도 들어간다 (eval/run_info.py)
jsonl 을 score.py 에 넘긴다. 줄마다 run(회차, 1부터)이 있어 반복 실행도 한 파일에 담긴다.

도구는 tools/server.py 의 MCP 서버에 in-process 로 붙어서 부른다. 건마다 시뮬레이터를
초기 상태로 되돌리고 그 건의 state 를 덮어쓴다. 멀티턴은 turns 를 같은 대화에 순서대로 넣고
마지막 턴의 결과를 actual 로 남긴다.

다른 코드에서 쓸 때 (대시보드 등)
    async with agent_graph(llm) as graph:
        record = await run_case(graph, case, on_event=...)   # 한 건 실행
    row = eval.score.score_record(record)                    # 한 건 채점
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import re
import subprocess
import sys
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from langchain_core.messages import HumanMessage  # noqa: E402
from mcp import Client  # noqa: E402

from agent.graph import build_graph  # noqa: E402
from agent.llm import make_llm, resolve_model_id  # noqa: E402
from agent.mcp_tools import load_mcp_tools  # noqa: E402
from eval.run_info import hardware_info, model_info, ollama_loaded  # noqa: E402
from tools.server import mcp  # noqa: E402
from tools.server import state as server_state  # noqa: E402

RUNS_DIR = ROOT / "eval" / "runs"


def load_cases(paths: list[str], limit: int | None = None) -> list[dict]:
    """jsonl 여러 개를 읽는다. 파일 간 id 가 겹칠 수 있어서 건마다 file 을 붙인다."""
    cases = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                cases.append(json.loads(line) | {"file": Path(path).name})
    return cases[:limit] if limit else cases


@asynccontextmanager
async def agent_graph(llm):
    """MCP 서버에 in-process 로 붙은 에이전트 그래프. 나갈 때 시뮬레이터를 초기 상태로 되돌린다.

    async with agent_graph(llm) as graph:
        record = await run_case(graph, case)
    """
    try:
        async with Client(mcp) as client:
            yield build_graph(llm, await load_mcp_tools(client))
    finally:
        server_state.reset()


async def run_case(graph, case: dict, thread_id: str | None = None, on_event=None) -> dict:
    """한 건을 돌려 기록 한 줄을 만든다. 예외가 나도 기록으로 남긴다.

    문항이 잘못됐을 때(state 에 초기 상태에 없는 키, utt 와 turns 가 둘 다 없음)도
    그 건만 error 로 기록하고 멈추지 않는다.

    case 는 평가셋 한 줄(dict). graph 는 agent_graph() 로 얻는다.
    on_event 를 주면 노드가 끝날 때마다 {"turn": 턴 번호(0부터), "node": 노드 이름,
    "update": 그 노드가 바꾼 상태} 를 넘긴다 (동기·비동기 함수 모두 가능). 최종 기록은
    on_event 유무와 관계없이 같다.

    기록의 turn_results 는 턴별 [{turn, utterance, selected_tool, selected_args, executed_tool,
    outcome, code, tool_calls, corrected_args, text_tool_call, input_tokens, output_tokens,
    final_answer}].
    corrected_args 는 코드가 고쳐서 실행한 인자 [{arg, from, to}] (허용값의 대소문자),
    text_tool_call 은 모델이 도구 호출을 글로 쓴 경우 그 도구 이름이다 (실행하지 않는다).
    input_tokens · output_tokens 는 그 턴의 모델 응답이 알려 준 토큰 수다. 사용량을 주지 않는
    모델이면 None. actual 은 마지막 턴의 결과다.

    기록의 상태 스냅샷 (전체 상태 dict)
      state_initial  건의 state 를 덮어쓴 직후, 첫 턴 전
      state_before   마지막 턴 직전 (한 턴짜리면 state_initial 과 같다)
      state_after    마지막 턴이 끝난 뒤
    """
    turns = case.get("turns") or ([case["utt"]] if case.get("utt") else [])
    record = {"file": case.get("file", ""), "id": case["id"], "type": case["type"]}
    record |= {"expected": case["expected"], "turns": turns}
    server_state.reset()
    problem = None if turns else "no utterance: neither utt nor turns"
    try:
        for key, value in (case.get("state") or {}).items():
            server_state.set(key, value)
    except KeyError as error:
        problem = f"invalid state key: {error.args[0]}"
    if problem:
        # 문항 자체가 잘못된 건은 이 건만 실패로 남기고 다음 건으로 간다. 모델은 부르지 않는다
        server_state.reset()
        start = server_state.snapshot()
        return record | {
            "error": problem,
            "state_initial": start,
            "state_before": start,
            "state_after": start,
            "latencies": [],
            "turn_results": [],
            "actual": _actual(None),
        }
    record["state_initial"] = before = server_state.snapshot()
    thread_id = thread_id or f"{case['id']}:{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    latencies, turn_results, result = [], [], None
    try:
        for turn, utterance in enumerate(turns):
            before = server_state.snapshot()
            payload = {"messages": [HumanMessage(utterance)], "vehicle_state": before}
            started = time.perf_counter()
            result = await _run_turn(graph, payload, config, turn, on_event)
            latencies.append(round(time.perf_counter() - started, 3))
            turn_results.append(_turn_result(turn, utterance, result))
    except Exception as error:  # noqa: BLE001  API 오류 등. 그 건만 실패로 남긴다
        record["error"] = f"{type(error).__name__}: {error}"
        result = None
    return record | {
        "latencies": latencies,
        "state_before": before,
        "state_after": server_state.snapshot(),
        "turn_results": turn_results,
        "actual": _actual(result),
    }


def _turn_result(turn: int, utterance: str, result: dict) -> dict:
    """한 턴의 기록. 중간 턴에서 무엇을 골랐고 무엇이 실행됐는지 남긴다."""
    trace = result["trace"]
    call = result.get("tool_call") or {}
    usage = result.get("usage") or {}
    return {
        "turn": turn,
        "utterance": utterance,
        "selected_tool": trace["selected_tool"],
        "selected_args": call.get("args"),
        "executed_tool": trace["executed_tool"],
        "outcome": trace["outcome"],
        "code": trace["code"],
        # 모델이 한 턴에 낸 도구 호출 전부. 2개 이상이어도 실행된 것은 첫 번째뿐이다
        "tool_calls": result.get("tool_calls") or [],
        # 코드가 정식 값으로 고친 인자. from 이 모델이 낸 값, to 가 실행에 쓴 값이다
        "corrected_args": result.get("corrected_args") or [],
        # 모델이 도구 호출을 글로 썼으면 그 도구 이름. 실행되지 않았다
        "text_tool_call": result.get("text_tool_call"),
        "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"),
        "final_answer": result.get("final_answer", ""),
    }


async def _run_turn(graph, payload: dict, config: dict, turn: int, on_event) -> dict:
    """한 턴을 돌리고 그래프의 최종 상태를 돌려준다."""
    if on_event is None:
        return await graph.ainvoke(payload, config)
    async for chunk in graph.astream(payload, config, stream_mode="updates"):
        for node, update in chunk.items():
            handled = on_event({"turn": turn, "node": node, "update": update})
            if inspect.isawaitable(handled):
                await handled
    return (await graph.aget_state(config)).values


def _actual(result: dict | None) -> dict:
    """마지막 턴의 결과. tool 은 실제로 실행된 도구 (검증에서 막혔거나 되물었으면 None)."""
    if result is None:
        return {"tool": None, "args": None, "ask": False, "outcome": "error", "code": None}
    trace = result["trace"]
    call = result.get("tool_call") or {}
    executed = trace["executed_tool"]
    return {
        "tool": executed,
        "args": call.get("args") if executed else None,
        "ask": trace["outcome"] == "asked",
        "outcome": trace["outcome"],
        "code": trace["code"],
        "selected_tool": trace["selected_tool"],
        "selected_args": call.get("args"),
        "final_answer": result.get("final_answer", ""),
    }


async def run_cases(llm, cases: list[dict], on_record=None, repeat: int = 1) -> list[dict]:
    """모든 건을 순서대로 돌린다 (latency 를 재려고 동시에 돌리지 않는다).

    repeat 가 2 이상이면 평가셋 전체를 그만큼 되풀이한다. 기록마다 run(회차, 1부터)을 붙인다.
    on_record 에는 전체 실행에서의 순번(0부터)과 기록을 넘긴다.
    """
    records = []
    async with agent_graph(llm) as graph:
        for run in range(1, repeat + 1):
            for index, case in enumerate(cases):
                # 회차마다 대화를 새로 시작한다. 같은 thread_id 를 쓰면 앞 회차의 대화가 이어진다
                thread_id = f"{run}:{index}:{case['id']}"
                record = await run_case(graph, case, thread_id=thread_id) | {"run": run}
                records.append(record)
                if on_record:
                    on_record(len(records) - 1, record)
    return records


def _git_commit() -> str:
    done = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() or "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description="평가셋을 에이전트에 넣고 결과를 기록한다")
    parser.add_argument("--dataset", required=True, nargs="+", help="평가셋 jsonl (여러 개 가능)")
    parser.add_argument("--model", default=None, help="provider:model. 생략하면 .env 에서")
    parser.add_argument("--limit", type=int, default=None, help="앞에서부터 N 건만")
    parser.add_argument("--repeat", type=int, default=1, help="평가셋 전체를 N 번 실행 (기본 1)")
    parser.add_argument("--out", default=None, help="결과 jsonl 경로 (기본: eval/runs/ 아래)")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat 는 1 이상이어야 한다")

    load_dotenv(ROOT / ".env")
    model_id = resolve_model_id(args.model)
    llm = make_llm(model_id)
    cases = load_cases(args.dataset, args.limit)

    started = datetime.now()
    stem = f"{started:%Y%m%d_%H%M%S}_{re.sub(r'[^A-Za-z0-9._-]+', '-', model_id)}"
    out = Path(args.out) if args.out else RUNS_DIR / f"{stem}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)

    total = len(cases) * args.repeat

    def progress(index: int, record: dict) -> None:
        actual = record["actual"]
        shown = actual["tool"] or actual.get("selected_tool") or "-"
        lap = f" {record['run']}회차" if args.repeat > 1 else ""
        print(
            f"[{index + 1}/{total}]{lap} {record['id']:14} {actual['outcome']:9} {shown}",
            flush=True,
        )

    with out.open("w", encoding="utf-8") as file:

        def write(index: int, record: dict) -> None:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
            progress(index, record)

        records = asyncio.run(run_cases(llm, cases, on_record=write, repeat=args.repeat))

    info = model_info(model_id)
    if "ollama" in info:
        # 실행 직후라 모델이 아직 올라가 있다. 메모리 사용량과 실제 컨텍스트 길이를 남긴다
        info["ollama"]["loaded"] = ollama_loaded(info["model_tag"])
    meta = {
        "model": model_id,
        "temperature": 0,
        **info,
        "datasets": sorted({case["file"] for case in cases}),
        "cases": len(cases),
        "repeat": args.repeat,
        "records": len(records),
        "errors": sum("error" in record for record in records),
        "commit": _git_commit(),
        "started_at": started.isoformat(timespec="seconds"),
        "seconds": round((datetime.now() - started).total_seconds(), 1),
        "hardware": hardware_info(),
    }
    out.with_suffix(".meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"\n{len(records)}건 기록: {shown}")
    print(f"채점: uv run python eval/score.py {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
