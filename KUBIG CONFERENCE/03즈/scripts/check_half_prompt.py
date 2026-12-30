"""반값 규칙 수정 전후를 동일한 문항으로 비교한다. 기존 로컬 키를 사용한다."""

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

import agent.graph as graph_module  # noqa: E402
from agent.llm import make_llm  # noqa: E402
from agent.prompts import SYSTEM  # noqa: E402
from eval.run_eval import run_cases  # noqa: E402
from eval.score import score_record  # noqa: E402


async def main():
    old_source = subprocess.check_output(
        ["git", "show", "4fa202df319de251196ab628419285654daa8639:agent/prompts.py"],
        cwd=ROOT,
        encoding="utf-8",
    )
    namespace = {}
    exec(compile(old_source, "old_prompts.py", "exec"), namespace)
    cases = []
    for filename, ids in [
        ("nav.jsonl", {"nav_005", "nav_016"}),
        ("media_cross_yunseo.jsonl", {"media_204"}),
        ("settings.jsonl", {"settings_007"}),
    ]:
        for line in (ROOT / "eval/data" / filename).read_text(encoding="utf-8").splitlines():
            case = json.loads(line)
            if case["id"] in ids:
                cases.append(case | {"file": filename})
    results = {}
    try:
        for version, prompt in [("before", namespace["SYSTEM"]), ("after", SYSTEM)]:
            graph_module.SYSTEM = prompt
            records = await run_cases(make_llm("openai:gpt-4o-mini"), cases)
            results[version] = [score_record(record) for record in records]
    finally:
        graph_module.SYSTEM = SYSTEM
    output = ROOT / "reports/data/half_prompt_comparison.json"
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for version, rows in results.items():
        for row in rows:
            print(version, row["id"], row["actual_args"], row["arg_ok"], row["outcome"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    args = parser.parse_args()
    load_dotenv(args.env_file)
    asyncio.run(main())
