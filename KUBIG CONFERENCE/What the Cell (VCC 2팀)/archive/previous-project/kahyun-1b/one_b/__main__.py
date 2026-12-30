from __future__ import annotations

import argparse
import csv
import importlib
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import sys
import numpy as np

from .experiment import compare
from .synthetic import SyntheticBackend


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description="1B: paired one-round inhibition-assumption comparison")
    p.add_argument("--backend", default="synthetic", help="synthetic or module:factory; factory accepts seed=...")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    p.add_argument("--strengths", nargs="+", type=float, default=[.2, .5, .8, 1.0])
    p.add_argument("--n-new", type=int, default=32)
    p.add_argument("--backend-config", type=Path, help="JSON object of extra factory keyword arguments")
    p.add_argument("--out", type=Path, default=Path("results/one_b"))
    args = p.parse_args()
    if args.n_new < 1 or not all(0 < r <= 1 for r in args.strengths):
        p.error("n-new must be positive; strengths must be fractions in (0, 1]")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.strengths)) != len(args.strengths):
        p.error("Duplicate seeds/strengths would duplicate case IDs")
    backend_config = json.loads(args.backend_config.read_text(encoding='utf-8')) if args.backend_config else {}
    if not isinstance(backend_config, dict) or {'seed', 'work_dir'} & backend_config.keys():
        p.error("backend-config must be an object without reserved seed/work_dir keys")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        p.error("Output directory must be empty; preserve previous runs with another --out")
    root = Path(__file__).resolve().parents[1]
    source_paths = list((root / 'one_b').glob('*.py'))
    if args.backend == 'one_b.team_one_a:make_backend':
        source_paths += list((root / '1A_bayesdag_extension/scripts').glob('*.py'))
        source_paths += list((root / '1A_bayesdag_extension/vendor').rglob('*.py'))
        source_paths += [root / '1A_round1/01_scm_simulation.ipynb',
                         root / '1A_author_reproduction/vendor/upstream/active/DAG_acquisition_functions.py',
                         root / '1A_author_reproduction/vendor/upstream/utils.py']
    hashes = {str(path.relative_to(root)).replace('\\', '/'): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(source_paths)}
    # Preserve the prescribed grid and source provenance even if a later fit fails.
    (args.out / 'completion.json').write_text(json.dumps({'completed': False}), encoding='utf-8')
    (args.out / 'run_config.json').write_text(json.dumps({
        'backend': args.backend, 'seeds': args.seeds, 'strengths': args.strengths,
        'n_new': args.n_new, 'backend_config': backend_config, 'source_sha256': hashes}, indent=2), encoding='utf-8')
    cases, summaries, rankings, responses, backend_details = [], [], [], [], []
    for seed in args.seeds:
        if args.backend == "synthetic":
            backend = SyntheticBackend(seed=seed)
            backend.save_snapshot(args.out / f"initial_seed{seed}.npz")
            backend_details.append({'development_only': True, 'genes': backend.p,
                                    'n_initial': 256, 'members': backend.members, 'mc': backend.mc,
                                    'candidates': backend.candidates, 'evaluation_targets': backend.evaluation_targets,
                                    'evaluation': 'Standardized non-target response MSE; evaluation alpha=1'})
        else:
            module, factory = args.backend.split(":", 1)
            backend = getattr(importlib.import_module(module), factory)(
                seed=seed, work_dir=args.out / f'backend_seed{seed}', **backend_config)
            backend_details.append(getattr(backend, 'metadata', {'development_only': True, 'provenance': 'unspecified'}))
        for strength in args.strengths:
            case = compare(backend, strength, args.n_new, seed)
            case_id = f"seed{seed}_actual{strength!r}"
            case["case_id"] = case_id
            cases.append(case)
            (args.out / 'cases.json').write_text(json.dumps(cases, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            print(f"Completed {case_id}: same_choice={case['same_choice']}, error_full_minus_known={case['error_full_minus_known']:.8g}", flush=True)
            for arm, branch in case["branches"].items():
                summaries.append({"case_id": case_id, "seed": seed, "arm": arm,
                                  **{k: v for k, v in branch.items() if k not in ("predicted_delta", "observed_delta")},
                                  "same_choice": case["same_choice"], "n_new": args.n_new})
                for j, (pred, obs) in enumerate(zip(branch["predicted_delta"], branch["observed_delta"], strict=True)):
                    responses.append({"case_id": case_id, "arm": arm, "output_index": j,
                                      "predicted_delta": pred, "observed_delta": obs})
            for row in case["ranks"]:
                rankings.append({"case_id": case_id, **{k: v for k, v in row.items() if k != "predicted_delta"}})
    write_csv(args.out / "summary.csv", summaries)
    write_csv(args.out / "candidate_ranks.csv", rankings)
    write_csv(args.out / "responses.csv", responses)
    (args.out / "cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        revision, dirty = "uncommitted", True
    metadata = {"backend": args.backend, "development_only": any(d.get('development_only', True) for d in backend_details), "seeds": args.seeds,
                "strengths": args.strengths, "n_new": args.n_new, "python": platform.python_version(),
                "numpy": np.__version__, "git_revision": revision, "git_dirty": dirty,
                "backend_details": backend_details, "source_sha256": hashes, "argv": sys.argv,
                "platform": platform.platform(),
                "packages": {name: importlib.metadata.version(name) for name in ('numpy', 'pandas', 'torch')
                             if importlib.util.find_spec(name) is not None},
                "evaluation": "See backend_details; evaluation targets and manipulated outputs excluded from training/metric respectively",
                "selection_rule": "max score, tie broken by ascending target ID",
                "comparison": "Only selection-time strength assumption differs; acquired actual strength and update are matched"}
    (args.out / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# 1B 실행 결과", "", f"- Backend: `{args.backend}`", f"- 코드: `{revision}`; dirty={dirty}",
             "- synthetic 결과는 개발용 점검이며 팀 1A 결과·BayesDAG·GNW 결과가 아닙니다." if args.backend == "synthetic" else "- 외부 backend 실행입니다. 팀 모델 여부·평가·제한은 metadata.json의 backend_details를 확인하세요.",
             "- 사전 지정한 모든 사례를 기록합니다. 결과가 좋은 사례만 고르지 않습니다.", "",
             "| 사례 | 실제 억제율 | 100% 가정 선택 | 실제 값 제공 선택 | 같은 선택 | 오차(full−known) |",
             "|---|---:|---|---|---|---:|"]
    for c in cases:
        lines.append(f"| {c['case_id']} | {c['actual_strength']:.0%} | {c['branches']['assumed_full']['target']} | {c['branches']['known_actual']['target']} | {c['same_choice']} | {c['error_full_minus_known']:.6g} |")
    lines += ["", "양수이면 실제 억제율을 알려 준 선택의 재학습 후 오차가 더 작습니다. 음수이면 반대입니다.",
              "추천 점수는 오차 감소량과 단위가 다르므로 서로 직접 빼지 않습니다.",
              "", "다음 가설은 이 개발 결과로 확증되지 않았습니다: 실제 억제율이 낮을 때, 억제율 과대평가가 선택과 이후 오차 개선을 바꾸는가?",
              "독립된 새 조절망과 시드에서 별도로 검증해야 합니다."]
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / 'completion.json').write_text(json.dumps({'completed': True, 'cases': len(cases)}), encoding='utf-8')
    print(f"Completed {len(cases)} paired cases -> {args.out}")


if __name__ == "__main__":
    main()
