#!/usr/bin/env python3
"""fake 군집 홀드아웃(leave-one-cluster-out) 결과 요약: runs/H*/holdout.json 들을 모아 '처음 보는 군집'에서의 fake recall을 표로.

H0, H1, ... 는 run_experiments.sh의 --hold 번호 (군집 하나씩 빼고 학습). 군집을 돌아가며 모두 돌려야 평균을 낼 수 있어요.
    python loco_summary.py --runs runs
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for p in sorted(a.runs.glob("H*/holdout.json")):
        rows.append((p.parent.name, json.loads(p.read_text())))
    if not rows:
        print("holdout.json이 없어요. 먼저 run_experiments.sh의 6번을 군집마다 돌리세요.")
        return
    keys = sorted({k for _, d in rows for k in d if isinstance(d[k], (int, float))})
    print("실행".ljust(10) + "".join(k.rjust(18) for k in keys))
    for n, d in rows:
        print(n.ljust(10) + "".join(f"{d.get(k, float('nan')):18.4f}" for k in keys))


if __name__ == "__main__":
    main()
