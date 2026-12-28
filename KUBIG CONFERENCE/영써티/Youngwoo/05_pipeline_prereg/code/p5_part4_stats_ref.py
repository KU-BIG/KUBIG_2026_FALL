r"""[P5 Part 4] 축 묶음 일반화 전, baseline_v5 덤프 4개의 compute_stats 출력을 저장한다(비교 기준).
한국은 6.1 T 기준 회귀를 확정 뒤 최종 실행에서만 계산하므로 joint_T=False (3b·3c 한국 실행과 같음).
사용: python work/code/p5_part4_stats_ref.py [--tag before|after]
출력: work/results/p5/axis_groups/stats_{tag}_{run}.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.diagnostics import compute_stats  # noqa: E402

BASE = ROOT / "work/results/baseline_v5"
OUT = ROOT / "work/results/p5/axis_groups"
RUNS = ("capw_nc2", "capw_nc10", "base_nc2", "base_nc10")
PER = ("full", "pre2026", "y2026")


def load(run):
    z = np.load(BASE / run / "oos_dump.npz", allow_pickle=True)
    out = {"dump": {k: z[k] for k in z.files}}
    f = BASE / run / "is_dump.npz"
    if f.exists():
        zi = np.load(f, allow_pickle=True)
        out["is_"] = {k: zi[k] for k in zi.files}
    return out


def main(tag):
    OUT.mkdir(parents=True, exist_ok=True)
    for r in RUNS:
        st = compute_stats(load(r), periods=PER, joint_T=False)
        s = pd.Series(st, name="value")
        s.index.name = "key"
        s.to_csv(OUT / f"stats_{tag}_{r}.csv", float_format="%.17g")
        print(r, len(s))


def compare(a_tag="before", b_tag="after"):
    """키 목록·순서, NaN 위치, 값이 비트 단위로 같은지. 출력: compare_{a}_{b}.csv"""
    rows = []
    for r in RUNS:
        a = pd.read_csv(OUT / f"stats_{a_tag}_{r}.csv", index_col=0, float_precision="round_trip")["value"]
        b = pd.read_csv(OUT / f"stats_{b_tag}_{r}.csv", index_col=0, float_precision="round_trip")["value"]
        x, y = a.values.astype(float), b.values.astype(float)
        same_keys = list(a.index) == list(b.index)
        d = np.abs(x - y)
        rows.append(dict(run=r, n_keys=len(a), same_keys=same_keys, n_nan=int(np.isnan(x).sum()),
                         nan_same=bool((np.isnan(x) == np.isnan(y)).all()) if same_keys else False,
                         n_diff=int((d[~np.isnan(d)] > 0).sum()) if same_keys else -1,
                         max_abs_diff=float(np.nanmax(d)) if same_keys else np.inf,
                         bit_equal=bool(np.array_equal(x, y, equal_nan=True)) if same_keys else False))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"compare_{a_tag}_{b_tag}.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="before")
    ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    if a.compare:
        compare()
    else:
        main(a.tag)
