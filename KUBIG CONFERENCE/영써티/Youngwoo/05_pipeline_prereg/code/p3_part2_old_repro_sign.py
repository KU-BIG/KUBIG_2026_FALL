r"""[P3 2-5] 이전 기준 재현 실패의 원인 확인: 이전 덤프(다른 PC·환경)와 이 환경의 재실행(work/results/p3/tests/runs/{name})을
고유벡터 열 부호를 맞춘 뒤 비교하고, 부호 차이만으로 순위별 절편 b_D, b_R 이 얼마나 바뀌는지 잰다.
출력: work/results/p3/part2/old_repro_sign.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.diagnostics import period_masks  # noqa: E402
from pipeline.estimators import mz_interaction  # noqa: E402
from pipeline.portfolio import pc_coords  # noqa: E402

OLD = {"A_s0": "p1/runs/A_s0", "B_s0": "p1/runs/B_s0", "CA_s0": "p1b/runs/CA_s0", "CB_s0": "p1b/runs/CB_s0"}


def main():
    rows = []
    for name, rel in OLD.items():
        fo, fn = ROOT / "work/results" / rel, ROOT / "work/results/p3/tests/runs" / name
        if not (fn / "oos_dump.npz").exists():
            print("no new run", name); continue
        o, n = np.load(fo / "oos_dump.npz", allow_pickle=True), np.load(fn / "oos_dump.npz", allow_pickle=True)
        d = np.einsum("tij,tij->tj", o["Q"], n["Q"])
        Qa = n["Q"] * np.sign(d)[:, None, :]
        r = dict(run=name, share_cols_sign_flipped=float((d < 0).mean()), min_abs_col_dot=float(np.abs(d).min()),
                 Q_maxdiff_raw=float(np.abs(o["Q"] - n["Q"]).max()), Q_maxdiff_sign_aligned=float(np.abs(o["Q"] - Qa).max()),
                 v_maxdiff=float(np.abs(o["v"] - n["v"]).max()), W_maxdiff=float(np.abs(o["W"] - n["W"]).max()),
                 obj_maxrel=float((np.abs(o["obj"] - n["obj"]) / np.abs(o["obj"])).max()),
                 s_last_equal=bool((o["s_last"] == n["s_last"]).all()))
        for p, mk in period_masks(o["t_next"]).items():
            for lab, D in (("old", o), ("new", n)):
                h = mz_interaction(pc_coords(D["Q"], D["v"])[mk], pc_coords(D["Q"], D["y"])[mk], range(5), range(5, 44), 6)
                r[f"{p}.b_D.{lab}"], r[f"{p}.b_R.{lab}"], r[f"{p}.diff.{lab}"] = h["b_D"], h["b_R"], h["diff"]
            r[f"{p}.diff.change"] = r[f"{p}.diff.new"] - r[f"{p}.diff.old"]
        rows.append(r)
    df = pd.DataFrame(rows)
    out = ROOT / "work/results/p3/part2/old_repro_sign.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    print(df.T.to_string())


if __name__ == "__main__":
    main()
