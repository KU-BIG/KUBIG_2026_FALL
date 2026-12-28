r"""[P5 Part 2] 미국 HKS totalme10 의 시점 판정 (프로토콜 v1.1 후보 2.2절 Rm 항목, 4단계 Q3 답).
한국 0단계(work/code/p0_inspect_data2.py)와 같은 방법: size 10분위마다
  g_t = totalme_{t+1} / totalme_t − 1  과  ret_t (같은 기간),  ret_{t+1} (다음 기간) 의 상관 (일별, 월별).
ret_t 와 맞으면 totalme_t = 기초 값(→ 같은 행으로 가중), ret_{t+1} 과 맞으면 기말 값(→ 직전 행으로 가중).
이 상관 말고 미국 수익률의 평균·분산·SR 은 계산하지 않는다.
구간: 배포 자료 전체(1963-07~2018-06)와 미국 표본(패널 시작 ~ 2018-01) 둘 다.
출력: work/results/p5/rm_timing/rm_timing.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.data import _hks_file  # noqa: E402

OUT = ROOT / "work/results/p5/rm_timing"


def corr_table(r, me, freq, span, lo=None, hi=None):
    if lo is not None:
        r, me = r.loc[lo:hi], me.loc[lo:hi]
    rows = []
    for p in range(1, 11):
        c = f"p{p}"
        g = (me[c].shift(-1) / me[c] - 1)                      # g_t = me_{t+1}/me_t − 1
        rows.append(dict(freq=freq, span=span, decile=p, n=int(g.notna().sum()),
                         corr_same=g.corr(r[c]), corr_next=g.corr(r[c].shift(-1))))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for freq in ("daily", "monthly"):
        r, me = _hks_file("ret10", freq, "size"), _hks_file("totalme10", freq, "size")
        assert r.index.equals(me.index)
        rows += corr_table(r, me, freq, "all")
        hi = pd.Timestamp("2018-01-31")
        rows += corr_table(r, me, freq, "us_sample", pd.Timestamp("1973-11-01"), hi)
    df = pd.DataFrame(rows)
    df["verdict"] = (df.corr_same > df.corr_next).map({True: "same (start-of-period)", False: "next (end-of-period)"})
    df.to_csv(OUT / "rm_timing.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    s = df.groupby(["freq", "span"]).agg(same_min=("corr_same", "min"), same_max=("corr_same", "max"),
                                          next_min=("corr_next", "min"), next_max=("corr_next", "max"),
                                          n_same_wins=("verdict", lambda v: int((v.str.startswith("same")).sum())))
    print(s.to_string(float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
