r"""[P3] 보고서용 표 (markdown). 결과 csv 만 읽는다. 출력: work/results/p3/report_tables.md
사용: python work/code/p3_report_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P3 = ROOT / "work/results/p3"
COLS = [f"{s}_nc{n}" for n in (2, 10) for s in ("capw", "base", "ex2", "capshare")]
PER = {"full": "full (88)", "pre2026": "pre (78)", "y2026": "2026 (10)"}


def f(x, nd=3):
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    s = f"{x:.{nd}f}"
    return s.replace("-", "−")


def md(df, nd=3, index=True):
    cols = list(df.columns)
    head = ("| " + " | ".join([df.index.name or ""] + cols) + " |") if index else ("| " + " | ".join(cols) + " |")
    sep = "|" + "---|" * (len(cols) + (1 if index else 0))
    lines = [head, sep]
    for i, r in df.iterrows():
        cells = [f(v, nd) for v in r.values]
        lines.append("| " + " | ".join(([str(i)] if index else []) + cells) + " |")
    return "\n".join(lines)


def block(W, items, periods=PER, nd=3):
    """items: [(표시 이름, stat 접미사)] → 행 = 기간 × 항목, 열 = 실행."""
    rows = []
    for p, pl in periods.items():
        for lab, key in items:
            k = f"{p}.{key}"
            if k in W.index:
                rows.append(pd.Series(W.loc[k, COLS].values, index=COLS, name=f"{pl} {lab}"))
    df = pd.DataFrame(rows)
    df.index.name = "기간 · 통계"
    return md(df, nd)


def main():
    out = []
    W = pd.read_csv(P3 / "part3/korea_stats_wide.csv", index_col=0)
    out.append("## 결합 통계 묶음\n" + block(W, [("b_D − b_R", "H1.diff"), ("b_R", "H1.b_R"), ("b_D", "H1.b_D"),
                                              ("ΔR 몫 (M − S)", "dR5"), ("R 몫 M", "Rshare5.M"), ("R 몫 S", "Rshare5.S"),
                                              ("M D_k5 SR", "SR.M.D_k5")]))
    out.append("## DK t (b_D − b_R, 지연 0/3/6)\n" + block(W, [("t0", "H1.diff.t0"), ("t3", "H1.diff.t3"), ("t6", "H1.diff.t6")], nd=2))
    out.append("## η\n" + block(W, [("η_S", "eta.S"), ("η_M", "eta.M"), ("η_T", "eta.T"), ("η_y", "eta.y"),
                                    ("T − S", "eta.T-S"), ("M − S", "eta.M-S"), ("M − y", "eta.M-y")]))
    out.append("## η 차이 DK t6\n" + block(W, [("T − S t6", "eta.T-S.t6"), ("M − S t6", "eta.M-S.t6"), ("M − y t6", "eta.M-y.t6")], nd=2))
    sj = [("b_D", "sjy.bD.b"), ("b_D 95% 하한", "sjy.bD.lo95"), ("b_D 95% 상한", "sjy.bD.hi95"),
          ("b_R", "sjy.bR.b"), ("b_R 95% 하한", "sjy.bR.lo95"), ("b_R 95% 상한", "sjy.bR.hi95")]
    out.append("## SJY ② 신뢰구간\n" + block(W, sj))
    bins = ["PC1-5", "PC6-15", "PC16-30", "PC31-44"]
    out.append("## SJY ③ 구간별 |e/λ|\n" + block(W, [(b, f"sjy.bin.{b}.bet") for b in bins]))
    out.append("## SJY ③ 부호 적중률\n" + block(W, [(b, f"sjy.bin.{b}.hit") for b in bins]))
    out.append("## SJY ③ 기울기\n" + block(W, [(b, f"sjy.bin.{b}.b") for b in bins]))
    out.append("## SJY ③ 기울기 t (월 군집)\n" + block(W, [(b, f"sjy.bin.{b}.t") for b in bins], nd=2))
    out.append("## SJY ④ 패널\n" + block(W, [("γ", "sjy.panel.gamma"), ("t_γ", "sjy.panel.t_gamma"), ("η", "sjy.panel.eta"),
                                          ("t_η", "sjy.panel.t_eta"), ("η − γ", "sjy.panel.diff"), ("t(η − γ)", "sjy.panel.t_diff")]))
    out.append("## SJY ① 위험 비중\n" + block(W, [(b, f"sjy.share.{b}") for b in bins]))
    kap = W.loc[["kappa.rt_is", "agree.rt_is", "bull_share.rt", "bull_share.is"], COLS]
    kap.index.name = "88개월"
    out.append("## κ\n" + md(kap))
    for p, pl in PER.items():
        rows = []
        for x in ("S", "M", "T"):
            for pr in ("full", "D_k5", "R_k5", "D_k10"):
                for m in ("SR", "sd", "TO"):
                    rows.append(pd.Series(W.loc[f"{p}.perf.{m}.{x}.{pr}", COLS].values, index=COLS, name=f"{x} {pr} {m}"))
        df = pd.DataFrame(rows); df.index.name = pl
        out.append(f"## 성과표 {pl}\n" + md(df, 2))
    cal = []
    for p in ("full", "pre2026"):
        for lab, k in (("η_S", "eta.S"), ("η_y", "eta.y"), ("R 몫 S (k=5)", "Rshare5.S")):
            cal.append(pd.Series(W.loc[f"{p}.{k}", COLS].values, index=COLS, name=f"{PER[p]} {lab}"))
    df = pd.DataFrame(cal); df.index.name = "보정 목표"
    out.append("## 보정 목표\n" + md(df))
    sg = []
    for p in ("full", "pre2026"):
        for lab, k in (("eigh b_D", "sign.raw.b_D"), ("eigh b_R", "sign.raw.b_R"), ("eigh b_D − b_R", "sign.raw.diff"),
                       ("SJY 고정 b_D", "sign.sjyfix.b_D"), ("SJY 고정 b_R", "sign.sjyfix.b_R"), ("SJY 고정 b_D − b_R", "sign.sjyfix.diff"),
                       ("월간 부호 뒤집힘 PC1-5 (eigh)", "sign.flip_rate.raw.PC1-5"), ("월간 부호 뒤집힘 PC6-44 (eigh)", "sign.flip_rate.raw.PC6-44"),
                       ("월간 부호 뒤집힘 PC1-5 (SJY)", "sign.flip_rate.sjyfix.PC1-5"), ("월간 부호 뒤집힘 PC6-44 (SJY)", "sign.flip_rate.sjyfix.PC6-44")):
            sg.append(pd.Series(W.loc[f"{p}.{k}", COLS].values, index=COLS, name=f"{PER[p]} {lab}"))
    df = pd.DataFrame(sg); df.index.name = "부호 규약"
    out.append("## 부호 규약\n" + md(df))
    C = pd.read_csv(P3 / "part3/concentration_r2_summary.csv")
    C = C[["window", "scheme", "mean", "25%", "50%", "75%", "90%", "max", "n_R2_gt_0.3"]]
    out.append("## 집중도\n" + md(C, 3, index=False))
    S = pd.read_csv(P3 / "part2/sjy_compare_strategies.csv")
    out.append("## SJY 대조 전략\n" + md(S.round(4), 4, index=False))
    Cc = pd.read_csv(P3 / "part2/sjy_compare_cells.csv")
    out.append("## SJY 대조 칸\n" + md(Cc, 6, index=False))
    (P3 / "report_tables.md").write_text("\n\n".join(out), encoding="utf-8")
    print("\n\n".join(out))


if __name__ == "__main__":
    main()
