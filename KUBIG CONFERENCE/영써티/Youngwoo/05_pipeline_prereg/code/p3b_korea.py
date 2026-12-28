r"""[P3b] 한국 점추정치 재계산 (3단계 Part 3-1, 3-2 의 SJY ②·③만). 가중 4종 × ncand {2, 10} × 시드 0. 시뮬레이션 분포와 비교하지 않는다.
- 기본 정의(새): 절편 없는 풀링 MZ y = b e (부호 규약 무관). b_D, b_R, b_D − b_R (DK t, 지연 0/3/6), SJY ② b_D·b_R 95% CI(월 군집),
  SJY ③ 구간별 기울기(월 군집).
- 이전 정의(비교 열): 순위별(축) 절편 회귀 × 부호 규약 {전달 정렬, eigh 그대로, SJY 규칙}.
- 대조: 순위별·eigh 값 = 3단계 korea_stats_wide.csv 의 같은 통계, 순위별·SJY 규칙 = 3단계 3-6 의 "SJY 고정" 값.
입력: work/results/baseline_v4/{capw,base}_nc{2,10}, work/results/p3/runs/{ex2,capshare}_nc{2,10} (덤프만, 다시 돌리지 않음)
출력: work/results/p3b/korea/korea_stats_{long,wide}.csv, check_vs_p3.csv, work/results/p3b/report_tables.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.diagnostics import coords, compute_stats, period_masks  # noqa: E402
from pipeline.estimators import align_signs_prev  # noqa: E402

OUT = ROOT / "work/results/p3b/korea"
P3W = ROOT / "work/results/p3/part3/korea_stats_wide.csv"
SCHEMES = ("capw", "base", "ex2", "capshare")
PER = ("full", "pre2026", "y2026")
PLAB = {"full": "full", "pre2026": "pre", "y2026": "2026"}
COLS = [f"{s}_nc{n}" for n in (2, 10) for s in SCHEMES]          # capw_nc2 가 맨 앞
DEFS = [("", "절편 없음 (기본)"), ("_rankfe_prevalign", "순위별 절편 · 전달 정렬"),
        ("_rankfe_eigh", "순위별 절편 · eigh 그대로"), ("_rankfe_sjy", "순위별 절편 · SJY 규칙")]


def run_dir(name):
    s = name.split("_")[0]
    return ROOT / ("work/results/baseline_v4" if s in ("capw", "base") else "work/results/p3/runs") / name


def load_out(name):
    d = run_dir(name)
    D = np.load(d / "oos_dump.npz", allow_pickle=True)
    IS = np.load(d / "is_dump.npz", allow_pickle=True)
    return dict(dump={k: D[k] for k in D.files}, is_={k: IS[k] for k in IS.files})


def korea_stats():
    rows = []
    for name in COLS:
        out = load_out(name)
        st = compute_stats(out, periods=PER, joint_T=False)        # [P3c] 한국 T 기준 회귀는 확정 뒤 최종 실행에서만
        for p, mk in period_masks(out["dump"]["t_next"], PER).items():
            st[f"{p}.dR5"] = st[f"{p}.Rshare5.M"] - st[f"{p}.Rshare5.S"]
            st[f"{p}.months"] = int(mk.sum())
        rows += [dict(run=name, stat=k, value=v) for k, v in st.items()]
        print("done", name, flush=True)
    L = pd.DataFrame(rows)
    return L, L.pivot(index="stat", columns="run", values="value")[COLS]


def check_vs_p3(W):
    """순위별·eigh = 3단계 기본 키, 순위별·SJY 규칙 = 3단계 sign.sjyfix (지연 0 의 b 만 저장돼 있음)."""
    P = pd.read_csv(P3W, index_col=0)
    rows = []
    for p in PER:
        for st in ("b_D", "b_R", "diff"):
            rows.append((f"{p}.H1.{st}_rankfe_eigh", f"{p}.H1.{st}"))
            rows.append((f"{p}.H1.{st}_rankfe_sjy", f"{p}.sign.sjyfix.{st}"))
        for L in (0, 3, 6):
            rows.append((f"{p}.H1.diff_rankfe_eigh.t{L}", f"{p}.H1.diff.t{L}"))
        for g in ("PC1-5", "PC6-10", "PC11-20", "PC21-44"):
            rows.append((f"{p}.mzM.{g}_rankfe_eigh", f"{p}.mzM.{g}"))
        for g in ("D", "R"):
            for k in ("b", "se", "lo95", "hi95"):
                rows.append((f"{p}.sjy.b{g}_rankfe_eigh.{k}", f"{p}.sjy.b{g}.{k}"))
        for g in ("PC1-5", "PC6-15", "PC16-30", "PC31-44"):
            rows.append((f"{p}.sjy.bin.{g}.b_rankfe_eigh", f"{p}.sjy.bin.{g}.b"))
            for k in ("bet", "hit"):
                rows.append((f"{p}.sjy.bin.{g}.{k}", f"{p}.sjy.bin.{g}.{k}"))
        for k in ("dR5", "SR.M.D_k5", "eta.S", "eta.y", "Rshare5.S", "sjy.panel.diff"):
            rows.append((f"{p}.{k}", f"{p}.{k}"))
    out = [dict(new_key=a, p3_key=b, max_abs_diff=float(np.abs(W.loc[a, COLS].values - P.loc[b, COLS].values).max()))
           for a, b in rows]
    return pd.DataFrame(out)


def decomposition():
    """항등식 Σ e y = Σ (e − ē)(y − ȳ) + T Σ ē ȳ (축마다 기간 평균 ē, ȳ; 전달 정렬 부호).
    절편 없는 b = (1 − w) b_순위별 + w b_축평균,  w = T Σ ē² / Σ e²,  b_축평균 = Σ ē ȳ / Σ ē².
    전달 정렬 부호에서는 열마다 전체 부호만 남으므로 w, b_축평균 은 부호 규약 선택과 무관하게 정해진다."""
    rows = []
    for name in COLS:
        out = load_out(name)
        D = out["dump"]
        E = coords(D)
        s = align_signs_prev(D["Q"])
        for p, mk in period_masks(D["t_next"], PER).items():
            e, y = (E["M"] * s)[mk], (E["y"] * s)[mk]
            T = e.shape[0]
            for g, idx in (("D", slice(0, 5)), ("R", slice(5, 44))):
                eg, yg = e[:, idx], y[:, idx]
                em, ym = eg.mean(0), yg.mean(0)
                sxx, sxy = (eg ** 2).sum(), (eg * yg).sum()
                wxx, wxy = ((eg - em) ** 2).sum(), ((eg - em) * (yg - ym)).sum()
                bxx, bxy = T * (em ** 2).sum(), T * (em * ym).sum()
                w = bxx / sxx
                rows.append(dict(run=name, period=p, group=g, b_origin=sxy / sxx, b_rankfe=wxy / wxx, b_between=bxy / bxx, w_between=w,
                                 check=abs(sxy / sxx - ((1 - w) * wxy / wxx + w * bxy / bxx))))
    return pd.DataFrame(rows)


def tdecomp(Dc):
    rows = []
    for p in ("full", "pre2026"):
        for g in ("D", "R"):
            sub = Dc[(Dc.period == p) & (Dc.group == g)].set_index("run")
            rows.append((f"{PLAB[p]} {g}: 절편 없는 b", [f3(sub.at[c, "b_origin"]) for c in COLS]))
            rows.append((f"{PLAB[p]} {g}: 축 평균 비중 w", [f3(sub.at[c, "w_between"]) for c in COLS]))
            rows.append((f"{PLAB[p]} {g}: b_축평균", [f3(sub.at[c, "b_between"]) for c in COLS]))
            rows.append((f"{PLAB[p]} {g}: b_순위별 (전달 정렬)", [f3(sub.at[c, "b_rankfe"]) for c in COLS]))
    return table(rows, "기간 · 그룹 · 항목")


# ---------------- 표 ----------------
def f3(x):
    return "" if pd.isna(x) else f"{x:.3f}".replace("-", "−")


def f2(x):
    return "" if pd.isna(x) else f"{x:.2f}".replace("-", "−")


def table(rows, head="기간 · 통계"):
    lines = [f"| {head} | " + " | ".join(COLS) + " |", "|---|" + "---|" * len(COLS)]
    lines += [f"| {lab} | " + " | ".join(cells) + " |" for lab, cells in rows]
    return "\n".join(lines)


def t31(W):
    rows = []
    for p in PER:
        P = PLAB[p]
        for sx, dl in DEFS:
            rows.append((f"{P} b_D − b_R · {dl}", [f"{f3(W.at[f'{p}.H1.diff{sx}', c])} ({f2(W.at[f'{p}.H1.diff{sx}.t6', c])})" for c in COLS]))
        for sx, dl in DEFS:
            rows.append((f"{P} b_R · {dl}", [f3(W.at[f"{p}.H1.b_R{sx}", c]) for c in COLS]))
        rows.append((f"{P} ΔR 몫 (M − S)", [f3(W.at[f"{p}.dR5", c]) for c in COLS]))
        rows.append((f"{P} M D_k5 SR", [f3(W.at[f"{p}.SR.M.D_k5", c]) for c in COLS]))
    return table(rows)


def t31b(W):
    rows = []
    for p in PER:
        P = PLAB[p]
        for sx, dl in DEFS:
            rows.append((f"{P} b_D · {dl}", [f3(W.at[f"{p}.H1.b_D{sx}", c]) for c in COLS]))
    return table(rows)


def tgroups(W):
    rows = []
    for p in ("full", "pre2026"):
        for g in ("PC1-5", "PC6-10", "PC11-20", "PC21-44"):
            for sx, dl in DEFS:
                rows.append((f"{PLAB[p]} {g} · {dl}", [f"{f3(W.at[f'{p}.mzM.{g}{sx}', c])} ({f2(W.at[f'{p}.mzM.{g}{sx}.t6', c])})" for c in COLS]))
    return table(rows, "기간 · 그룹 · 정의")


def tsjy2(W):
    rows = []
    for p in PER:
        for g in ("D", "R"):
            for sx, dl in DEFS:
                k = f"{p}.sjy.b{g}{sx}"
                rows.append((f"{PLAB[p]} b_{g} [CI] · {dl}",
                             [f"{f3(W.at[k + '.b', c])} [{f3(W.at[k + '.lo95', c])}, {f3(W.at[k + '.hi95', c])}]" for c in COLS]))
    return table(rows)


def tsjy3(W, p):
    rows = []
    bins = ("PC1-5", "PC6-15", "PC16-30", "PC31-44")
    for g in bins:
        rows.append((f"{g} \\|e/λ\\|", [f3(W.at[f"{p}.sjy.bin.{g}.bet", c]) for c in COLS]))
    for g in bins:
        rows.append((f"{g} 적중률", [f3(W.at[f"{p}.sjy.bin.{g}.hit", c]) for c in COLS]))
    for g in bins:
        for sx, dl in DEFS:
            rows.append((f"{g} 기울기 (t) · {dl}", [f"{f3(W.at[f'{p}.sjy.bin.{g}.b{sx}', c])} ({f2(W.at[f'{p}.sjy.bin.{g}.t{sx}', c])})" for c in COLS]))
    return table(rows, "구간 · 통계")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    L, W = korea_stats()
    L.to_csv(OUT / "korea_stats_long.csv", index=False)
    W.to_csv(OUT / "korea_stats_wide.csv")
    C = check_vs_p3(W)
    C.to_csv(OUT / "check_vs_p3.csv", index=False)
    print("check vs p3: max", C.max_abs_diff.max())
    print(C.sort_values("max_abs_diff").tail(5).to_string())
    Dc = decomposition()
    Dc.to_csv(OUT / "decomposition_origin_vs_rankfe.csv", index=False)
    print("decomposition identity max err", Dc.check.max())
    md = ["# 3b단계 한국 재계산 표 (자동 생성: work/code/p3b_korea.py)", "",
          "괄호 안 t: b_D − b_R 와 그룹 MZ 는 Driscoll–Kraay 지연 6, SJY ②·③ 은 월 군집(소표본 보정).", "",
          "## 3-1. 결합 통계 묶음", "", t31(W), "", "### 보조: b_D", "", t31b(W), "",
          "### 그룹 MZ (PC1-5, 6-10, 11-20, 21-44; 예상치 M)", "", tgroups(W), "",
          "### 절편 없는 b 의 분해 (전달 정렬 부호; b = (1 − w) b_순위별 + w b_축평균)", "", tdecomp(Dc), "",
          "## SJY ② 큰 축·작은 축 기울기와 95% CI", "", tsjy2(W), ""]
    for p in PER:
        md += [f"## SJY ③ 축 순위 구간별 ({PLAB[p]})", "", tsjy3(W, p), ""]
    (ROOT / "work/results/p3b/report_tables.md").write_text("\n".join(md), encoding="utf-8")
    print("tables written")


if __name__ == "__main__":
    main()
