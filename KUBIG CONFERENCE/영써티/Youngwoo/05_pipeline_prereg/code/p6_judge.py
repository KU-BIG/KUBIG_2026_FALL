r"""[P6] 판정 (프로토콜 v1 7절 그대로) 과 민감도 정리. 입력: work/results/p6/{korea, dist, sens}. 출력: work/results/p6/judge/
- Q-A: Sc2 8칸 × {NV, BB-dm}: κ(실시간–참), κ(사후–참) 평균·5~95%. 실시간–참 κ 평균 > 0.5 인 칸이 있는지.
- Q-B: Sc1 에서 한국 결합 백분위(6.2, leave-one-out 마할라노비스) × {NV, BB-dm} × {full, pre}. 네 칸 모두 > 0.95 일 때만 기각. BB, N 보조.
- Q-C: Sc2 8칸 각각 같은 방식. NV·BB-dm × 두 기간 네 칸 모두 > 0.95 → 배제. 기간별·생성기별 판정표.
- 단일 통계 백분위(결합 통계 네 개 × 칸, 기술통계): 시뮬레이션 값 < 한국 값 비율.
- 민감도: 정적 SR 1.0, λ × 반감기, 사양·자료 견고성.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
P6 = ROOT / "work/results/p6"
OUT = P6 / "judge"
JOINT = ["bT_diff", "bT_R", "dR5", "SR_T_D5"]
PER = ("full", "pre2026")
SCN = ["sc1", "c_t0.5_d105", "c_t1_d105", "c_t2_d105", "c_t4_d105", "c_t0.5_d252", "c_t1_d252", "c_t2_d252", "c_t4_d252", "sc3"]
SCN_LAB = ["Sc1", "Sc2(0.5,105)", "Sc2(1,105)", "Sc2(2,105)", "Sc2(4,105)", "Sc2(0.5,252)", "Sc2(1,252)", "Sc2(2,252)", "Sc2(4,252)", "Sc3"]
GENS = ("NV", "BBdm", "BB", "N")
SENS_LH = {1: (5.0, 63), 2: (5.0, 126), 3: (10.0, 63), 4: (10.0, 126), 5: (20.0, 63), 6: (20.0, 126)}


def korea_values():
    L = pd.read_csv(P6 / "korea/korea_stats_long.csv", float_precision="round_trip")
    L = L[L.stat != "source"]
    return L.pivot(index="stat", columns="run", values="value").apply(pd.to_numeric, errors="coerce")


def kvec(K, run, p):
    return np.array([float(K.loc[f"{p}.joint.{k}", run]) for k in JOINT])


def mahal_pct(X, k):
    """X: (n, 4) 시뮬 결합 통계, k: 한국 벡터. 한국 d² 는 시뮬 전체 평균·공분산, 시뮬 i 의 d² 는 i 를 뺀 나머지로 (leave-one-out).
    결합 백분위 = 시뮬 d² 가 한국 d² 보다 작은 비율."""
    X = X[np.isfinite(X).all(1)]
    n = len(X)
    m, S = X.mean(0), np.cov(X, rowvar=False)
    dk = float((k - m) @ np.linalg.solve(S, k - m))
    di = np.empty(n)
    for i in range(n):
        Xo = np.delete(X, i, 0)
        mo, So = Xo.mean(0), np.cov(Xo, rowvar=False)
        di[i] = float((X[i] - mo) @ np.linalg.solve(So, X[i] - mo))
    return dk, float((di < dk).mean()), n, float(np.quantile(di, 0.95))


def load_kind(kind):
    fr = []
    for f in sorted((P6 / kind).glob("stats_*.csv")):
        fr.append(pd.read_csv(f, float_precision="round_trip"))
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


def joint_rows(d, K, run, label):
    rows = []
    for p in PER:
        X = d[[f"{p}.joint.{k}" for k in JOINT]].values
        dk, pct, n, q95 = mahal_pct(X, kvec(K, run, p))
        r = dict(**label, period=p, n=n, korea_d2=dk, sim_d2_q95=q95, joint_pct=pct, gt95=pct > 0.95)
        for j, k in enumerate(JOINT):
            x = d[f"{p}.joint.{k}"].dropna().values
            kv = kvec(K, run, p)[j]
            r[f"korea.{k}"], r[f"pct.{k}"] = kv, float((x < kv).mean())
            r[f"sim_mean.{k}"], r[f"sim_q05.{k}"], r[f"sim_q95.{k}"] = x.mean(), np.quantile(x, 0.05), np.quantile(x, 0.95)
        rows.append(r)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    K = korea_values()
    sel = json.load(open(P6 / "calib/selection.json"))
    B = load_kind("dist")
    # ---------------- 결합 백분위, 단일 백분위 (모든 칸)
    J = []
    for (g, s), d in B.groupby(["gen", "cell"]):
        J += joint_rows(d, K, "main", dict(gen=g, cell=int(s), scn=SCN_LAB[int(s)]))
    J = pd.DataFrame(J).sort_values(["cell", "gen", "period"])
    J.to_csv(OUT / "joint_percentiles.csv", index=False)
    # ---------------- Q-A
    qa = []
    for (g, s), d in B[B.cell.between(1, 8) & B.gen.isin(["NV", "BBdm"])].groupby(["gen", "cell"]):
        r = dict(gen=g, cell=int(s), scn=SCN_LAB[int(s)], n=len(d))
        for k in ("kappa.rt_true", "kappa.is_true", "kappa.rt_is"):
            x = d[k].dropna()
            r[f"{k}.mean"], r[f"{k}.q05"], r[f"{k}.q95"] = x.mean(), x.quantile(0.05), x.quantile(0.95)
        qa.append(r)
    QA = pd.DataFrame(qa).sort_values(["cell", "gen"])
    QA.to_csv(OUT / "QA_kappa.csv", index=False)
    qa_any = bool((QA["kappa.rt_true.mean"] > 0.5).any())
    # ---------------- Q-B
    QB = J[J.cell == 0].pivot_table(index="gen", columns="period", values="joint_pct").reindex(list(GENS))
    main4 = J[(J.cell == 0) & J.gen.isin(["NV", "BBdm"])]
    qb_reject = bool(main4.gt95.all() and len(main4) == 4)
    # ---------------- Q-C
    qc = []
    for s in range(1, 9):
        d = J[(J.cell == s) & J.gen.isin(["NV", "BBdm"])]
        r = dict(cell=s, scn=SCN_LAB[s])
        for _, x in d.iterrows():
            r[f"{x.gen}.{x.period}"] = x.joint_pct
        r["n_gt95"] = int(d.gt95.sum())
        r["excluded"] = bool(len(d) == 4 and d.gt95.all())
        qc.append(r)
    QC = pd.DataFrame(qc)
    QC.to_csv(OUT / "QC_table.csv", index=False)
    summ = dict(QA_any_cell_rt_true_mean_gt_05=qa_any, QB_reject=qb_reject,
                QC_excluded=[SCN_LAB[s] for s in QC[QC.excluded].cell], selection=sel)
    # ---------------- 민감도
    S = load_kind("sens")
    sens = []
    if len(S):
        for g in ("NV", "BBdm"):
            d = S[(S.cell == 0) & (S.gen == g)]
            if len(d):
                sens += joint_rows(d, K, "main", dict(kind="static SR 1.0", gen=g, cell=0, korea_run="main"))
        for c, (lam, hl) in SENS_LH.items():
            d = S[(S.cell == c) & (S.gen == "NV")]
            run = "main" if (lam, hl) == (10.0, 63) else f"lam{lam:g}_hl{hl}"
            if len(d) and run in K.columns:
                sens += joint_rows(d, K, run, dict(kind=f"lambda {lam:g}, halflife {hl}", gen="NV", cell=c, korea_run=run))
    for run in ("nc10", "A_base5", "B_base5_flip18", "w_base", "w_ex2", "w_capshare", "firstfiled"):
        if run not in K.columns:
            continue
        for g in ("NV", "BBdm"):
            d = B[(B.cell == 0) & (B.gen == g)]
            sens += joint_rows(d, K, run, dict(kind=f"korea spec {run} (main Sc1 distribution, reference)", gen=g, cell=0, korea_run=run))
    SE = pd.DataFrame(sens)
    SE.to_csv(OUT / "sensitivity.csv", index=False)
    json.dump(summ, open(OUT / "summary.json", "w"), indent=1, default=str)
    # ---------------- 출력
    print("=== Q-A ==="); print(QA.round(3).to_string(index=False)); print("any rt_true mean > 0.5:", qa_any)
    print("=== Q-B (joint pct, Sc1) ==="); print(QB.round(3).to_string()); print("reject:", qb_reject)
    print("=== Q-C ==="); print(QC.round(3).to_string(index=False))
    cols = ["gen", "scn", "period", "n", "korea_d2", "sim_d2_q95", "joint_pct"] + [f"pct.{k}" for k in JOINT]
    print("=== joint & single percentiles ==="); print(J[cols].round(3).to_string(index=False))
    if len(SE):
        print("=== sensitivity ==="); print(SE[["kind", "gen", "korea_run", "period", "n", "joint_pct"] + [f"korea.{k}" for k in JOINT]].round(3).to_string(index=False))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
