"""[11/29] 진단: MPPI 가중 폭 λ·(비용 중앙값) 가설 — 후보 절반 이상이 이탈 벌점을 받으면 비중이 고르게 퍼져 회피가 약해지는가.

  python experiments/golf/diag_mppi_weights.py <N> <body|fail> <모델> <시드> <λ> <잡음>   # 예: 100 fail R1 0 0.1 1.0
  python experiments/golf/diag_mppi_weights.py report                                     # → results/diag/diag_mppi_weights.md

준비는 run_b_p2.lap 과 같다 (B 방식, P2 세계, 검증 랩 정지 출발, 조향 지연 0, 경사 vu, 조향 속도 한계 없음). 같은 시드면 같은 주행이 나온다
(기록은 계산에 끼어들지 않음) → 결과 요약을 run_b_p2 결과와 맞춰 본다.
매 제어 스텝 기록 (mppi.MPPI.stats): pen_frac 벌점 받은 후보 비율, c_median 비용 중앙값(최소 뺀 값), lam_eff 실제 가중 폭,
w_pen 벌점 후보에 실린 비중 합, ess 실효 후보 수 1/Σw², best_pen 최저 비용 후보도 벌점인가, nominal_pen 지난 계획(잡음 0)이 벌점인가.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from deep_dynamics.golf import mppi  # noqa: E402

RES = os.path.join(HERE, "results")
OUT = os.path.join(RES, "diag")
LAST_S = 3.0  # 실패 직전 이만큼(초)을 따로 요약


def run(N, off, rung, seed, lam, noise):
    import validate_sim as V
    from deep_dynamics.golf.configs import GOLF_THUNDERHILL_G as CFG
    from deep_dynamics.golf.ladder import load_model
    V.WORLD, V.GRADE, V.STEER_RATE = "p2", "vu", None
    tr, grade, info = V.recorded_track(grade_src="vu")
    model = load_model(os.path.join(RES, "models", f"{rung}_s{seed}_roll25.pt"), CFG, mppi.DEV)
    w = V.make_world(delays=dict(steer=0.0), grade_by_idx=grade)
    box = {}

    def make_ctrl(m, t):
        mp = mppi.MPPI(m, t, K=1024, N=N, seed=seed, mode="B", lam=lam, sigma=tuple(noise * s for s in mppi.SIGMA_FORCE),
                       off_margin=None if off == "body" else -mppi.OFF_TRACK_M)
        mp.stats = []
        box["mp"] = mp
        return mp

    res, log = mppi.episode(model, w, tr, N=N, seed=seed, i0=info["start_idx"], v_armed=10.0, make_ctrl=make_ctrl)
    idx = np.asarray(log["idx"], dtype=int)
    ey = np.asarray(log["ey"])
    half = np.where(ey > 0, tr.np["width_l"][idx], tr.np["width_r"][idx])
    d = dict(case=dict(N=N, off=off, rung=rung, seed=seed, lam=lam, noise=noise),
             result={k: res[k] for k in ("status", "finished", "progress_m", "progress_frac", "lap_time", "time_s")},
             stats=box["mp"].stats, ey=ey.tolist(), margin_to_edge=(half - np.abs(ey)).tolist(), vx=log["vx"])
    os.makedirs(OUT, exist_ok=True)
    name = f"B{N}_{off}_{rung}_s{seed}.json"
    json.dump(d, open(os.path.join(OUT, name), "w"))
    print(name, json.dumps(d["result"], ensure_ascii=False), flush=True)


def summarize(d):
    S = d["stats"]
    n = len(S)
    k = int(LAST_S / mppi.DT)
    part = lambda a, b: S[a:b]
    def agg(P):
        if not P:
            return {}
        g = lambda key: np.array([p[key] for p in P], dtype=float)
        hi = g("pen_frac") > 0.5
        return dict(steps=len(P), pen_frac_med=float(np.median(g("pen_frac"))), share_majority_pen=float(hi.mean()),
                    w_pen_med=float(np.median(g("w_pen"))), w_pen_when_majority=float(np.median(g("w_pen")[hi])) if hi.any() else None,
                    ess_med=float(np.median(g("ess"))), ess_when_majority=float(np.median(g("ess")[hi])) if hi.any() else None,
                    best_pen_share=float(g("best_pen").mean()))
    return dict(all=agg(part(0, n)), last=agg(part(max(0, n - k), n)))


def report():
    import glob
    L = ["# MPPI 가중 폭 진단 (11/29)", "", f"마지막 {LAST_S:g}초 = 실패(또는 완주) 직전. 실효 후보 수 = 1/Σ비중² (1024 이면 완전히 고르게, 1 이면 한 후보만).", "",
         "| 경우 | 결과 | 구간 | 벌점 후보 비율 (중앙) | 과반 벌점 스텝 비율 | 벌점 후보 비중 합 (중앙 / 과반일 때) | 실효 후보 수 (중앙 / 과반일 때) | 최저 비용 후보도 벌점 |",
         "|---|---|---|---|---|---|---|---|"]
    for p in sorted(glob.glob(os.path.join(OUT, "B*.json"))):
        d = json.load(open(p))
        c, r, s = d["case"], d["result"], summarize(d)
        tag = f"{c['N'] * mppi.DT:g}초 {c['off']} {c['rung']} 시드{c['seed']} (λ {c['lam']}, ×{c['noise']})"
        res = f"{r['status']} {r['progress_frac']:.0%}" + (f" {r['lap_time']:.2f} s" if r["finished"] else "")
        for seg in ("all", "last"):
            a = s[seg]
            f = lambda x, fmt="{:.2f}": "—" if x is None else fmt.format(x)
            L.append(f"| {tag if seg == 'all' else ''} | {res if seg == 'all' else ''} | {'전체' if seg == 'all' else '마지막'} | {f(a['pen_frac_med'])} | "
                     f"{f(a['share_majority_pen'])} | {f(a['w_pen_med'])} / {f(a['w_pen_when_majority'])} | {f(a['ess_med'], '{:.0f}')} / {f(a['ess_when_majority'], '{:.0f}')} | {f(a['best_pen_share'])} |")
    open(os.path.join(OUT, "diag_mppi_weights.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        N, off, rung, seed, lam, noise = sys.argv[1:7]
        run(int(N), off, rung, int(seed), float(lam), float(noise))
