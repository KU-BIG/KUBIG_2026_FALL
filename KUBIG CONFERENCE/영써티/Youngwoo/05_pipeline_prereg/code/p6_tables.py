r"""[P6] 한국 6.3 기술통계 중 compute_stats 밖의 것: 성과표(SR, 실현 sd, 회전율), k 곡선, 손익분기 편도 비용(상한), 전략 월수익 SR.
식은 3단계(p3_part3_korea.perf)·1b단계(portfolio.money_legs, money_turnover, breakeven_bp)와 같다.
"""
import numpy as np

from pipeline.diagnostics import coords, period_masks
from pipeline.portfolio import breakeven_bp, build, money_legs, money_turnover, turnover_z

K_CURVE = (1, 3, 5, 10, 20, 30)


def korea_extra(out, periods):
    D = out["dump"]
    E = coords(D)
    res = {}
    built = {}
    for x in ("S", "M", "T"):
        for proj, k in (("full", None), *((("D", kk) for kk in K_CURVE)), *((("R", kk) for kk in K_CURVE))):
            b = build(E[x], D["lam_e"], D["Q"], D["y"], proj, k)
            u, h = money_legs(b["w"], D["beta"], D["sd"])
            built[(x, proj, k)] = (b, turnover_z(b["w"]), money_turnover(u, h))
    for p, mk in period_masks(D["t_next"], periods).items():
        res[f"{p}.months"] = int(mk.sum())
        for (x, proj, k), (b, to, tob) in built.items():
            nm = f"{x}.{proj if proj == 'full' else f'{proj}_k{k}'}"
            r = b["r"][mk]
            tom = to.copy(); tom[0] = np.nan
            res[f"{p}.perf.SR.{nm}"] = r.mean() / r.std(ddof=1) * np.sqrt(12)
            if proj == "full" or k in (5, 10):
                res[f"{p}.perf.sd.{nm}"] = r.std(ddof=1)
                res[f"{p}.perf.TO.{nm}"] = np.nanmean(tom[mk])
                res[f"{p}.perf.breakeven_bp.{nm}"] = breakeven_bp(b["r"][mk], tob[mk])
        R = out["returns"]
        rr = R[[c for c in R.columns if not c.startswith("to_")]]
        for c in rr.columns:
            x = rr[c].values[mk]
            res[f"{p}.strat.SR.{c}"] = x.mean() / x.std(ddof=1) * np.sqrt(12)
    return res
