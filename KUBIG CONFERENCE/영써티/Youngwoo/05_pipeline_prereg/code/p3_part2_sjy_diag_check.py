r"""[P3 2-3 검증] SJY 진단 세 가지(+ ① 위험 비중)를 우리 구현(pipeline.estimators)으로 계산해 SJY diagnose.txt 와 대조.
입력: team\SJY\...\04_결과\{scheme}\pc_panel.csv, factor_panel.csv, strategy_returns.csv, diagnose.txt (읽기만)
절차
 (a) 패널 3개를 work/results/p3/part2/sjy_diag_copy/{scheme}/ 로 복사하고 SJY diagnose.py 를 그대로 실행 → 원래 diagnose.txt 와 글자 단위 비교
     (statsmodels 버전 차이 확인용. SJY 0.14.6, 여기 0.14.5)
 (b) 같은 패널로 statsmodels 회귀를 직접 돌린 전체 정밀도 값 ↔ 우리 구현 값 (최대 절대 차이)
 (c) 우리 값을 소수 셋째(t 는 둘째) 자리로 반올림해 diagnose.txt 의 숫자와 비교
출력: work/results/p3/part2/sjy_diag_check.csv
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.estimators import SJY_BINS, big_small_slopes, bin_table, risk_share_bins, static_timing_panel  # noqa: E402

SJY = ROOT / "team/SJY/SJY_작업결과_2026-12-10"
OUT = ROOT / "work/results/p3/part2"
SCHEMES = ("capw", "base", "ex2", "capshare")


def panels(d):
    G = pd.read_csv(d / "pc_panel.csv", index_col="month", parse_dates=True)
    N = sum(c.startswith("lam") for c in G.columns)
    f, y, lam = (G[[f"{p}{j}" for j in range(N)]].values for p in ("f", "y", "lam"))
    F = pd.read_csv(d / "factor_panel.csv", parse_dates=["month"])
    piv = {c: F.pivot(index="month", columns="factor", values=c) for c in ("v", "mu", "y")}
    return f, y, lam, piv


def ours(d):
    f, y, lam, piv = panels(d)
    bs = big_small_slopes(f, y, 5)
    bt = bin_table(f, y, lam, SJY_BINS)
    pn = static_timing_panel(piv["y"].values, piv["mu"].values, piv["v"].values - piv["mu"].values)
    rs = risk_share_bins(f, lam, SJY_BINS)
    out = {"share.PC1-5": rs["PC1-5"], "share.PC6-44": 1 - rs["PC1-5"]}
    out.update({f"share.{k}": v for k, v in rs.items()})
    for g, r in bs.items():
        for k in ("b", "se", "t", "lo95", "hi95"):
            out[f"H1.{g}.{k}"] = r[k]
    for g, r in bt.items():
        for k in ("bet", "hit", "b", "t"):
            out[f"H3.{g}.{k}"] = r[k]
    for k in ("gamma", "t_gamma", "eta", "t_eta", "diff", "t_diff", "n"):
        out[f"H2.{k}"] = pn[k]
    return out


def statsmodels_ref(d):
    """SJY diagnose.py 와 같은 statsmodels 호출, 전체 정밀도."""
    import statsmodels.formula.api as smf
    f, y, lam, _ = panels(d)
    T, N = f.shape
    G = pd.read_csv(d / "pc_panel.csv", index_col="month", parse_dates=True)
    P = pd.DataFrame({"month": np.repeat(G.index.values, N), "axis": np.tile(np.arange(1, N + 1), T),
                      "e": f.ravel(), "y": y.ravel(), "bet": (f / lam).ravel()})

    def slope(df, groups):
        df = df.copy()
        for g, (lo, hi) in groups.items():
            df[g] = df.e * df.axis.between(lo, hi)
        m = smf.ols("y ~ C(axis) - 1 + " + " + ".join(groups), df).fit(cov_type="cluster", cov_kwds={"groups": df.month.astype("int64")})
        return {g: (m.params[g], m.bse[g], m.tvalues[g]) for g in groups}
    out = {}
    for g, (b, se, t) in slope(P, {"D": (1, 5), "R": (6, N)}).items():
        out.update({f"H1.{g}.b": b, f"H1.{g}.se": se, f"H1.{g}.t": t, f"H1.{g}.lo95": b - 1.96 * se, f"H1.{g}.hi95": b + 1.96 * se})
    bs = slope(P, {f"g{lo}_{hi}": (lo, hi) for lo, hi in SJY_BINS})
    for lo, hi in SJY_BINS:
        s = P[P.axis.between(lo, hi) & (P.e != 0)]
        b, se, t = bs[f"g{lo}_{hi}"]
        out.update({f"H3.PC{lo}-{hi}.bet": s.bet.abs().mean(), f"H3.PC{lo}-{hi}.hit": (np.sign(s.e) == np.sign(s.y)).mean(),
                    f"H3.PC{lo}-{hi}.b": b, f"H3.PC{lo}-{hi}.t": t})
    F = pd.read_csv(d / "factor_panel.csv", parse_dates=["month"]).assign(vS=lambda x: x.mu, vT=lambda x: x.v - x.mu)
    m = smf.ols("y ~ vS + vT", F).fit(cov_type="cluster", cov_kwds={"groups": F.month.astype("int64")})
    dd = m.t_test("vT - vS = 0")
    out.update({"H2.gamma": m.params.vS, "H2.t_gamma": m.tvalues.vS, "H2.eta": m.params.vT, "H2.t_eta": m.tvalues.vT,
                "H2.diff": float(dd.effect[0]), "H2.t_diff": float(dd.tvalue[0][0]), "H2.n": int(m.nobs)})
    risk = f ** 2 / lam
    sh = (risk / risk.sum(1, keepdims=True)).mean(0)
    out.update({"share.PC1-5": sh[:5].sum(), "share.PC6-44": sh[5:].sum()})
    out.update({f"share.PC{lo}-{hi}": sh[lo - 1:hi].sum() for lo, hi in SJY_BINS})
    return out


def parse_txt(txt):
    """diagnose.txt ①~④ 숫자."""
    out = {}
    m = re.search(r"PC1-5: ([\d.]+) \| PC6-44: ([\d.]+)\n", txt)
    out["share.PC1-5"], out["share.PC6-44"] = float(m.group(1)), float(m.group(2))
    line = re.search(r"\n  (PC1-5: .*)\n", txt).group(1)
    for g, v in re.findall(r"(PC\d+-\d+): ([\d.]+)", line):
        out[f"share.{g}"] = float(v)
    for g, key in (("big", "D"), ("small", "R")):
        m = re.search(rf"{g}\s*: b=\s*(-?[\d.]+)\s+se=(-?[\d.]+)\s+t=\s*(-?[\d.]+)\s+95% CI \[(-?[\d.]+), (-?[\d.]+)\]", txt)
        for k, v in zip(("b", "se", "t", "lo95", "hi95"), m.groups()):
            out[f"H1.{key}.{k}"] = float(v)
    for lo, hi in SJY_BINS:
        m = re.search(rf"PC{lo}-{hi}\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)\n", txt)
        for k, v in zip(("bet", "hit", "b", "t"), m.groups()):
            out[f"H3.PC{lo}-{hi}.{k}"] = float(v)
    m = re.search(r"gamma\(정적\) = (-?[\d.]+) \(t (-?[\d.]+)\) \| eta\(타이밍\) = (-?[\d.]+) \(t (-?[\d.]+)\)\neta - gamma = (-?[\d.]+) \(t (-?[\d.]+)\) \| 관측 (\d+)", txt)
    for k, v in zip(("gamma", "t_gamma", "eta", "t_eta", "diff", "t_diff", "n"), m.groups()):
        out[f"H2.{k}"] = float(v)
    return out


def ndig(key):
    """diagnose.txt 의 표시 자릿수."""
    if key.endswith((".t", "t_gamma", "t_eta", "t_diff")):
        return 2
    if key == "H2.n":
        return 0
    return 3


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in SCHEMES:
        src = SJY / "04_결과" / s
        cp = OUT / "sjy_diag_copy" / s
        cp.mkdir(parents=True, exist_ok=True)
        for fn in ("pc_panel.csv", "factor_panel.csv", "strategy_returns.csv"):
            shutil.copy2(src / fn, cp / fn)
        # (a) SJY diagnose.py 그대로 (복사본 폴더에 쓰게 함). 폴더 이름이 첫 줄에 찍히므로 그 줄은 비교에서 뺀다.
        r = subprocess.run([sys.executable, str(SJY / "03_코드/diagnose.py"), str(cp)], capture_output=True,
                           env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"})
        assert r.returncode == 0, r.stderr.decode("utf-8", "replace")
        orig = (src / "diagnose.txt").read_text(encoding="utf-8")
        rerun = (cp / "diagnose.txt").read_text(encoding="utf-8")
        same_text = orig.split("\n", 1)[1] == rerun.split("\n", 1)[1]
        o, ref, txt = ours(cp), statsmodels_ref(cp), parse_txt(orig)
        for k in txt:
            nd = ndig(k)
            rows.append(dict(scheme=s, item=k, sjy_txt=txt[k], statsmodels_full=ref[k], ours=o[k],
                             absdiff_ours_vs_statsmodels=abs(o[k] - ref[k]), ours_rounded=round(o[k], nd),
                             match_txt_rounded=bool(np.isclose(round(o[k], nd), txt[k], atol=1e-12, rtol=0)),
                             rerun_text_identical=same_text))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sjy_diag_check.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(df.groupby("scheme").agg(n=("item", "size"), rerun_text_identical=("rerun_text_identical", "all"),
                                   all_rounded_match=("match_txt_rounded", "all"),
                                   max_absdiff_vs_statsmodels=("absdiff_ours_vs_statsmodels", "max")).to_string())
    bad = df[~df.match_txt_rounded]
    print("rounded mismatches:\n", bad.to_string() if len(bad) else "none")
    print(df[df.scheme == "capw"][["item", "sjy_txt", "ours", "absdiff_ours_vs_statsmodels"]].to_string())


if __name__ == "__main__":
    main()
