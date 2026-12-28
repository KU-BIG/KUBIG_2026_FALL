"""재현.
- A-2.1 (이전 기준): 새 패키지로 A_s0, B_s0, CA_s0 을 돌려 1·1b단계 덤프·월수익·v·w 와 비교. 기준이 없으면 건너뜀.
- [P3] v4 기준: capw·base × ncand {2, 10} 을 돌려 work/results/baseline_v4 의 덤프와 비교. 기준이 없으면 건너뜀.
- [P3b] 이전 기준(다른 PC에서 만듦) 3개는 "부호 정렬 후" 비교: 새 Q, Qf 의 열(고유벡터)마다 기준과의 내적이 음이면
  뒤집은 뒤 비교한다(3단계 Q4 답 (b)). 나머지 항목과 허용 오차(1e-12)는 그대로. v4 기준 4개는 정렬 없이 비교한다.
- [P3b] 이전 기준 비교에서만 oos.obj, oos.obj2 는 상대 허용 오차 1e-12 (max |new − old| / |old|).
  환경 차이에 따른 부동소수점 차이(값 ~1e3 에서 절대 ~4e-12)이고 국면 결과는 같다. v4 기준과 다른 항목은 절대 1e-12 그대로.
"""
import numpy as np

from common import BASE_V4, BASE_V5, OLD, TOL, maxdiff, new_run, record, require

KEYS = ("beta", "sd", "Q", "lam_e", "v", "mu", "vV", "y", "s_last", "m01", "obj", "obj2", "v2", "bull", "bull2", "W", "W_raw", "mkt_next")
IS_KEYS = ("S_all", "m01", "means", "Qf", "lam_f", "pos", "beta", "sd")
REL_KEYS_OLD = ("obj", "obj2")        # [P3b] 이전 기준(다른 PC) 비교에서만 상대 허용 오차


def align_cols(new, ref):
    """[P3b] 마지막 축 = 고유벡터 번호, 그 앞 축 = 원소. 열마다 기준과의 내적이 음이면 새 쪽 열을 뒤집는다.
    반환 (정렬된 new, 뒤집은 열 비율)."""
    new, ref = np.asarray(new, float), np.asarray(ref, float)
    if new.shape != ref.shape:
        return new, np.nan
    dot = (new * ref).sum(-2, keepdims=True)
    s = np.where(dot < 0, -1.0, 1.0)
    return new * s, float((s < 0).mean())


def _check(name, ref_dir, fname, align=False):
    import pandas as pd
    require(ref_dir / "oos_dump.npz", ref_dir / "is_dump.npz", ref_dir / "strategy_returns.csv")
    new = new_run(name)
    old = np.load(ref_dir / "oos_dump.npz", allow_pickle=True)
    rows = []
    for k in KEYS:
        if align and k == "Q":
            q, sh = align_cols(new["dump"][k], old[k])
            rows.append({"run": name, "item": "oos.Q (부호 정렬 후)", "max_abs_diff": maxdiff(q, old[k]), "flipped_share": sh})
            continue
        if align and k in REL_KEYS_OLD:
            a, b = np.asarray(new["dump"][k], float), np.asarray(old[k], float)
            rel = float((np.abs(a - b) / np.abs(b)).max()) if a.shape == b.shape else np.inf
            rows.append({"run": name, "item": f"oos.{k} (상대 오차)", "max_abs_diff": maxdiff(a, b), "max_rel_diff": rel, "tol": "rel 1e-12"})
            continue
        rows.append({"run": name, "item": f"oos.{k}", "max_abs_diff": maxdiff(new["dump"][k], old[k])})
    rows.append({"run": name, "item": "oos.names", "max_abs_diff": 0.0 if list(new["dump"]["names"]) == list(old["names"]) else np.inf})
    rows.append({"run": name, "item": "oos.factors", "max_abs_diff": 0.0 if list(new["dump"]["factors"]) == list(old["factors"]) else np.inf})
    rows.append({"run": name, "item": "oos.t_next", "max_abs_diff": 0.0 if (new["dump"]["t_next"] == old["t_next"]).all() else np.inf})
    R_old = pd.read_csv(ref_dir / "strategy_returns.csv", index_col=0, parse_dates=True)
    R_new = new["returns"]
    same_cols = list(R_old.columns) == list(R_new.columns)
    rows.append({"run": name, "item": "strategy_returns (all columns)",
                 "max_abs_diff": maxdiff(R_new.values, R_old.values) if same_cols else np.inf})
    oi = np.load(ref_dir / "is_dump.npz", allow_pickle=True)
    for k in IS_KEYS:
        if align and k == "Qf":
            q, sh = align_cols(new["is_"][k], oi[k])
            rows.append({"run": name, "item": "is.Qf (부호 정렬 후)", "max_abs_diff": maxdiff(q, oi[k]), "flipped_share": sh})
            continue
        rows.append({"run": name, "item": f"is.{k}", "max_abs_diff": maxdiff(new["is_"][k], oi[k])})
    for r in rows:
        if r.get("tol") == "rel 1e-12":
            r["pass"] = r["max_rel_diff"] <= TOL
        else:
            r["tol"] = "abs 1e-12"
            r["pass"] = r["max_abs_diff"] <= TOL
        r["exact"] = r["max_abs_diff"] == 0.0
    record(rows, fname)
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows


def test_repro_A_s0_부호정렬후():
    return _check("A_s0", OLD["A_s0"], "repro_A_s0_signaligned.csv", align=True)


def test_repro_B_s0_부호정렬후():
    return _check("B_s0", OLD["B_s0"], "repro_B_s0_signaligned.csv", align=True)


def test_repro_CA_s0_부호정렬후():
    return _check("CA_s0", OLD["CA_s0"], "repro_CA_s0_signaligned.csv", align=True)


def test_repro_v4_capw_nc2():
    return _check("capw_nc2", BASE_V4 / "capw_nc2", "repro_v4_capw_nc2.csv")


def test_repro_v4_capw_nc10():
    return _check("capw_nc10", BASE_V4 / "capw_nc10", "repro_v4_capw_nc10.csv")


def test_repro_v4_base_nc2():
    return _check("base_nc2", BASE_V4 / "base_nc2", "repro_v4_base_nc2.csv")


def test_repro_v4_base_nc10():
    return _check("base_nc10", BASE_V4 / "base_nc10", "repro_v4_base_nc10.csv")


# [P4] baseline_v4 를 가속 전 코드 경로(jm_engine = "python")로도 재현 (기본 사양의 엔진과 무관하게)
def test_repro_v4_capw_nc2_python_engine():
    return _check("capw_nc2_python", BASE_V4 / "capw_nc2", "repro_v4_capw_nc2_python.csv")


# [P4] 새 기준 baseline_v5 (vs_warmup = "drop"). 기준은 가속 전 코드로 만들었고, 여기서는 기본 엔진으로 다시 돌린다.
def test_repro_v5_capw_nc2():
    return _check("v5_capw_nc2", BASE_V5 / "capw_nc2", "repro_v5_capw_nc2.csv")


def test_repro_v5_capw_nc10():
    return _check("v5_capw_nc10", BASE_V5 / "capw_nc10", "repro_v5_capw_nc10.csv")


def test_repro_v5_base_nc2():
    return _check("v5_base_nc2", BASE_V5 / "base_nc2", "repro_v5_base_nc2.csv")


def test_repro_v5_base_nc10():
    return _check("v5_base_nc10", BASE_V5 / "base_nc10", "repro_v5_base_nc10.csv")
