"""P2 세계 검증: 모델 없는 운전자 폐루프 (docs/exp_1125_p2_validation.md). [11/27] P2 전용 (st·다물체 단계 삭제).

  python experiments/golf/validate_sim.py closed_free p2                     # 팀 원본 설정: 시뮬레이터 경사 vu, 조향 속도 한계 없음
  python experiments/golf/validate_sim.py closed_free p2 --grade osm         # [11/27 비교] 시뮬레이터 경사 = OSM 경사 지도
  python experiments/golf/validate_sim.py closed_free p2 --steer-rate data   # [11/27 ablation] 조향 속도 한계 = 데이터 99.9%
  python experiments/golf/validate_sim.py report                             # json → validation.md

시뮬레이터 경사 (--grade): vu = 그 랩의 관성 센서 고도 변화율 Vu / 속력 (0.5 Hz 저역 통과), 위치별 평균 (shinyoung 원본)
                           osm = OSM 경사 지도를 경로에 투영한 값 (트랙 npz 의 grade, 모델 입력·MPPI 와 같은 원천)
결과 키: closed_free_<세계>_<경사>[_sr] (sr = 조향 속도 한계). 출력: experiments/golf/results/sim/validation.json, validation.md
"""
import functools
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from deep_dynamics.golf import data as D  # noqa: E402
from deep_dynamics.golf import vehicle  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "sim")
JS = os.path.join(OUT, "validation.json")
TRACK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "tracks", "thunderhill_recorded.npz")
STEER_DELAYS = (0.0, 0.04, 0.08, 0.12)
GRADES = ("vu", "osm")


def load_json():
    return json.load(open(JS, encoding="utf-8")) if os.path.exists(JS) else {}


def save_json(d):
    os.makedirs(OUT, exist_ok=True)
    json.dump(d, open(JS, "w"), indent=1)


@functools.lru_cache(maxsize=None)
def slope_of(name):
    """파일 → (시각, 경사 rad). 관성 센서 Vu / 속력 (0.5 Hz 2차 저역 통과)."""
    df = D.read_raw(name)
    vu = D.lowpass(df["Vu_mps"].to_numpy(), cutoff=0.5, order=2)
    sp = np.hypot(df["Ve_mps"].to_numpy(), df["Vn_mps"].to_numpy())
    return df["t_s"].to_numpy(), np.arctan2(vu, np.maximum(sp, 1.0))


def lap_info(run=None):
    """run=None: 트랙 기준선을 만든 가장 빠른 랩 (2023-10_8, 검증용). run 을 주면 그 파일에서 가장 빠른 완전한 랩."""
    if run is None:
        return json.load(open(TRACK.replace("_recorded.npz", "_info.json"), encoding="utf-8"))["best_lap"]
    from deep_dynamics.golf.track import best_lap
    b = best_lap([run])
    return dict(run=run, v_mean=b["v_mean"], lap_time=b["lap_time"], t0=b["t0"])


def recorded_track(info=None, grade_src="vu"):
    """기록 주행선 트랙 + 기록 속도(랩 info, 기본은 2023-10_8 가장 빠른 랩)를 위치별로 + 위치별 경사.
    grade_src: "vu" (그 랩의 Vu/속력 위치별 평균, shinyoung 원본) | "osm" ([11/27] 트랙 npz 의 OSM 경사, 모델 입력과 같은 원천)."""
    from deep_dynamics.golf import mppi
    import torch
    info = info or lap_info()
    df = D.read_raw(info["run"])
    t = df["t_s"].to_numpy()
    m = (t >= info["t0"]) & (t <= info["t0"] + info["lap_time"])
    ts, sl = slope_of(info["run"])
    px, py = df["posE_m"].to_numpy()[m], df["posN_m"].to_numpy()[m]
    v = np.hypot(df["Vx_mps"].to_numpy()[m], df["Vy_mps"].to_numpy()[m])
    tr = mppi.Track(TRACK)
    from deep_dynamics.golf.track import project
    # 표본마다 트랙 위치를 찾고 위치별 평균. 출발선 근처는 랩 처음(출발 중)과 끝(달리는 중)이 같은 위치에 겹치므로,
    # 랩 앞쪽 절반의 표본은 트랙 앞쪽 절반에만, 뒤쪽 절반은 뒤쪽 절반에만 쓴다 (11/19: 이전처럼 트랙 점마다 가장 가까운 표본을
    # 고르면 출발 위치가 기준점보다 앞인 랩(2023-10_5)은 기준점 근처가 랩 끝의 31.9 m/s 로 채워져 '달리며 출발'이 됐다)
    n = len(tr.np["x"])
    idx = project(np.c_[tr.np["x"], tr.np["y"]], np.c_[px, py])[0]
    frac = np.linspace(0.0, 1.0, len(idx))
    # [11/25] 절반은 트랙 번호(0 기준)가 아니라 실제 출발 위치에서 잰 거리로 나눈다. 출발이 이음매 직전(2023-10_5 는 2614/2620,
    # 10_8 은 2602/2620)이면 이전 기준은 출발 지점 몇 m 를 랩 끝(32 m/s) 표본으로 채워 정지 출발이 '달리며 출발'이 됐다
    s = (idx - idx[0]) % n
    keep = ~(((frac < 0.5) & (s > n / 2)) | ((frac >= 0.5) & (s < n / 2)))
    cnt = np.bincount(idx[keep], minlength=n)
    has = cnt > 0
    pos = np.arange(n)
    per = lambda val: np.interp(pos, pos[has], (np.bincount(idx[keep], weights=val[keep], minlength=n)[has] / cnt[has]))
    tr.vref = torch.tensor(per(v), dtype=torch.float32, device=mppi.DEV)
    grade = per(sl[m]) if grade_src == "vu" else np.asarray(tr.np["grade"], dtype=float)
    info = dict(info, start_idx=int(idx[0]))  # 이 랩이 실제로 출발한 트랙 위치 (주행도 여기서 시작)
    return tr, grade, info


# ---------------------------------------------------------------- 모델 없는 운전자 (11/19 사용자 결정)
# 시뮬레이터 검증이 학습 모델(R1–R6)에 기대지 않도록, 고전 제어기로 기록 주행선·기록 속도를 따라간다.
#   조향: pure pursuit (앞쪽 경로 한 점을 겨눔) + 언더스티어 보정 + 횡오차 PI.
#         언더스티어 계수 K_us = m/L·(lr/Cf − lf/Cr) 는 제원 추정의 축별 코너링 강성(specs.json)에서 — 학습 모델이 아님
#   속도: 앞쪽(0.3초 뒤 도달할 지점)의 기록 속도를 목표로 PI + 목표 속도 변화·저항·경사를 미리 보상
# 운전 실력이 실제 Stanford 제어기와 다르므로 랩타임 외에 속도·횡오차 추종도 함께 기록한다 (계획서 8-3절의 한계)
FREE = dict(look_t=0.8, look_min=6.0, look_max=30.0, k_ey=0.02, ki_ey=0.01, kp_v=1.0, ki_v=0.1, prev_t=0.3,
            d_max=0.30, dd_max=0.02)


def drive_free(world, tr, v_armed=10.0, v_stall=3.0, gains=FREE, i0=0):
    """tr: mppi.Track (vref = 목표 속도, 1 m 간격). world: p2.P2World (reset·set_pos·step·pose).
    트랙 위치 i0 에서 vref[i0] 속도로 시작해 한 바퀴 (정지 출발이면 vref[i0] ≈ 0.5~1 m/s)."""
    from deep_dynamics.golf import mppi
    P = np.c_[tr.np["x"], tr.np["y"]]
    psi_t, vref, n = tr.np["psi"], tr.vref.detach().cpu().numpy().astype(float), len(P)
    wl, wr = tr.np["width_l"], tr.np["width_r"]
    p = world.p
    Cf_lin, Cr_lin = world.lin_stiffness()  # [11/25] P2 세계 자신의 선형 강성
    L = p.a + p.b
    K_us = p.m / L * (p.b / Cf_lin - p.a / Cr_lin)
    g = gains
    world.reset(P[i0, 0], P[i0, 1], float(psi_t[i0]), max(float(vref[i0]), 0.5), F0=0.0)
    i, prog, last, delta, ie_y, ie_v = i0, 0, i0, 0.0, 0.0, 0.0
    armed, status = False, "timeout"
    ey_log, ev_log = [], []
    max_steps = int(2.0 * float((1.0 / np.maximum(vref, 3.0)).sum()) / vehicle.DT) + 1000
    for step in range(max_steps):
        X, Y, psi = world.pose
        vx, vy, r = world.state
        if not np.isfinite(vx):
            status = "world_nan"
            break
        cand = (i + np.arange(-10, 90)) % n  # 지난 위치 근처에서만 찾음 (트랙이 가까이 지나는 곳에서 건너뛰지 않게)
        i = int(cand[np.argmin((P[cand, 0] - X) ** 2 + (P[cand, 1] - Y) ** 2)])
        ey = -(X - P[i, 0]) * math.sin(psi_t[i]) + (Y - P[i, 1]) * math.cos(psi_t[i])
        d = (i - last) % n
        if d < n / 2:
            prog += d
        last = i
        if abs(ey) > (wl[i] if ey > 0 else wr[i]) + mppi.OFF_TRACK_M:  # [11/19 팀 결정] 차 반폭 0.9 m (이전 2.0)
            status = "off_track"
            break
        armed = armed or vx >= v_armed
        if armed and vx < v_stall:
            status = "stalled"
            break
        if prog >= n - 2:
            status = "finished"
            break
        # 조향
        Ld = float(np.clip(g["look_t"] * vx, g["look_min"], g["look_max"]))
        j = (i + int(round(Ld))) % n
        dx, dy = P[j, 0] - X, P[j, 1] - Y
        alpha = math.atan2(dy, dx) - psi
        kap = 2.0 * math.sin(alpha) / max(math.hypot(dx, dy), 1.0)
        ie_y = float(np.clip(ie_y + ey * vehicle.DT, -5.0, 5.0))
        target = math.atan(L * kap) + K_us * vx * vx * kap - g["k_ey"] * ey - g["ki_ey"] * ie_y
        target = float(np.clip(target, -g["d_max"], g["d_max"]))
        delta += float(np.clip(target - delta, -g["dd_max"], g["dd_max"]))
        # 속도
        jp = (i + max(1, int(round(g["prev_t"] * vx)))) % n
        ev = vref[jp] - vx
        ie_v = float(np.clip(ie_v + ev * vehicle.DT, -5.0, 5.0))
        dv_ds = (vref[(jp + 1) % n] - vref[jp - 1]) / 2.0
        a_cmd = g["kp_v"] * ev + g["ki_v"] * ie_v + vx * dv_ds
        world.set_pos(i)
        F = p.m * a_cmd + vehicle.road_load(vx) + world.g_slope * p.m
        world.step(F, delta)
        ey_log.append(ey)
        ev_log.append(vref[i] - vx)
    T = step * vehicle.DT
    ey_a, ev_a = np.abs(np.array(ey_log or [np.nan])), np.array(ev_log or [np.nan])
    return dict(status=status, finished=status == "finished", progress_frac=prog / n, lap_time=T if status == "finished" else None,
                ey_mean=float(ey_a.mean()), ey_max=float(ey_a.max()), v_err_mean=float(np.mean(np.abs(ev_a))),
                v_err_rms=float(np.sqrt(np.mean(ev_a ** 2))))


WORLD = "p2"  # 세계: "p2" = P2 자전거(p2.P2World.from_fit, 기본), "p1" = P1 자전거 [11/26]. 명령줄 두 번째 인자
GRADE = "vu"  # [11/27] 시뮬레이터 경사 원천 (--grade). 기본 = shinyoung 원본
STEER_RATE = None  # [11/27 ablation] 조향 속도 한계 rad/s (--steer-rate data → vehicle.STEER_RATE_DATA). None = 한계 없음 (원본)


def make_world(**kw):
    """기본 세계 (11/27 사용자 결정: P2). 지연 = vehicle.DEFAULT_DELAYS + kw 의 delays (조향 지연 등)."""
    from deep_dynamics.golf import p1, p2
    d = dict(vehicle.DEFAULT_DELAYS)
    d.update(kw.pop("delays", None) or {})
    kw.setdefault("steer_rate", STEER_RATE)
    return (p1.P1World if WORLD == "p1" else p2.P2World).from_fit(delays=d, **kw)


def result_key(prefix="closed_free"):
    return f"{prefix}_{WORLD}_{GRADE}" + ("_sr" if STEER_RATE is not None else "")


TUNE_LAP_RUN = "2023-10_5"  # 운전자 설정을 고르는 랩: 두 번째로 빠른 실제 랩 (108.2 s). 검증 랩(2023-10_8)과 다른 파일
FREE_GRID = dict(prev_t=(0.1, 0.2, 0.3), kp_v=(0.5, 1.0, 2.0))


def stage_closed_free(res):
    """폐루프 근사 검증, 모델 없는 운전자.
    1. 운전자 설정(속도 미리보기 시간, 속도 비례 이득)을 다른 랩(TUNE_LAP_RUN)에서 그 랩의 기록 시간에 가장 가깝게 고른다
       (검증 랩에 맞추면 검증을 저절로 통과시키는 셈이므로). 조향 지연 0
    2. 그 설정으로 검증 랩(2023-10_8)을 조향 지연 4가지로 돈다. 판정: 랩타임이 기록 ±2% (가장 가까운 조향 지연)."""
    tr_t, grade_t, info_t = recorded_track(lap_info(TUNE_LAP_RUN), GRADE)
    grid = []
    for pt in FREE_GRID["prev_t"]:
        for kp in FREE_GRID["kp_v"]:
            gains = dict(FREE, prev_t=pt, kp_v=kp)
            r = drive_free(make_world(grade_by_idx=grade_t), tr_t, gains=gains, i0=info_t["start_idx"])
            r = dict(prev_t=pt, kp_v=kp, **r, rel_err=((r["lap_time"] - info_t["lap_time"]) / info_t["lap_time"]) if r["finished"] else None)
            grid.append(r)
            print("tune", json.dumps(r, ensure_ascii=False), flush=True)
    best = min((r for r in grid if r["finished"]), key=lambda r: abs(r["rel_err"]))
    gains = dict(FREE, prev_t=best["prev_t"], kp_v=best["kp_v"])
    tr, grade, info = recorded_track(grade_src=GRADE)
    lap_rec = info["lap_time"]
    rows = []
    for sd in STEER_DELAYS:
        w = make_world(delays=dict(steer=sd), grade_by_idx=grade)
        r = drive_free(w, tr, gains=gains, i0=info["start_idx"])
        r = dict(steer_delay=sd, **r, rel_err=((r["lap_time"] - lap_rec) / lap_rec) if r["finished"] else None)
        rows.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    fin = [r for r in rows if r["finished"]]
    pick = min(fin, key=lambda r: abs(r["rel_err"])) if fin else None
    res[result_key()] = dict(world=WORLD, grade=GRADE, steer_rate=STEER_RATE, lap_record=lap_rec, gains=gains, runs=rows,
                              tune_lap=dict(info_t, grid=grid),
                              steer_delay=pick["steer_delay"] if pick else None,
                              passed=bool(pick and abs(pick["rel_err"]) <= 0.02))


def stage_report(res):
    """closed_free_* 결과를 모두 → validation.md (설정별 한 절)."""
    L = ["# P2 세계 검증 — 모델 없는 운전자 (docs/exp_1125_p2_validation.md)", ""]
    for key in sorted(k for k in res if k.startswith("closed_free_")):
        c = res[key]
        L += [f"## {key} (세계 {c['world']}, 시뮬레이터 경사 {c.get('grade', 'vu')}, 조향 속도 한계 {c.get('steer_rate') or '없음'}, "
              f"기록 랩타임 {c['lap_record']:.2f} s)", "",
              "학습 모델을 쓰지 않는 고전 제어기(pure pursuit + 언더스티어 보정 + 속도 PI)로 기록 주행선·기록 속도를 따라감.",
              f"운전자 설정은 다른 랩({c['tune_lap']['run']}, 기록 {c['tune_lap']['lap_time']:.2f} s)에서 고름: 속도 미리보기 {c['gains']['prev_t']} s, 속도 비례 이득 {c['gains']['kp_v']}", "",
              "| 미리보기 (s) | 비례 이득 | 결과 | 랩타임 (s) | 그 랩 기록 대비 |", "|---|---|---|---|---|"]
        for q in c["tune_lap"]["grid"]:
            L.append(f"| {q['prev_t']} | {q['kp_v']} | {q['status']} | {q['lap_time'] or float('nan'):.2f} | "
                     f"{100 * q['rel_err'] if q['rel_err'] is not None else float('nan'):+.1f}% |")
        L += ["", "검증 랩:", "",
              "| 조향 지연 (s) | 결과 | 진행률 | 랩타임 (s) | 기록 대비 | 횡오차 평균 / 최대 (m) | 속도 오차 평균 / RMS (m/s) |", "|---|---|---|---|---|---|---|"]
        for q in c["runs"]:
            L.append(f"| {q['steer_delay']} | {q['status']} | {q['progress_frac']:.3f} | {q['lap_time'] or float('nan'):.2f} | "
                     f"{100 * q['rel_err'] if q['rel_err'] is not None else float('nan'):+.1f}% | {q['ey_mean']:.2f} / {q['ey_max']:.2f} | "
                     f"{q['v_err_mean']:.2f} / {q['v_err_rms']:.2f} |")
        L += ["", f"선택한 조향 지연 {c['steer_delay']} s. 판정(랩타임 기록 ±2%): **{'통과' if c['passed'] else '미달'}**", ""]
    open(os.path.join(OUT, "validation.md"), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("closed_free", "report"))
    ap.add_argument("world", nargs="?", default="p2", choices=("p2", "p1"))
    ap.add_argument("--grade", default="vu", choices=GRADES)
    ap.add_argument("--steer-rate", default=None, choices=("data",))
    a = ap.parse_args()
    WORLD, GRADE = a.world, a.grade
    STEER_RATE = vehicle.STEER_RATE_DATA if a.steer_rate == "data" else None
    res = load_json()
    {"closed_free": stage_closed_free, "report": stage_report}[a.stage](res)
    if a.stage != "report":
        save_json(res)
