"""[11/25] MPPI 랩 비교 (A·B 방식) 를 P2 세계에서: "예측이 정확한 모델일수록 주행도 잘하는가".

  python experiments/golf/run_b_p2.py tune                 # MPPI 설정 고르기: λ × 잡음 9개 × 모델 4개 (시드 0)
  python experiments/golf/run_b_p2.py main                 # 고른 설정으로 모델 × 시드 0·1·2
  python experiments/golf/run_b_p2.py report               # → results/mppi_p2_<방식><계획 스텝>.md (개루프 1초 RMSE 와 나란히)
  [11/27] B_OFF body|fail (이탈 벌점선), B_STEER_RATE data (조향 속도 한계), B_GRADE vu|osm (시뮬레이터 경사), B_REW vlim|term (B 보상 항목) → 결과 파일 이름에 붙음
  (환경 변수 B_MODELS="R5" 로 이 프로세스가 돌릴 모델 고르기 → 모델별로 동시에 돌릴 수 있음, 결과 results/mppi_p2_<방식><계획 스텝>_<모델>.json. B_MODE A|B (기본 A), B_N 계획 스텝 (기본 25).
   B_MAXT 로 최대 주행 시간 s)

조건 (run_b.py 와 같은 B 방식, 세계만 P2)
  세계   : p2.P2World.from_fit() (results/sim/p2_fit.json), 브레이크 지연 (fit_delays), 조향 지연 0 (exp_1125_p2_validation.md 4절)
  트랙   : validate_sim.recorded_track() (검증 랩 2023-10_8 기록선, 경계 폭, 위치별 경사), 그 랩의 출발 위치에서 정지 출발
  MPPI   : mode B (경로·목표 속도 없이 경계 안 전진 보상), 후보 1024, 계획 1초 (25스텝), 이탈 0.9 m
  모델   : results/models/<모델>_s<시드>_roll25.pt (11/25 재학습, GOLF_THUNDERHILL_G)
  튜닝   : 모델 하나에 맞추지 않도록 4개 모델 합산 (완주 수 → 랩타임 중앙값 → 진행률 중앙값, tune_mppi.py 와 같은 순위)
이미 끝난 조합은 건너뛴다 → 중단돼도 다시 실행하면 이어서 함.
"""
import itertools
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from deep_dynamics.golf import mppi  # noqa: E402

RES = os.path.join(HERE, "results")
MODELS = os.path.join(RES, "models")  # [11/27] 공유 모델을 우리 기본 위치로 (shinyoung: models_1125)
OUT = os.path.join(RES, "b_p2.json")
LAMS = (0.1, 0.3, 1.0)
NOISE = (0.5, 1.0, 2.0)
RUNGS = tuple(os.environ.get("B_MODELS", "R1,R4,R2,R5").split(","))
N = int(os.environ.get("B_N", 25))
MODE = os.environ.get("B_MODE", "A")  # [11/25] A 기본: 팀원도 B·1초는 54회 모두 실패 (golf_results_phase2.md 8절)
TUNE_RUN = "2023-10_5"
REC = 108.20 if MODE == "A" else 107.28  # A: 튜닝 랩 2023-10_5 기록, B: 검증 랩 2023-10_8 기록
WORLD = os.environ.get("B_WORLD", "p2")  # [11/26] 정답 세계: p2 (기본, 사용자 결정) | p1 (비교용)
# [11/27 ablation] 이탈 벌점선 B_OFF: body = 방식 기본 (B: 경계 안쪽 0.9 m, 차체가 닿기 시작) | fail = 실제 이탈 판정과 같은 선 (경계 밖 0.9 m)
#                  조향 속도 한계 B_STEER_RATE: 없음(기본) | data (vehicle.STEER_RATE_DATA)
#                  시뮬레이터 경사 B_GRADE: vu (기본, 팀 원본) | osm
OFF = os.environ.get("B_OFF", "body")
STEER = os.environ.get("B_STEER_RATE", "")
GRADE = os.environ.get("B_GRADE", "vu")
# [11/27] B 보상 항목 B_REW (11/23 ablation 을 P2 에서): "" 없음 | vlim ① 곡률 속도 상한 | term ② 계획 끝 제동 가능 속도 | vlim_term ① + ② [12/02] (mppi.B_REWARDS)
REW = os.environ.get("B_REW", "")
assert OFF in ("body", "fail") and STEER in ("", "data") and GRADE in ("vu", "osm") and REW in ("", "vlim", "term", "vlim_term")
# [12/02 사용자 결정] 새 트랙 B_TRACK (results/tracks/<이름>_center.npz, 예 tum_budapest, thunderhill_east). "" = 썬더힐 West 검증 랩 (기존).
#   기준선 = 중앙선, 시뮬레이터 경사 = 트랙 파일 grade (모델 입력과 같은 원천; TUM 은 0), 0번 지점에서 NEW_V0 로 정지 출발,
#   시간 제한 = 2 × (썬더힐 기록 / 썬더힐 이론 랩타임) × 이 트랙 이론 랩타임 (썬더힐의 "기록 2배" 와 같은 기준). 튜닝 없이 썬더힐 설정 고정
TRACK_NAME = os.environ.get("B_TRACK", "")
NEW_V0 = 1.0
PREFIX = ("mppi" + (f"_trk-{TRACK_NAME}" if TRACK_NAME else "") + f"_{WORLD}_{MODE}{N}" + ("" if OFF == "body" else "_offfail") + ("_sr" if STEER else "") + ("" if GRADE == "vu" else "_osm")
          + (f"_{REW}" if REW else ""))
THRESH = os.path.join(RES, "b_thresholds.json")


def thresholds():
    """B 보상 문턱 (데이터 20개 파일, 11/23 과 같은 계산. 질량·효율과 무관한 측정값). 한 번 계산해 results/b_thresholds.json 에 둠.
    ay_max: 실제 옆 가속도 dvy/dt + vx·r 의 |값| 상위 1% (10 Hz 저역 통과 → 25 Hz, 정지 제외; 이전 estimate_specs.est_ay_target)
    a_brk : 앞뒤 가속도 dvx/dt − r·vy 의 하위 1% 크기 (10 Hz 저역 통과 200 Hz, vx > 5 m/s; 이전 run_b_reward.thresholds)"""
    if os.path.exists(THRESH):
        return json.load(open(THRESH))
    from deep_dynamics.golf import data as D
    AY, AX = [], []
    for n in D.available():
        df = D.read_csv(n)
        f = D.lowpass(df[["Vx_mps", "Vy_mps", "yawRate_radps"]].to_numpy(float))
        g = f[::D.EVERY]
        k = g[:, 0] >= D.V_STOP
        AY.append((np.gradient(g[:, 1], D.DT) + g[:, 0] * g[:, 2])[k])
        vx, vy, r = (f[400:-400, i] for i in range(3))
        k = vx > 5
        AX.append((np.gradient(vx, 1.0 / D.FS) - r * vy)[k])
    th = dict(ay_max=float(np.percentile(np.abs(np.concatenate(AY)), 99)), a_brk=float(-np.percentile(np.concatenate(AX), 1)),
              n_files=len(D.available()))
    json.dump(th, open(THRESH, "w"), indent=1)
    return th
MINE = os.path.join(RES, f"{PREFIX}_{'_'.join(RUNGS)}.json")  # 이 프로세스가 쓰는 파일 (모델별로 나눠 동시에 돌려도 안 겹침)


BASE = f"mppi_{WORLD}_{MODE}{N}"  # [11/27] 기준 설정 (body·한계 없음·vu). 변형 설정의 λ·잡음은 이 튜닝 결과를 씀 (변수 하나만 바꾸려고)


def load(prefix=None):
    """같은 (방식, 계획 길이, 설정) 의 파일을 모두 합쳐 읽음. 모델 이름이 붙은 파일만 (변형 설정 파일과 섞이지 않게)."""
    import glob
    prefix = prefix or PREFIX
    runs = []
    for p in sorted(glob.glob(os.path.join(RES, f"{prefix}_[RN][0-9]*.json"))):
        runs += json.load(open(p))["runs"]
    return {"runs": runs}


def append(row):
    d = json.load(open(MINE)) if os.path.exists(MINE) else {"runs": []}
    d["runs"].append(row)
    tmp = MINE + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, MINE)


def lap(rung, seed, lam, noise, tag, mppi_seed=None):
    """seed: 모델 파일 시드이자 MPPI 후보 난수 시드. mppi_seed 를 주면 후보 난수만 그 값 ([11/29] 튜닝용 100, 평가 시드와 겹치지 않게)."""
    import torch
    import validate_sim as V
    from deep_dynamics.golf.configs import GOLF_THUNDERHILL_G as CFG
    from deep_dynamics.golf.ladder import load_model
    from deep_dynamics.golf import vehicle
    V.WORLD, V.GRADE = WORLD, GRADE
    V.STEER_RATE = vehicle.STEER_RATE_DATA if STEER else None
    # A: 기록선 + 튜닝 랩 2023-10_5 의 위치별 기록 속도, 그 랩 출발 위치 (팀원 tune_mppi.py 와 같음). B: 검증 랩, 목표 속도 안 씀
    v0, maxt_track = None, None
    if TRACK_NAME:
        assert MODE == "B", "새 트랙은 B 방식만 (기록 속도 없음)"
        TD = os.path.join(RES, "tracks")
        tr = mppi.Track(os.path.join(TD, f"{TRACK_NAME}_center.npz"))
        grade = np.asarray(tr.np.get("grade", np.zeros(tr.n)), dtype=float)
        info = dict(start_idx=0)
        theo = lambda t: float((1.0 / np.maximum(t.vref.detach().cpu().numpy(), 3.0)).sum())  # 1 m 간격 이론 속도 → 랩타임
        ref = mppi.Track(os.path.join(TD, "thunderhill_center.npz"))
        maxt_track = 2.0 * (107.28 / theo(ref)) * theo(tr)
        v0 = NEW_V0
    else:
        tr, grade, info = V.recorded_track(V.lap_info(TUNE_RUN), GRADE) if MODE == "A" else V.recorded_track(grade_src=GRADE)
    model = load_model(os.path.join(MODELS, f"{rung}_s{seed}_roll25.pt"), CFG, mppi.DEV)
    w = V.make_world(delays=dict(steer=0.0), grade_by_idx=grade)
    maxt = float(os.environ.get("B_MAXT", 0)) or maxt_track
    res, log = mppi.episode(model, w, tr, N=N, seed=seed if mppi_seed is None else mppi_seed, i0=info["start_idx"], v0=v0, v_armed=10.0, mode=MODE, lam=lam,
                            sigma=tuple(noise * s for s in mppi.SIGMA_FORCE), max_time=maxt,
                            off_margin=None if OFF == "body" else -mppi.OFF_TRACK_M,
                            rew=dict(kind=REW, **{k: v for k, v in thresholds().items() if k != "n_files"}) if REW else None)
    row = dict(kind=tag, rung=rung, seed=seed, mppi_seed=mppi_seed, compile=mppi.COMPILE or None, extra=mppi.EXTRA or None, track=TRACK_NAME or None, lam=lam, noise=noise, N=N, mode=MODE, off=OFF, steer_rate=V.STEER_RATE, grade=GRADE, rew=REW or None,
               fail_track_m=None if res["finished"] else (float(log["idx"][-1]) if log["idx"] else None),
               ms_per_step=1000.0 * res["wall_s"] / max(len(log["vx"]), 1),
               vx_max=float(max(log["vx"])) if log["vx"] else None, max_time=maxt,
               **{k: res[k] for k in ("status", "finished", "progress_m", "progress_frac", "lap_time", "time_s", "ey_mean", "ey_max", "wall_s")})
    print(json.dumps(row, ensure_ascii=False), flush=True)
    del model
    return row


def done(d, **k):
    return any(all(r.get(a) == b for a, b in k.items()) for r in d["runs"])


def run(tag, combos):
    for rung, seed, lam, noise in combos:
        if done(load(), kind=tag, rung=rung, seed=seed, lam=lam, noise=noise, compile=mppi.COMPILE or None, extra=mppi.EXTRA or None):  # [12/01] 컴파일·[12/03] 경계 후보 여부가 같은 바퀴만 재사용
            continue
        append(lap(rung, seed, lam, noise, tag))


def summarize(runs):
    laps = [r["lap_time"] if r["finished"] else math.inf for r in runs]
    return dict(n=len(runs), finished=sum(r["finished"] for r in runs), median_lap=float(np.median(laps)),
                median_progress=float(np.median([r["progress_frac"] for r in runs])))


TUNE_RUNGS = ("R1", "R4", "R2", "R5")  # 설정 고르기에 쓰는 모델 (고정: 모델별 프로세스에서도 같은 설정을 고르게)


def chosen():
    d = load(BASE)
    rows = []
    for lam, nz in itertools.product(LAMS, NOISE):
        R = [r for r in d["runs"] if r["kind"] == "tune" and r["lam"] == lam and r["noise"] == nz and r["rung"] in TUNE_RUNGS]
        if len(R) == len(TUNE_RUNGS):
            rows.append(dict(lam=lam, noise=nz, **summarize(R)))
    best = min(rows, key=lambda z: (-z["finished"], z["median_lap"], -z["median_progress"])) if rows else None
    return best, rows


# [11/29 사용자 결정] 조건별 재튜닝 (tune2 → main2): 조건(벌점선·보상·계획 길이)마다 자기 λ·잡음을 고른다.
#   후보 난수 = TUNE_MPPI_SEED (평가 시드 0·1·2 와 겹치지 않음), 모델 = 시드 0, 모델 TUNE_RUNGS 합산, 순위 = 완주 수 → 랩타임 중앙값 → 진행률 중앙값.
#   범위: 가운데 3×3 (λ 0.1·0.3·1.0 × 잡음 0.5·1·2) 에서 시작. 가장 좋은 설정의 이웃(아래 단계에서 ±1)이 다 시험되지 않았으면 더 시험한다
#   (가장 좋은 설정이 범위 가장자리면 범위를 넓힘). 단계 끝(λ 0.03·3.0, 잡음 0.25·4.0)에서 멈춤.
TUNE_MPPI_SEED = 100
LAM_LEVELS = (0.03, 0.1, 0.3, 1.0, 3.0)
NOISE_LEVELS = (0.25, 0.5, 1.0, 2.0, 4.0)


def chosen2():
    d = load()
    rows = []
    for lam, nz in itertools.product(LAM_LEVELS, NOISE_LEVELS):
        R = [r for r in d["runs"] if r["kind"] == "tune2" and r["lam"] == lam and r["noise"] == nz and r["rung"] in TUNE_RUNGS]
        if len(R) == len(TUNE_RUNGS):
            rows.append(dict(lam=lam, noise=nz, **summarize(R)))
    best = min(rows, key=lambda z: (-z["finished"], z["median_lap"], -z["median_progress"])) if rows else None
    return best, rows


def tune2():
    todo = list(itertools.product(LAM_LEVELS[1:4], NOISE_LEVELS[1:4]))
    while True:
        for lam, nz in todo:
            for R in TUNE_RUNGS:
                if not done(load(), kind="tune2", rung=R, seed=0, lam=lam, noise=nz):
                    append(lap(R, 0, lam, nz, "tune2", mppi_seed=TUNE_MPPI_SEED))
        best, rows = chosen2()
        i, j = LAM_LEVELS.index(best["lam"]), NOISE_LEVELS.index(best["noise"])
        tested = {(z["lam"], z["noise"]) for z in rows}
        nb = [(LAM_LEVELS[a], NOISE_LEVELS[b]) for a in range(max(0, i - 1), min(len(LAM_LEVELS), i + 2))
              for b in range(max(0, j - 1), min(len(NOISE_LEVELS), j + 2))]
        todo = [x for x in nb if x not in tested]
        print("tune2 best", best, "더 시험", todo, flush=True)
        if not todo:
            return best


# [12/01 사용자 결정] 튜닝 보완 (tune3 → main3): 벌점선 = 실제 이탈선 확정, 계획 2·4초만.
#   표본: 모델 TUNE_RUNGS 4개 × 후보 난수 TUNE3_SEEDS 2개 = 설정당 8바퀴. 컴파일 여부(MPPI_COMPILE)가 같은 tune3 바퀴만 씀 (12/01: tune2 재사용 안 함)
#   순위: 랩타임 중앙값 (실패 = 무한대; 과반이 완주하면 빠른 설정이 이김) → 완주 수 → 진행률 중앙값
#   범위: λ 0.01–10, 잡음 ×0.125–×8 (7단계). 가운데 3×3 에서 시작, 가장 좋은 설정의 이웃이 다 시험될 때까지 넓힘
TUNE3_SEEDS = (100, 101)
LAM_LEVELS3 = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
NOISE_LEVELS3 = (0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def _tune3_rows(d, lam, nz):
    return [r for r in d["runs"] if r["kind"] == "tune3" and r["lam"] == lam and r["noise"] == nz and r.get("compile") == (mppi.COMPILE or None) and r.get("extra") == (mppi.EXTRA or None)
            and r["rung"] in TUNE_RUNGS and r.get("mppi_seed") in TUNE3_SEEDS and r["seed"] == 0]


def chosen3():
    d = load()
    rows = []
    for lam, nz in itertools.product(LAM_LEVELS3, NOISE_LEVELS3):
        R = _tune3_rows(d, lam, nz)
        if len(R) == len(TUNE_RUNGS) * len(TUNE3_SEEDS):
            rows.append(dict(lam=lam, noise=nz, **summarize(R)))
    best = min(rows, key=lambda z: (z["median_lap"], -z["finished"], -z["median_progress"])) if rows else None
    return best, rows


def tune3():
    todo = list(itertools.product(LAM_LEVELS3[2:5], NOISE_LEVELS3[2:5]))
    while True:
        for lam, nz in todo:
            for ms in TUNE3_SEEDS:
                for R in TUNE_RUNGS:
                    if not any(r["rung"] == R and r["mppi_seed"] == ms for r in _tune3_rows(load(), lam, nz)):
                        append(lap(R, 0, lam, nz, "tune3", mppi_seed=ms))
        best, rows = chosen3()
        i, j = LAM_LEVELS3.index(best["lam"]), NOISE_LEVELS3.index(best["noise"])
        tested = {(z["lam"], z["noise"]) for z in rows}
        nb = [(LAM_LEVELS3[a], NOISE_LEVELS3[b]) for a in range(max(0, i - 1), min(len(LAM_LEVELS3), i + 2))
              for b in range(max(0, j - 1), min(len(NOISE_LEVELS3), j + 2))]
        todo = [x for x in nb if x not in tested]
        print("tune3 best", best, "더 시험", todo, flush=True)
        if not todo:
            return best


def report():
    d = load()
    best, rows = chosen()
    ol = json.load(open(os.path.join(RES, "eval_roll25.json")))["openloop"]["all"]
    L = [f"# MPPI 랩 비교 ({MODE} 방식, {WORLD.upper()} 세계)", "", f"{'튜닝 랩 2023-10_5 기록선·기록 속도' if MODE == 'A' else '검증 랩 2023-10_8'} 출발 위치에서 정지 출발, 계획 {N * mppi.DT:g}초, 후보 1024, 조향 지연 0. 기록 랩타임 {REC} s.", "",
         "## MPPI 설정 고르기 (시드 0, 모델 4개 합산)", "", "| λ | 잡음 배수 | 완주 | 랩타임 중앙값 (s) | 진행률 중앙값 |", "|---|---|---|---|---|"]
    for z in rows:
        L.append(f"| {z['lam']}{' **선택**' if z is best else ''} | {z['noise']} | {z['finished']}/{z['n']} | {z['median_lap']:.2f} | {z['median_progress']:.3f} |")
    L += ["", "## 본 실험: 고른 설정, 시드 0·1·2", "",
          "| 모델 | 개루프 1초 RMSE vx / vy / r | 완주 | 랩타임 (완주한 것) | 진행률 평균 | 횡오차 평균 / 최대 (m) | 실패 위치 | ms/스텝 |",
          "|---|---|---|---|---|---|---|---|"]
    for rung in sorted({r["rung"] for r in d["runs"] if r["kind"] == "main"}):
        R = [r for r in d["runs"] if r["kind"] == "main" and r["rung"] == rung]
        if not R:
            continue
        e = [ol[k]["1.00s"] for k in ol if k.startswith(rung + "_s")]
        rm = " / ".join(f"{np.mean([x[q] for x in e]):.3f}" for q in ("vx", "vy", "r"))
        laps = [r["lap_time"] for r in R if r["finished"]]
        lt = ", ".join(f"{x:.2f}" for x in laps) if laps else "–"
        fails = ", ".join(f"{r['status']} {r['progress_frac']:.0%}" for r in R if not r["finished"]) or "–"
        L.append(f"| {rung} | {rm} | {len(laps)}/{len(R)} | {lt} | {np.mean([r['progress_frac'] for r in R]):.1%} | "
                 f"{np.mean([r['ey_mean'] for r in R]):.2f} / {max(r['ey_max'] for r in R):.2f} | {fails} | {np.mean([r['ms_per_step'] for r in R]):.0f} |")
    open(os.path.join(RES, PREFIX + ".md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tune":
        run("tune", [(R, 0, lam, nz) for lam, nz in itertools.product(LAMS, NOISE) for R in RUNGS])
    elif cmd == "main":
        best, rows = chosen()
        assert best and len(rows) == len(LAMS) * len(NOISE), "튜닝이 아직 다 안 끝남"
        run("main", [(R, s, best["lam"], best["noise"]) for s in (0, 1, 2) for R in RUNGS])
    elif cmd == "tune2":  # [11/29] 이 조건(B_OFF·B_REW·B_N)의 λ·잡음 고르기, B_MODELS 는 무시하고 TUNE_RUNGS
        tune2()
    elif cmd == "main2":  # 이 조건에서 고른 설정으로 B_MODELS × 시드 0·1·2 (같은 조건·설정의 이전 main 결과가 있으면 재사용: 같은 주행)
        best, rows = chosen2()
        assert best, "tune2 가 아직 없음"
        run("main", [(R, s, best["lam"], best["noise"]) for s in (0, 1, 2) for R in RUNGS])
    elif cmd == "tune3":  # [12/01] 보완 튜닝 (B_MODELS 무시, TUNE_RUNGS × 난수 2개)
        tune3()
    elif cmd == "main3":  # 보완 튜닝으로 고른 설정으로 B_MODELS × 시드 0·1·2 (같은 조건·설정의 이전 main 결과는 재사용)
        best, rows = chosen3()
        assert best, "tune3 가 아직 없음"
        run("main", [(R, s, best["lam"], best["noise"]) for s in (0, 1, 2) for R in RUNGS])
    elif cmd == "fixed":  # [12/01 시험] 정한 λ·잡음으로 B_MODELS × 시드 0·1·2 (컴파일 동등성 확인용): fixed 1.0 1.0
        run("main", [(R, s, float(sys.argv[2]), float(sys.argv[3])) for s in (0, 1, 2) for R in RUNGS])
    elif cmd == "check":  # [11/26] 팀원 11/19 A 방식 선택 설정(λ 0.3, 잡음 ×0.5)으로 시드 0 한 랩씩: 완주하는지
        run("check", [(R, 0, 0.3, 0.5) for R in RUNGS])
    elif cmd == "one":  # 시간 재기: one R5 0.3 1.0
        print(lap(sys.argv[2], 0, float(sys.argv[3]), float(sys.argv[4]), "probe"))
    else:
        report()
