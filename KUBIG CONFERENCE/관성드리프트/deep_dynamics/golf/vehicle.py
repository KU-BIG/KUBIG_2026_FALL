"""Golf 차량 값 — 한 곳 (11/27 사용자 결정: 11/20 제원, shinyoung 학습 모델·P2 세계와 같은 정의).

데이터 입력(data.py), 모델 설정(configs.py), P2·P1 세계(p2.py, p1.py), MPPI 힘 범위(mppi.py)가 모두 여기서 읽는다.
값은 shinyoung configs.GOLF_THUNDERHILL, data.py, sim.py(11/19) 와 같고, 동료가 main 용으로 모은 p2.py(3e055c1) 블록을 옮긴 것.
  질량·축거·무게 몫: 11/18 estimate_specs (직진 구간 2단계 회귀, 앞 무게 몫 0.61 가정). 추정 코드는 git 이력 (shinyoung, 74f4104 이전)
  구동 효율 0.699, 바퀴 반지름 0.319 m, 감속비: 11/19 추정 (2개 파일)
  앞 제동 몫 0.75: 20개 파일 중앙값 0.749
  지연: fit_delays.py 11/19 (브레이크 순수 35 ms + 1차 20 ms, 엔진 0). 조향 지연 0 (docs/exp_1125_p2_validation.md 4절)
  구동력 상한: 속도 구간별 데이터 상위 1% (효율 0.699 포함, shinyoung drive_force_limit.py 출력)
"""
import math

import numpy as np

G = 9.81
DT = 0.04                            # 제어 간격 (모델·MPPI 한 스텝)

MASS = 1496.9                        # kg
LF, LR = 1.026, 1.604                # 무게중심 → 앞/뒤 차축 (m), 축거 2.63
BRAKE_FRONT = 0.75                   # 제동력 중 앞바퀴 몫
DRIVE_EFF = 0.699                    # 구동계 효율 (엔진 토크 신호 → 바퀴 힘). Fxf = η·구동력 − 앞 제동력
WHEEL_R = 0.319                      # 바퀴 반지름 (m)
GEARS = (8.8, 5.65, 3.93, 3.0)       # 전체 감속비
CR0, CR2 = 176.0, 0.40               # 굴림 (N)·공기 (N/(m/s)²) 저항: 모델 물리 초기값이자 운전자·MPPI 앞먹임
F_BRAKE_MIN = -6000.0                # 제동 하한 (N)
DEFAULT_DELAYS = dict(brake=(0.035, 0.02), engine=(0.0, 0.0))
# [11/27 ablation] 조향 속도 한계 후보 (rad/s): 데이터 자동 조향 99.9% (main estimate_specs.est_steer_rate, 11/21).
# 기본 세계에는 넣지 않는다 (None = shinyoung P2 원본). p2.P2World(steer_rate=STEER_RATE_DATA) 로 켠다
STEER_RATE_DATA = 0.5365

# 속도 구간 [v_lo, v_hi) 별 구동력 상위 1% (N)
FORCE_CAP = [(0, 2, 2565), (2, 4, 3664), (4, 6, 4840), (6, 8, 6616), (8, 10, 7154), (10, 12, 7096), (12, 14, 6788),
             (14, 16, 6691), (16, 18, 6730), (18, 20, 6421), (20, 22, 5669), (22, 24, 5148), (24, 26, 4556),
             (26, 28, 4482), (28, 30, 4308), (30, 32, 3962), (32, 34, 2984)]
POWER_BINS = (28.0, 32.0)            # 이 구간 평균 출력으로 32 m/s 이상을 F = P / v 로 이어 씀


def force_cap_table():
    """→ (속도 격자, 구동력 상한). 구간 가운데 속도에 값, POWER_BINS 이상은 평균 출력 P 로 F = P / v."""
    t = np.asarray(FORCE_CAP, dtype=float)
    vc = 0.5 * (t[:, 0] + t[:, 1])
    keep = t[:, 1] <= POWER_BINS[1]
    pw = (t[:, 2] * vc)[(t[:, 0] >= POWER_BINS[0]) & keep].mean()
    v_ext = np.arange(POWER_BINS[1] + 1.0, 80.0, 2.0)
    return np.r_[vc[keep], v_ext], np.r_[t[keep, 2], pw / v_ext]


_CAP = force_cap_table()


def force_cap(v):
    """속도 v (m/s, 스칼라 또는 배열) → 구동력 상한 (N)."""
    return np.interp(v, *_CAP)


def road_load(v):
    """굴림·공기 저항 (N)."""
    return CR0 * math.copysign(1.0, v) + CR2 * v * v
