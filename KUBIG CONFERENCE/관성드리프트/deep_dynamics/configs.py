"""차량별 설정. 모델 구조는 ladder.py 하나이고, 차가 바뀌면 여기 값만 바뀜.

GOLF_THUNDERHILL : 본 실험 차량. [11/27] 차량 값(질량·축거·앞 제동 몫·저항 초기값)은 vehicle.py 한 곳에서 읽는다 (11/20 제원)
"""
from dataclasses import replace

from . import vehicle as V
from .ladder import VehicleConfig

# ------------------------------------------------------------ VW Golf (Stanford hh613qz0317, Thunderhill West) — 본 실험
# 제원 (vehicle.py 에 값, 근거는 아래): 11/18 estimate_specs 추정
#   m 1496.9 kg, 구동계 효율 0.699 : 직진 제동·구동 구간 2단계 회귀 (같은 방법이 GTI 질량을 +5.3% 로 맞춤)
#   [변경 11/19] 클러치 신호 수정(data.drive_force)과 엔진 브레이크 포함(estimate_specs.two_stage) 뒤 다시 추정. 이전 1444.5 kg, 0.697
#   축거 2.63 m, 앞 무게 몫 0.61 → lf 1.026, lr 1.604 : 가정 (lf 는 데이터로 정해지지 않음. GTI −20%, AV-21 −52%)
#   Iz 1797 : lf 고정 회귀값. 초기값으로만 쓰고 학습
#   Cr0 176 N, Cr2 0.40 : 일반 승용차 값 (굴림 0.012·m·g, 0.5·1.2·0.30·2.2). 초기값으로만 쓰고 학습
# 타이어 초기값: 정적 축하중 앞 8956 N, 뒤 5729 N × 측정 μ 1.2 → Df 10750, Dr 6870.
#   B 는 B·C·D 가 회귀한 선형 코너링 강성(앞 82.7, 뒤 72.3 kN/rad)과 맞게: 6.1, 8.4
# 앞 제동 몫 0.75 [변경 11/19, 이전 0.658]: 20개 파일, 속도 > 5 m/s·네 바퀴 제동력 합 ≥ 2 kN 표본의 중앙값 0.749
#   (파일별 0.744~0.754). 이전 0.658 은 정차 중(앞뒤 압력이 같음) 표본이 섞인 값이었다 (문서 5-5). lon = Fxf = 0.699·구동력 − 앞 제동력 (N), golf/data.py
GOLF_THUNDERHILL = VehicleConfig(
    name="GOLF_THUNDERHILL", m=V.MASS, lf=V.LF, lr=V.LR, dt=0.04, hist=8,
    brake_front_share=V.BRAKE_FRONT, axle_fmax0=(10750.0, 6870.0),
    phys=[
        ("Bf", 6.1, 2.0, 30.0), ("Cf", 1.3, 0.5, 2.0), ("Df", 10750.0, 100.0, 25000.0), ("Ef", -0.5, -2.0, 0.0),
        ("Br", 8.4, 2.0, 30.0), ("Cr", 1.3, 0.5, 2.0), ("Dr", 6870.0, 100.0, 25000.0), ("Er", -0.5, -2.0, 0.0),
        ("Cr0", V.CR0, 0.0, 2000.0), ("Cr2", V.CR2, 0.0, 3.0), ("Iz", 1797.0, 800.0, 4000.0),
        ("kb", 0.0, -1.5, 1.5),   # 뱅크 중력 성분 이득 (Golf 데이터 bank_rad 사용)
        ("ds", 0.0, -1.0, 1.0)],
    note="lon = Fxf (N). 200 Hz → 10 Hz 저역 통과 → 8개마다 1개 (dt 0.04). 차량 값은 vehicle.py",
)

# [11/19 팀 결정] 경사 입력 (우리 방식): 같은 차량 값 + use_grade. 학습 데이터 u = [Fxf, delta, bank=0, grade]
#   (data.load_run(road="grade"): 경사는 트랙 지도 data/tracks/thunderhill_boundary.npz 의 grade,
#    좌우 기울기는 0 — 데이터 bank_rad 열은 센서와 안 맞고 시뮬레이터·MPPI 도 평평한 길이므로). 물리 식 dvx 에 −g·sin(경사)
GOLF_THUNDERHILL_G = replace(GOLF_THUNDERHILL, name="GOLF_THUNDERHILL_G", use_grade=True,
                             note=GOLF_THUNDERHILL.note + " + 경사 채널 (use_grade, bank=0)")

ALL = {c.name: c for c in (GOLF_THUNDERHILL, GOLF_THUNDERHILL_G)}


def road_of(cfg):
    """설정에 맞는 데이터 노면 열: 'grade' ([bank=0, grade]) 또는 'bank' (이전, 데이터 bank_rad)."""
    return "grade" if getattr(cfg, "use_grade", False) else "bank"


def cfg_of_model(pt_path, default=GOLF_THUNDERHILL):
    """학습한 모델(.pt) 옆 .json 의 cfg 이름으로 설정을 고른다 (run_train 이 저장). 없으면 default."""
    import json
    import os
    js = os.path.splitext(pt_path)[0] + ".json"
    if os.path.exists(js):
        return ALL.get(json.load(open(js)).get("cfg"), default)
    return default
