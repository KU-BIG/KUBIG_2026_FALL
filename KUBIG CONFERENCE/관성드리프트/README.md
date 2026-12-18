# `evaluate` 브랜치를 `main` 에 병합하면 바뀌는 것

이 문서는 팀원이 자기 에이전트에게 읽혀 설명을 듣기 위한 표 모음이다. 기준: `main` = `3e055c1` (11/27), `evaluate` = 12/18 시점.

## 1. 한눈에

| 항목 | 내용 |
|---|---|
| 병합 방식 | `evaluate` 가 `main` 의 모든 커밋을 포함한다 (47개 앞섬, 0개 뒤처짐). `main` 쪽에서는 충돌 없이 그대로 앞으로 옮겨진다 |
| 변경 규모 | 파일 107개, +1,663줄 / −6,643줄. 대부분 폴더 이동과 안 쓰는 코드 삭제 |
| 포함된 팀 작업 | `shinyoung` 브랜치 전부 포함. `junho` 브랜치의 커밋 1개(`8a367fd`, R1 vs R6 주행 비교)는 포함되지 않음 |
| 저장소에 없는 것 | 원본 CSV, 학습된 모델, 실험 결과(`results/`), 보고서(`docs/`). 다시 만들 수 있어 커밋하지 않는다 |
| 확인 상태 | 테스트 19개 통과. 정리 전·후 코드로 같은 MPPI 주행을 돌려 결과가 같음을 확인 (12/17) |

## 2. 폴더 구조 (경로가 모두 바뀜)

| `main` | `evaluate` | 내용 |
|---|---|---|
| `deep_dynamics/golf/*.py` | `deep_dynamics/*.py` | 본체 패키지. import 는 `deep_dynamics.golf.xxx` → `deep_dynamics.xxx` |
| `experiments/golf/*`, `experiments/limited.sh` | `scripts/` | 실험 실행 스크립트 |
| `tests/golf/*` | `tests/` | 테스트. 실행: `python tests/run_all.py` |
| `deep_dynamics/data/golf/` | `data/raw/` | Golf 원본 CSV (저장소에 없음) 와 `split.json` |
| `experiments/golf/results/tracks/` | `data/tracks/` | 트랙 파일, 실측 폭 `thunderhill_width_points.csv` |
| `experiments/golf/results/` | `results/` | 모델·평가·MPPI 결과 (저장소에 없음) |
| `setup.py` | (삭제) | `pyproject.toml` 하나로 설치 |

## 3. 동작이 달라지는 것

| 항목 | `main` | `evaluate` | 영향 |
|---|---|---|---|
| 차량 값(제원) | `golf/specs.json` (추정 스크립트가 생성, 질량 1777 kg) | `deep_dynamics/vehicle.py` 한 곳 (11/20 제원, 질량 1496.9 kg, 구동 효율 0.699, 바퀴 반지름 0.319 m) | 모델·데이터·시뮬레이터·MPPI 가 모두 여기서 읽는다. `main` 에서 만든 모델·결과와 섞어 쓰면 안 됨 |
| 기본 시뮬레이터 | `sim.py` (단일 궤도·다물체 등 여러 종류) | P2 자전거 `p2.py` (하중 이동·마찰원 있음). 비교용 P1 `p1.py` | 주행 실험의 "정답 세계" 가 P2 로 고정 |
| 모델 종류 | R1–R6 | R1–R6 + N1·N2·N5 (`hybrid.py`, P2 식을 쓰는 모델) | 학습·평가·MPPI 가 N 모델을 함께 다룸 |
| 종방향 입력 | 페달 또는 앞바퀴 힘 | 앞바퀴 힘만 | 페달 방식(AV-21 용) 코드 삭제 |
| 데이터 설정 | `AV21_IAC`, `GTI_THUNDERHILL`, `GOLF_THUNDERHILL(_G)` | `GOLF_THUNDERHILL`, `GOLF_THUNDERHILL_G` | 학습·평가는 종경사 입력 `GOLF_THUNDERHILL_G` 만 쓴다 |
| 학습 손실 | 1스텝·1초 등 선택 | `train_all.sh` 는 1초 손실(roll 25)만 | `run_train.py --roll` 옵션 자체는 남아 있음 |
| 썬더힐 West 트랙 | 기록 주행선 방식과 OSM 방식 | OSM 방식만 (`python -m deep_dynamics.track`) | 트랙 파일은 각자 다시 만든다 |
| MPPI 주행 실행 | `run_b.py`, `run_b_reward.py`, `tune_mppi.py` | `scripts/run_mppi.py` 하나 | 아래 4번 |

## 4. MPPI 주행 (`scripts/run_mppi.py`)

| 항목 | 내용 |
|---|---|
| A 방식 | 기록 주행선과 기록 속도를 따라감. 참고용. 명령 `tune`, `main`, `check`, `report` |
| B 방식 (핵심) | 따라갈 경로·속도 없이 트랙 경계 안에서 전진을 보상. 환경 변수 `B_MODE=B` |
| B 확정 조건 (12/03) | 계획 2초 `B_N=50`, 보상 ①+② `B_REW=vlim_term`, 실제 이탈선에서 벌점 `B_OFF=fail`, λ(가중 폭) 1.0, 잡음 ×2.0, `MPPI_COMPILE=step` |
| 보상 ① `vlim` | 매 스텝, 곡률로 정한 속도 상한을 넘으면 벌점 |
| 보상 ② `term` | 계획 끝에서, 앞 200 m 의 속도 상한까지 제동할 수 있는 속도여야 함 |
| 설정 고르기 | `tune3` (썬더힐 West, 모델 4개 × 난수 2개) → `main3` |
| 평가 트랙 주행 | `B_TRACK=<트랙> ... run_mppi.py fixed 1.0 2.0` (튜닝 없이 West 설정 고정) |
| 평가 트랙 | `thunderhill_east`, `tum_brandshatch`, `tum_budapest`, `tum_oschersleben`, `tum_zandvoort`. West 는 튜닝·참고용 |
| 민감도 옵션 | `B_STEER_DELAY=0.04` (조향 지연), `B_WORLD=p1` (P1 세계) |
| 결과 파일 | `results/mppi_<조건>_<모델>.json`. 같은 조건의 끝난 바퀴는 건너뜀 |

## 5. 삭제된 것

| 분류 | 파일 | 이유 |
|---|---|---|
| 이전 시뮬레이터 | `sim.py`, `dt_golf.py`, `mb_golf.py`, `fit_sim.py`, `calibrate_sim.py`, `compare_sim_models.py`, `compare_lsd.py`, `compare_tire_mirror.py`, `test_sim_dt.py`, `test_sim_mppi.py` | 기본 세계를 P2 로 정함 (11/27) |
| 제원 추정 | `specs.json`, `specs.py`, `golf_specs.py`, `estimate_specs.py`, `drive_force_limit.py` | 제원을 `vehicle.py` 한 곳으로 (11/27) |
| 이전 MPPI 실행 | `run_b.py`, `run_b_reward.py`, `tune_mppi.py`, `run_phase2*.sh`, `run_phase3.sh`, `run_until_done.sh` | `run_mppi.py` 로 대체 |
| 끝난 실험·그림 | `fit_delays.py`, `viz2d.py`, `record_race.py`, `plot_track.py` | 결과 값은 `vehicle.py` 에 반영됨 |
| 다른 차량 | 설정 `AV21_IAC`·`GTI_THUNDERHILL`, 페달 입력 식, `test_ladder_port.py`, `ladder_ref.npz` | Golf 데이터만 쓴다 |
| MPPI 선택지 | 보상 `slip`·`wall`, 가중 폭 진단 기록, 조향 속도 한계, 경계 후보, `tune2`/`main2`, `one` | 결정이 끝난 실험 선택지 |
| 트랙 | 기록 주행선 방식 코드, Norisring 원본 | OSM 방식만 쓴다. Norisring 은 평가 트랙에서 빠짐 |

## 6. 새로 생긴 것

| 파일 | 역할 |
|---|---|
| `deep_dynamics/vehicle.py` | 차량 값 한 곳 (질량, 축 위치, 효율, 감속비, 구동력 상한, 지연) |
| `deep_dynamics/hybrid.py` | N1 (P2 물리), N2 (P2 + 힘 보정), N5 모델 |
| `deep_dynamics/p1.py` | 비교용 P1 세계 (하중 이동·마찰원 없음) |
| `scripts/run_mppi.py` | MPPI 주행 실험 (A·B 방식) |
| `scripts/validate_sim.py` | 시뮬레이터 검증 (다시 작성), 주행용 트랙·세계 만들기 |
| `scripts/eval_ensemble.py` | 시드 앙상블 개루프 평가 |
| `scripts/check_train_setup.py` | 학습 전 설정 점검 |
| `scripts/colab_train_ladder.ipynb` | Colab 학습 노트북 |
| `tests/test_hybrid.py`, `tests/test_grade.py` | N 모델, 경사 입력 테스트 |

## 7. 병합 뒤 각자 할 일

| 할 일 | 방법 |
|---|---|
| 패키지 다시 설치 | `pip install -e .` (패키지 경로가 바뀜) |
| 원본 CSV 옮기기 | `deep_dynamics/data/golf/*.csv` → `data/raw/` |
| 기존 결과 옮기기 | `experiments/golf/results/` 의 모델·결과 → `results/` (예: `results/models/`, `results/sim/p2_fit.json`) |
| 썬더힐 West 트랙 만들기 | `python -m deep_dynamics.track` |
| 자기 코드의 import·경로 고치기 | `deep_dynamics.golf.` → `deep_dynamics.`, `experiments/golf/` → `scripts/` |
| 확인 | `python tests/run_all.py` (실패 0), `python scripts/check_train_setup.py` |
| 진행 중인 브랜치 | `main` 기준 옛 폴더 구조라 병합 시 경로 충돌이 난다. 2번 표대로 파일을 옮긴 뒤 합친다 |

## 8. 알려진 문제

| 문제 | 상태 |
|---|---|
| Colab 노트북이 원격 `shinyoung` 브랜치(옛 구조)를 받아 옴 | 병합 뒤 브랜치 이름을 고쳐야 동작 |
| N 모델(N1·N2·N5)의 저장된 MPPI 결과가 숫자 그대로 재현되지 않음 (랩타임 0.00~0.08초 차이) | 12/03 코드로도 같은 차이가 나서 코드 변경 탓은 아님. 원인 미확인. R 모델은 완전히 일치 |
| `main` 에서 학습한 모델·결과 | 제원(질량 등)이 달라 `evaluate` 결과와 비교할 수 없음. 다시 학습해야 함 |
