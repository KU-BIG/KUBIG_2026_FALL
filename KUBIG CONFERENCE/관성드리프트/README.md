# physics_for_driving — VW Golf 차량 예측 모델 비교

Thunderhill 한계 주행 데이터로 차량 예측 모델(R1–R6, N1·N2·N5)을 학습하고,
개루프 예측 오차와 시뮬레이터 안의 MPPI 주행(폐루프)으로 비교한다.

## 폴더

| 폴더 | 내용 |
|---|---|
| `deep_dynamics/` | 본체 패키지: 제원(`vehicle.py`), 데이터(`data.py`), 모델(`ladder.py`, `hybrid.py`), 학습·평가(`train.py`, `run_train.py`, `evaluate.py`), 시뮬레이터(`p2.py`, `p1.py`), 트랙(`track.py`, `track_osm.py`), 제어기(`mppi.py`) |
| `scripts/` | 실험 실행: MPPI 주행(`run_mppi.py`), 시뮬레이터 맞춤·검증(`fit_p2.py`, `validate_sim.py`), 앙상블 평가, 트랙 만들기, 학습 일괄 실행, 메모리 제한 실행(`limited.sh`) |
| `tests/` | 테스트 (`python tests/run_all.py`) |
| `data/raw/` | Golf 원본 CSV (저장소에 없음, purl.stanford.edu/hh613qz0317) 와 학습·검증·시험 분할 `split.json` |
| `data/tracks/` | 트랙 파일. 썬더힐 West 는 `python -m deep_dynamics.track` 으로 만든다 |
| `results/` | 모델, 평가, MPPI 결과 (저장소에 없음) |
| `docs/` | 보고서, 계획서 (저장소에 없음) |

## 실행

```bash
pip install -e .
python -m deep_dynamics.track                                   # 썬더힐 West 트랙
bash scripts/train_all.sh                                       # 모델 학습 + 개루프 평가
python scripts/fit_p2.py                                        # P2 시뮬레이터 계수
B_MODE=B B_N=50 B_OFF=fail B_REW=vlim_term MPPI_COMPILE=step \
  bash scripts/limited.sh python scripts/run_mppi.py tune3      # 썬더힐 West 에서 λ·잡음 고르기
B_TRACK=tum_budapest B_MODE=B B_N=50 B_OFF=fail B_REW=vlim_term MPPI_COMPILE=step \
  bash scripts/limited.sh python scripts/run_mppi.py fixed 1.0 2.0   # 고른 설정으로 평가 트랙 주행
```

학습·평가는 종경사 입력 설정 `GOLF_THUNDERHILL_G` 만 쓴다. 차량 값은 `deep_dynamics/vehicle.py` 한 곳에 있다.
