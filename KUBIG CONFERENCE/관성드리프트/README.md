# physics_for_driving

VW Golf 의 썬더힐(Thunderhill) 한계 주행 데이터로 차량 동역학 모델을 학습하고, 예측이 정확한 모델일수록 MPPI 주행도 잘하는지 비교하는 저장소다. 패키지 이름은 `deep_dynamics`.

## 구조

```
deep_dynamics/     본체 패키지
  vehicle.py         차량 값(제원). 모든 모듈이 여기서 읽는다
  configs.py         데이터 설정 (기본: GOLF_THUNDERHILL_G, 종경사 입력)
  data.py            원본 CSV → 모델 입력
  ladder.py          모델 R1–R6 (순수 물리 → 블랙박스)
  hybrid.py          모델 N1·N2·N5 (P2 식 기반)
  train.py           학습 규칙          run_train.py  모델 하나 학습
  evaluate.py        개루프 평가 (기록된 입력으로 1초 예측)
  p2.py              기본 시뮬레이터 P2 자전거    p1.py  비교용 P1
  track.py, track_osm.py   썬더힐 West 트랙 만들기
  mppi.py            MPPI 제어기와 폐루프 주행
scripts/           실험 실행
  limited.sh         메모리 제한(5 GB) 실행 래퍼
  check_train_setup.py   학습 전 설정 점검
  train_all.sh       R1–R6 × 시드 3개 학습 + 평가
  eval_ensemble.py   시드 앙상블 평가
  fit_p2.py          P2 계수 맞추기 → results/sim/p2_fit.json
  validate_sim.py    시뮬레이터 검증
  build_new_tracks.py    평가 트랙 만들기 (Thunderhill East, TUM 4개)
  run_mppi.py        MPPI 주행 실험
  colab_train_ladder.ipynb   Colab 학습 노트북
tests/             테스트 (python tests/run_all.py)
data/
  raw/               원본 CSV(저장소에 없음), split.json (학습·검증·시험 분할)
  tracks/            트랙 파일
results/           모델·평가·주행 결과 (저장소에 없음)
```

## 설치

```bash
pip install -e .
```

원본 CSV(약 420 MB)는 [purl.stanford.edu/hh613qz0317](https://purl.stanford.edu/hh613qz0317) 에서 받아 `data/raw/` 에 둔다.

## 실행 순서

```bash
python -m deep_dynamics.track            # 썬더힐 West 트랙 만들기
python tests/run_all.py                  # 테스트
python scripts/check_train_setup.py      # 학습 전 점검
bash scripts/train_all.sh                # 학습 + 개루프 평가 → results/models/
python scripts/fit_p2.py                 # P2 계수 → results/sim/p2_fit.json
python scripts/run_mppi.py tune          # MPPI 설정 고르기
python scripts/run_mppi.py main          # 고른 설정으로 주행 → results/mppi_*.json
```

각 스크립트의 옵션은 파일 맨 위 설명에 있다.

## 저장소에 없는 것

원본 CSV, 썬더힐 West 트랙 파일, 학습된 모델, 실험 결과(`results/`)는 위 명령으로 다시 만들 수 있어 커밋하지 않는다.

## 작업 규칙

`CLAUDE.md` 참고. 라이선스는 GPL-3.0.
