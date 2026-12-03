# Golf 파이프라인 코드 맵 (11/27 다시 씀, 12/03 정리 — 팀 공유 병합, 브랜치 `team-share-1126` 기준)

목적: **어떤 값이 어디서 만들어져 어디로 흘러가는지**를 한눈에 본다. 값 하나를 바꿀 때 무엇을 다시 돌려야 하는지(변인 통제)를 이 맵으로 판단한다.
코드·데이터 흐름을 바꾸면 이 파일도 함께 고친다 (CLAUDE.md 규칙).

표기: 파일 경로는 저장소 기준. `results/` = `experiments/golf/results/`. 🔶 = 결정 대기·선택 항목 (4절).

[11/27 사용자 결정] 팀 공유(shinyoung, `team_share_1126`)를 정식으로: 제원 = 11/20 제원(`vehicle.py` 한 곳), 기본 세계 = P2 자전거,
모델·평가·P2 계수 = 공유 파일. st·다물체 시뮬레이터, main 제원 추정(`specs.json`, `estimate_specs`) 코드와 결과는 삭제
(다물체·이중 궤도 코드는 원격 `archive/sim-multibody-4wheel-1122`, st 는 main `7247770` 이력).

## 1. 전체 흐름

```mermaid
flowchart LR
  subgraph SRC["원천 데이터·외부 자료"]
    CSV[("주행 CSV 20개<br/>deep_dynamics/data/golf<br/>200 Hz")]
    SPLIT[("split.json<br/>학습 14 · 검증 3 · 시험 3")]
    OSM[("OSM 노면선<br/>results/tracks/thunderhill_osm.json (커밋)")]
    WID[("실측 폭 14곳<br/>thunderhill_width_points.csv")]
  end

  VEH["deep_dynamics/golf/vehicle.py (커밋, 11/20 제원)<br/>m 1496.9 · lf/lr 1.026/1.604 · 앞 제동 몫 0.75 · η 0.699<br/>바퀴 0.319 m · 감속비 · 저항 176/0.40 · 제동 하한 −6000<br/>구동력 상한표 · 지연 35+20 ms"]

  TRK["track.py → track_osm.py (팀 판)"]
  TRKF[("results/tracks/thunderhill_*.npz<br/>recorded · center · mincurv<br/>boundary = OSM 경사 지도")]

  subgraph CORE["deep_dynamics/golf"]
    DATA["data.py<br/>Fxf = η·구동력 − 앞 제동력<br/>load_run(road='grade') → OSM 경사"]
    CFG["configs.GOLF_THUNDERHILL(_G)<br/>m · lf/lr · 앞 제동 몫 · Cr0/Cr2 ← vehicle<br/>타이어·Iz 초기값 (shinyoung 값)"]
    LAD["ladder.py · hybrid.py · train.py · run_train.py<br/>R1–R6, N1·N2 (P2 물리 기반), N5"]
    P2["p2.py (+ p1.py 비교용)<br/>P2World: RK4 0.01 s, 하중 이동·마찰원<br/>Actuator(지연) · 힘 범위 ← vehicle<br/>조향 속도 한계 없음 (11/27 결정)"]
    MPPI["mppi.py<br/>힘 범위 ← vehicle, 모델 입력 경사 = 트랙 npz (OSM)<br/>실제 이탈 0.9 m (경계 밖)<br/>B 벌점선 off_margin (12/01 실제 이탈선 확정, 인자 B_OFF=fail)<br/>MPPI_COMPILE=step: 굴리기 한 스텝 컴파일 (3–10배 빠름, 반올림 차이로 주행이 미세하게 다름)"]
    EVAL["evaluate.py · eval_ensemble.py"]
  end

  FIT["experiments/golf/fit_p2.py<br/>학습 파일 1초 롤아웃, OSM 경사"]
  P2F[("results/sim/p2_fit.json (공유)")]
  MOD[("results/models/*.pt + .json (공유 54개)")]
  EVJ[("results/eval_roll25.* · ensemble_roll25.* (공유)")]

  subgraph EXP["시뮬레이터·MPPI 실험"]
    VAL["validate_sim.py closed_free p2<br/>recorded_track: 출발 이음매 수정 (팀)<br/>시뮬레이터 경사 = 그 랩의 Vu/속력 (11/27 결정)"]
    RUNB["run_b_p2.py (A·B 방식, 계획 N)<br/>B_OFF · B_REW (① vlim · ② term · ①+② vlim_term) · B_TRACK (새 트랙)<br/>tune3/main3: 설정당 8바퀴 튜닝 (후보 난수 100·101) · fixed: 정한 설정으로 주행"]
    DIAG["diag_mppi_weights.py<br/>MPPI.stats 가중 폭 진단 (기본 꺼짐)"]
  end
  VALJ[("results/sim/validation.json")]
  BJ[("results/mppi_p2_<방식><N>[_변형]_<모델>.json")]

  VEH --> DATA & CFG & P2 & MPPI
  CSV --> DATA
  SPLIT --> DATA
  OSM & WID --> TRK --> TRKF
  TRKF -->|"경사 지도"| DATA
  CFG --> LAD
  DATA --> LAD --> MOD --> EVAL --> EVJ
  DATA --> EVAL
  DATA --> FIT --> P2F --> P2
  TRKF --> MPPI
  P2 & TRKF --> VAL --> VALJ
  P2 & MPPI & TRKF & MOD --> RUNB --> BJ
  P2 & MPPI & MOD --> DIAG
  EVJ -->|"보고서에 개루프 오차 나란히"| RUNB
  CSV -->|"Vu/속력 (경사 vu 일 때)"| VAL
```

## 2. 경사(노면 기울기) 원천

```mermaid
flowchart LR
  G2["② 관성 센서 Vu / 속력<br/>validate_sim.slope_of (그 랩, 위치별 평균)"]
  G3["③ OSM 경사 지도<br/>track_osm → boundary.npz → data.grade_at / 경로 npz grade"]
  G3 --> M1["학습 데이터 입력 (R1–R6, N)"]
  G3 --> M2["MPPI 가 모델에 넣는 경사"]
  G3 --> M3["evaluate"]
  G3 --> F1["fit_p2 (P2 계수 맞춤)"]
  G2 -->|"썬더힐 West (팀 원본, 11/27 결정)"| S1["시뮬레이터 경사: validate_sim · run_b_p2"]
  G3 -->|"새 트랙 (기록 랩 없음, 12/02)"| S1
```

- [결정 11/27] 시뮬레이터 경사는 팀 원본 ② (모델·MPPI 는 ③). 11/21 main 은 시뮬레이터도 ③이었다. 모델 없는 운전자 검증 랩타임 차이 0.04 s (+0.82% vs +0.78%) 로 작아 팀 코드를 따름. OSM 선택 코드는 12/03 정리 때 삭제 (git 이력 `c76311b` 이전). 새 트랙은 기록 랩이 없어 트랙 파일 경사를 씀 (TUM 0).

## 3. 값을 바꾸면 다시 돌려야 하는 것

모든 차량 값은 `deep_dynamics/golf/vehicle.py` 한 곳이다 (11/27).

| 바꾸는 값 | 직접 쓰는 곳 | 다시 돌릴 것 (순서대로) |
|---|---|---|
| MASS, LF/LR, BRAKE_FRONT, CR0/CR2 | `configs` (모델 물리 식·초기값), P2 고정값, 운전자 앞먹임 | fit_p2 → 재학습 54개 → evaluate → validate_sim → run_b_p2 |
| DRIVE_EFF, WHEEL_R, GEARS | `data` 의 모든 Fxf (학습·fit_p2 입력) | (구동력 상한표 다시 추정) → fit_p2 → 재학습 → evaluate → validate_sim → run_b_p2 |
| F_BRAKE_MIN, FORCE_CAP, DEFAULT_DELAYS | P2 세계 힘 범위·지연, MPPI 후보 힘 범위 | validate_sim → run_b_p2 |
| MPPI `off_margin` (`B_OFF`), B 보상 (`B_REW`, 문턱 `results/b_thresholds.json` = 데이터 20개 파일) | MPPI 계획 비용만 | run_b_p2 tune3 → main3 (조건마다 λ·잡음 다시 고름) |
| `MPPI_COMPILE` (없음 / step) | MPPI 계산 방식만 (같은 결과 통계, 바퀴별로는 다를 수 있음: 27바퀴 중 26 같음, 12/01) | 같은 조건 안에서 섞지 않음: 결과 행의 `compile` 으로 구분, 재사용도 같은 값끼리만 |
| 이탈 판정 `mppi.OFF_TRACK_M` | episode, 모델 없는 운전자 | validate_sim → run_b_p2 |
| 트랙 (경계·경사 지도·경로) | 학습 입력 경사, fit_p2, MPPI, 이탈 판정 | 재학습 → evaluate → fit_p2 → validate_sim → run_b_p2 |
| p2_fit.json | P2 세계 | validate_sim → run_b_p2 |
| split.json | 모든 것 | 전부 |

## 4. 결정·남은 항목 (12/03 갱신)

| # | 내용 | 상태 |
|---|---|---|
| 1 | 시뮬레이터 경사: 팀 원본 vu vs OSM (모델 입력과 같은 원천) | **결정 11/27: 팀 원본 vu.** 모델 없는 운전자 랩타임 차이 0.04 s (+0.82% vs +0.78%). MPPI 비교는 중단 |
| 2 | P2 조향 속도 한계 (데이터 99.9% 0.5365 rad/s) | **결정 11/27: 팀 원본 (한계 없음).** 한계: 모델 없는 운전자가 스스로 0.5 rad/s (dd_max 0.02 / 0.04 s) 로 조향해 한계가 작동할 기회가 없었음 (차이 없음을 확인한 것은 아님). MPPI 도 조향 변화를 스텝당 0.02 rad (0.5 rad/s) 로 스스로 제한. 선택 코드는 12/03 삭제 |
| 3 | MPPI B 벌점선(경계 안 0.9 m)과 실제 이탈(경계 밖 0.9 m)이 다름 (팀원 우려). 두 값이 따로 바뀌며 생김 (`d15ba43` 벌점선, `c4491a2` 이탈 2.0→0.9 m) | **결정 12/01: 실제 이탈선 (`B_OFF=fail`).** 근거 `docs/exp_1127_mppi_b_offmargin.md` |
| 4 | 조향 지연 0 (P2 원본, exp_1125_p2_validation.md 4절) | B 방식에서 0.04 s 민감도 확인 제안 (팀 문서) |
| 5 | N1·N2 는 P2 와 같은 물리 식 기반 → P2 세계에서 구조적으로 유리할 수 있음 | 결과 해석 시 조건으로 표기 |
| 6 | B 방식 조건 | **결정 12/02: 계획 2초 + ① + 실제 이탈선, λ 1.0·잡음 ×2.0.** ① + ② 는 새 트랙에서 152/162 완주 (① 만 81/162), 확정 조건으로 바꿀지 결정 대기 (`docs/exp_1202_reward12_tracks.md`) |
| 7 | MPPI 가 엔진 힘을 약 55% 만 씀 (모든 모델) | 원인: 후보 비중이 거의 균등 (λ 1.0 × 비용 중앙값, 실효 후보 약 930/1024) 해 좋은 후보가 묻힘. 경계 후보 추가는 효과 없음 (코드 12/03 삭제). 비중을 날카롭게 하면 실패하는 이유는 조사하지 않기로 함 (12/03 사용자 결정) |
