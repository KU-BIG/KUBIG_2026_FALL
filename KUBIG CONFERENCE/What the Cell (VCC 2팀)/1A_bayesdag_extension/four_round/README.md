# 1A: 재선택을 허용한 4라운드 반응 예측 비교

이번 완료 기준은 **평가용 B를 100% 억제했을 때 A/C/D의 평균 발현 변화 RMSE를 0~4라운드로 비교하는 것**이다. 기존 `results/*`의 2라운드·50%/100% 혼합 RMSE 및 `1A_author_reproduction`의 구조 평가와 구분한다. 이 폴더의 본 결과는 `main_four_round_20261122/`이다. 결과 수치와 요구사항별 검증은 `RESULTS.md` 참고.

## 고정 설계

`DESIGN_LOCK.json`을 본 실행 전에 기록했다. 기존 `results/budget_check128_seed20261119/config.json`의 CPU 설정(128 epoch, 4체인, 8 posterior 표본, 표본당 128 모의 세포)을 유지했다. 평가 결과를 보고 학습량이나 기준을 바꾸지 않았다. 기능 확인에만 2 epoch·1라운드의 별도 smoke 실행을 사용했다.

- SCM: 기존 `1A_round1/01_scm_simulation.ipynb`에서 상수와 생성 함수만 로드한다. 네 유전자와 생성 기전을 변경하지 않았다.
- 후보: 매 라운드 A/C/D 전체를 유지한다. 두 방법 모두 재선택을 허용하며 무작위는 매번 각 후보 확률 1/3이다.
- 추천: 기존 BayesDAG `project_response_disagreement`를 그대로 사용한다. posterior별 비표적 평균 반응 변화의 분산을 평균한 **프로젝트 추가 기준**이다. 논문의 edge-entropy 또는 EIG가 아니다. 점수 동률은 A/C/D 순서로 결정한다. 후보 CSV의 `author_edge_entropy`는 기존 API가 반환하는 진단 열일 뿐 선택에 사용하지 않는다.
- 추천 가정 100% 억제, 실제 실험 50% 억제. 학습은 기존 `masked` likelihood를 유지한다. 실제 표적값을 자손 입력으로 유지하고 조작 표적 밀도만 제외한다. 억제율을 학습 likelihood에 넣지 않으므로 추천 가정의 영향과 학습 가정 오류를 구분한다.
- 초기 128행, 회당 새 32행, 최종 256행. 두 방법 모두 같은 seed로 누적 자료를 처음부터 재학습한다. warm-start가 아니다. batch 32, 128 epoch, 초기화/학습 seed 20261119 및 모든 모델 옵션이 같다.
- native posterior 추출은 추가 MCMC 갱신을 하므로 모델의 복사본에서만 실행한다. 추가 갱신 수와 학습 갱신 수는 각 `fit.json`에 기록하고 두 방법의 같은 라운드끼리 일치 검사한다. epoch당 minibatch 수는 누적 행 수와 함께 증가한다.

## 난수와 누출 경계

실험 표본 seed는 `SeedSequence([20261119, 3000, GENES.index(target), 해당 표적의 1부터 시작하는 반복 번호]).generate_state(1)[0]`이다. 방법 이름이나 전체 라운드 번호는 들어가지 않는다. 따라서 같은 표적·같은 반복 번호는 두 방법에 같은 자료를 제공하고, 반복 번호가 증가하면 새로운 모의 표본을 생성한다. 이전 데이터를 복사하여 재선택 표본을 만들지 않는다.

초기 모델을 두 번 실제 학습하여 모델 해시와 예측 snapshot이 정확히 같은지 검사한다. 각 방법은 같은 초기 자료의 복사본, 같은 불변 초기 모델, 독립 snapshot 복사본에서 시작한다. 새 라운드의 모델은 독립적으로 새로 학습한다. 처음 모델이 끝까지 변경되지 않았는지도 검사한다.

B의 조작 결과는 `evaluation_only.npz`와 평가에만 사용한다. 학습 함수는 관측 데이터와 조작 표지만, 추천 함수는 모델과 snapshot 및 A/C/D만 받는다. `observe()`는 B를 거부한다. B 열 자체는 네 유전자 관측 자료에 포함되지만, **B를 조작한 학습 행은 0개**이다. 단순히 표지 값만 확인하지 않고 초기 자료 및 모든 추가 행을 SCM/표적/반복 seed로 재생성하여 검사한다.

평가 SCM은 control과 B 100% 억제 각각 4096개 세포, seed `20261119+9000`을 고정한다. 두 조건은 같은 외생 잡음을 사용하며 그 배열을 저장한다. 예측에도 control/조작에 같은 잡음을 사용한다. posterior 추출 seed는 `seed+100`, 잡음 seed는 별도로 `seed+110`으로 매 라운드·방법에서 고정한다. 저장된 `standard_noise`가 모든 snapshot에서 정확히 같은지 검사한다. 학습한 잡음 평균/scale은 바뀔 수 있다. 이는 표준 난수의 고정이며 학습된 분산까지 고정한다는 뜻은 아니다. 기존 native Gaussian sampler를 유지했다.

## 평가 정의

각 유전자에 대해 `평균(B 100% 억제) - 평균(control)`을 모델과 정답 SCM에서 각각 계산한다. 주 지표는 A/C/D 세 유전자의 변화량 오차 제곱 평균의 제곱근이다. B는 제외하며 50% 평가 결과를 섞지 않는다. 세포별 예측 RMSE 또는 구조 복원 지표가 아니다. `zero_change_rmse`는 모든 변화량을 0으로 예측했을 때의 비교 기준이다.

각 `evaluation.csv`에는 표적·효율·평가 포함 여부·control 평균·조작 평균·변화량을 기록한다. 초기와 4개 라운드, 두 방법으로 총 10개 metric 행을 저장한다. 예측 신경망은 기존 BayesDAG이며 별도 회귀 모델을 도입하지 않았다.

## 실행·재검증

저장소 루트에서 기존 환경을 사용한다. 패키지 설치/변경은 하지 않았다. 기존 확장 환경은 일부 의존성을 `1A_author_reproduction/.venv`에서 읽으므로 해당 환경도 유지해야 한다. 원 환경 정보는 `../logs/environment.json`, 주요 버전은 `../requirements-runtime.txt`에 있다.

```bash
PY=1A_bayesdag_extension/.venv/bin/python
"$PY" -B 1A_bayesdag_extension/scripts/execute_four_round.py --name new_four_round --seconds 1200 --seed 20261119 --epochs 128 --rounds 4
"$PY" -B 1A_bayesdag_extension/scripts/execute_four_round.py --verify --name new_four_round --seconds 120
```

기존 폴더나 로그 이름을 덮어쓰지 않는다. run/verify는 별도 로그를 남기며 종료 코드와 시간, 실행 명령, 시작 커밋, 코드 해시를 기록한다. `code_snapshots/<이름>_<run|verify>/`에는 실행 당시 소스를 보관한다. `run_execution.json`, `run.log`, `verify_execution.json`, `verify.log`는 결과 폴더에도 복사한다.

각 fit와 posterior 추출을 합쳐 180초, 본 프로세스 1200초, 검증 120초 상한이다. 완료된 라운드마다 CSV/JSON과 snapshot을 저장한다. 중단 후 optimizer 중간 상태에서 이어학습하는 기능은 없으며, 새 이름으로 재실행한다.

## 전달 파일

- 설정·출처: `DESIGN_LOCK.json`, 각 실행의 `config.json`, `run_execution.json`, `code_snapshots/`.
- 데이터·조작 표지: `initial/training.csv`, 각 라운드 `added_data.csv`, `added_intervention_mask.csv`, `training.csv`, `intervention_mask.csv`.
- 모델/예측: `fit.json`, `predictive_snapshot.pt`, `adjacency.npy`, `branch_initial_states.json`.
- 선택: `candidate_scores.csv`, `selection_history.json`. 같은 후보가 다시 선택되면 `occurrence`가 증가한다.
- 평가: `evaluation_only.npz`, 각 단계 `evaluation.csv`, `metrics.csv`, `recomputed_metrics.csv`, `comparison.png`.
- 검증: `functional_verification.json`, `artifact_verification.json`, `completion.json`, 로그.

`predictive_snapshot.pt`는 학습된 기전·그래프·잡음을 복원하는 예측용 자료이며 optimizer/MCMC 전체 체크포인트는 아니다. 기존 `scripts/inspect_initial.py:restore_predictor`로 초기 또는 라운드 폴더를 복원할 수 있다. 신뢰하는 로컬 snapshot만 로드한다. native `model/` 폴더는 Git 대상에서 제외하고 삭제하지 않는다.

## 한계와 기존 예비 결과의 구분

단일 seed, 작은 합성 SCM, 고정된 CPU 축소 학습이다. posterior 혼합·수렴이나 실제 유전자에서의 성능, 추천 방식의 일반적 우월성을 입증하지 않는다. SCM의 양의 곱셈 잡음과 BayesDAG Gaussian additive noise는 다르다. masked 학습은 부분 억제의 전체 joint likelihood나 학습 가정 오류를 실험하는 설계가 아니다. 이번의 100% 가정은 추천/예측에만 사용한다.

2라운드 예비 결과는 후보를 한 번씩만 선택했고 50% 및 100% B 평가를 합쳤으며, snapshot 잡음 seed도 라운드마다 달랐다. 따라서 그 대표 RMSE와 이번 주 지표를 같은 수치로 비교하지 않는다. 이번 4라운드 실행을 논문 성능 재현이나 원래 연구 계획 전체의 완성으로 확대 해석하지 않는다.

첫 smoke의 저장 검증은 float32 CSV 출력 정밀도로 실패했다. 계산이나 학습량을 바꾸지 않고 저장 직전에 float64 형식으로 변환하여 원래 float32 값의 정밀도를 보존했다. `smoke_four_round_v2_20261122`에서 재실행·재검증이 통과했다. 실패 로그와 원 결과도 보존한다.

기본 저자 로그의 SHD/NLL 등 미제공 구조·검증 지표는 `nan`으로 표시될 수 있다. 정답 그래프나 검증 세트를 학습기에 전달하지 않아 `print_tracker_sgld`가 넣는 표시값이며 이번 주 지표가 아니다. 최종 전달 감사에서는 TensorBoard에 기록된 실제 loss/p_loss/W_loss/weights_loss를 각 fit의 128 epoch 전체에서 검사하고 `epoch_losses.csv`로 내보낸다.
