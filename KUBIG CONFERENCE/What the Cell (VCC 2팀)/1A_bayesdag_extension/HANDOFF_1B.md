# 1B 전달 자료

## 이어서 할 수 있는 일

저장한 초기 BayesDAG의 그래프, 학습된 비선형 기전과 잡음을 복원하여, 억제율 가정별 후보 점수와 예측 반응을 학습 없이 다시 계산할 수 있다. 초기 데이터를 같은 seed로 재학습하면 모델과 posterior가 같은지도 실행 중 검사하였다.

```bash
1A_bayesdag_extension/.venv/bin/python -B 1A_bayesdag_extension/scripts/inspect_initial.py --initial 1A_bayesdag_extension/results/main_seed20261119/initial --alpha 1.0
1A_bayesdag_extension/.venv/bin/python -B 1A_bayesdag_extension/scripts/inspect_initial.py --initial 1A_bayesdag_extension/results/main_seed20261119/initial --alpha 0.5
```

출력에는 `author_edge_entropy`와 `project_response_disagreement` 두 열이 있다. 전자는 논문 기준이며 억제율을 직접 사용하지 않는다. 후자는 추가한 기준이며 BayesDAG posterior별 비표적 평균 반응 변화의 분산이다. 후자의 값이 크면 해당 가정에서 모델 표본들의 예상 반응이 더 다르다는 의미이다. 정보이득이나 정답 실험의 유용성과 같은 값은 아니다.

## 전달할 파일

| 목적 | 파일 |
|---|---|
| 설명과 결과 | `README.md`, `RESULTS.md`, 이 문서 |
| 실행과 모델 확장 | `scripts/`, `vendor/`, `source_manifest.json`, `requirements-runtime.txt` |
| 초기 데이터 | `results/<실행명>/initial/training.csv`, `intervention_mask.csv`, `fit.json` |
| 초기 예측 상태 | `initial/predictive_snapshot.pt`, `initial/adjacency.npy` |
| 후보와 선택 | `initial_candidate_scores.csv`, `candidate_scores.csv`, `selection_history.json` |
| 실제 추가 자료 | 각 방법/라운드의 `added_data.csv`, `training.csv`, `intervention_mask.csv` |
| 평가 | `metrics.csv`, 각 라운드의 `evaluation.csv`, `comparison.png` |
| 검증 근거 | `results/validation.json`, `logs/`, `results/artifact_audit.json` |

가상환경, 캐시와 원 `model/best_model.pt`는 전달 대상에서 제외한다. 고정된 예측 snapshot은 별도로 포함하며 로컬에서 생성한 신뢰할 수 있는 파일만 로드한다. snapshot은 예측용 텐서이고 optimizer나 진행 중인 MCMC를 이어가는 완전한 상태가 아니다. 재학습에는 저장된 초기 자료와 seed를 사용한다.

## 실험을 확장할 때 유지할 조건

초기 자료, 실제 억제율, 회당 표본 수, 학습 seed와 epoch 수를 같게 둔다. 현재 예제의 실제 억제율은 50%이며 가정은 100% 또는 50%이다. 추천 후보는 A/C/D이고 B는 독립 평가용이다. 점수 확인 후 원하는 차이가 나타나는 표적만 고르지 않는다. 같은 추천이 나온 경우도 그대로 기록한다.

현재 기본 재학습은 `masked` 방식이다. 조작 표적의 밀도만 제외하고 실제 관측값은 자손 기전의 입력에 그대로 둔다. 이렇게 하면 추천의 차이에 따른 영향을 학습에서의 억제율 오해와 분리해서 볼 수 있다. 별도 `scaled` 방식은 억제율을 likelihood에도 넣으며 `fit_model`의 인수로 사용할 수 있다. 정확한 100% 가정에 실제 비영 표적값이 들어가면 support mismatch 오류가 정상 동작이다. 이를 0으로 덮어써 해결하면 안 된다.

## 남아 있는 결정

1. 억제율에 따른 첫 추천의 변화를 연구하려면 추가 반응 기준을 사용할지, 다른 억제율 인식 acquisition을 검토할지 정해야 한다. 저자 edge-entropy 자체는 이 비교의 첫 추천을 바꾸지 않는다.
2. 이번 학습량에서 반응을 충분히 학습했는지 먼저 판단해야 한다. 실행 성공과 좋은 반응 모델의 확보는 별개의 조건이다. `RESULTS.md`의 변화 없음 기준과 함께 비교한다.
3. 학습 가정의 오류까지 연구하려면 scaled 방식에서 실제/가정 효율이 모두 1 미만인 조건부터 검증하거나, 완전 억제에서도 남는 발현/관측 잡음의 정의를 먼저 정해야 한다.

현재 자료로 기능 확인과 예비 분석은 가능하다. 기존 계획의 본실험이 모두 준비되었다고 간주하지 않는다.

## 2026-11-22 추가: 4라운드·B 100% 전용 평가

새 인계 위치는 `four_round/main_four_round_20261122/`이다. 이전 2라운드 결과를 대체하거나 덮어쓰지 않는다. 이번에는 후보 A/C/D를 매 라운드 유지하고 재선택 시 새로운 32행을 생성한다. 같은 표적의 같은 반복 번호에는 두 방법이 같은 표본을 받는다. 추천은 기존 **project_response_disagreement**이며 논문의 edge-entropy나 EIG가 아니다. 가정 100%·실제 50%, 기존 masked 학습을 유지한다.

주 지표는 B를 100% 억제했을 때 A/C/D의 control 대비 평균 변화 RMSE이다. 50% 평가와 합치지 않는다. `metrics.csv`의 `B_full_non_target_response_rmse`가 주 지표이며 0~4라운드, 두 방법 총 10행이다. 이전 `non_target_response_rmse` 혼합 지표와 직접 비교하지 않는다.

다음 자료를 함께 넘긴다.

- `four_round/README.md`, `four_round/RESULTS.md`, `four_round/DESIGN_LOCK.json`: 정의·설정·검증과 해석.
- `scripts/run_four_round.py`, `verify_four_round.py`, `execute_four_round.py`: 새 실행 경로. 기존 신경망·masked 학습 구현은 `bayesdag_extension.py`를 그대로 재사용한다.
- 본 결과 폴더의 `config.json`, `run_execution.json`, `run.log`, `verify_execution.json`, `verify.log`: 명령·코드 버전·상한·시간·실행 증거.
- `branch_initial_states.json`, `initial/`, `initial_recreated/`: 동일 초기 상태 및 재생성 증거.
- `candidate_scores.csv`, `selection_history.json`: 후보 점수·선택·표적 반복 번호·실험 seed.
- 각 라운드의 `added_data.csv`, `added_intervention_mask.csv`, `training.csv`, `intervention_mask.csv`, `fit.json`, `predictive_snapshot.pt`: 누적 학습과 복원 가능한 예측 상태.
- `evaluation_only.npz`, 각 단계 `evaluation.csv`, `metrics.csv`, `recomputed_metrics.csv`, `comparison.png`: 고정 평가 자료와 결과. 평가 전용 B 조작 자료를 학습 입력으로 합치지 않는다.
- `functional_verification.json`, `artifact_verification.json`, `completion.json`: 실제 재검증 결과.
- `four_round/code_snapshots/`: 실행 당시 코드 사본. `model/`은 Git에서 제외하며 예측용 snapshot을 사용한다.

저장 결과의 검증은 학습을 다시 하지 않고 snapshot을 복원해 후보 점수·선택·B 100% 반응·RMSE를 재계산한다. 동시에 추가 표본을 SCM으로 재생성해 재선택 표본의 새로움, B 조작의 학습 배제, 누적 자료/표지 정렬과 예산 일치를 검사한다. 자세한 재실행 명령은 새 README에 있다.

이번 구현은 요청된 소규모 4라운드 비교의 완료 여부와, 좋은 반응 모델·수렴·일반적 추천 우월성을 구분한다. 단일 SCM/seed 및 Gaussian 모델과 실제 곱셈 잡음의 차이는 남는다. 학습 가정 오류를 다루는 scaled likelihood 실험은 이번 비교에 포함하지 않았다.
