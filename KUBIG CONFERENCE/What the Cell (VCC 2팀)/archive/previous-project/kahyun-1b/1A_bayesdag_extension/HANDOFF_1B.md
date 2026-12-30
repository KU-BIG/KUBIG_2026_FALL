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
