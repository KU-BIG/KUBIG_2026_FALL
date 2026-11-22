# 1C 관측 학습 모델의 완전 억제 반응 점검

기존 1A 실험 추천 비교와 별개인 모델 점검이다. 1A의 2라운드 예비 반응 결과나 4라운드 구조 평가를 이번 결과로 사용하지 않는다. 모델·지표·판정 기준은 [DESIGN_LOCK.md](DESIGN_LOCK.md)에 채점 전에 고정했다. 최종 수치와 판정은 [RESULTS.md](RESULTS.md)를 참고한다.

## 환경과 실행

저장소 시작 상태는 `1a-author-reproduction`, `f57cf4781892603b2961ebc1c22b4bdd513fb3dc`이다. 기존 `1A_bayesdag_extension/.venv/bin/python`과 extension의 vendor BayesDAG, `1A_author_reproduction/.venv`의 기존 라이브러리를 재사용한다. Python 3.12.3, PyTorch 2.2.2, NumPy 1.26.4, pandas 2.2.3. 설치나 기존 환경 변경은 없다. 세부 버전은 environment.json, 원 저자 코드 출처/파일 SHA는 `../1A_bayesdag_extension/source_manifest.json`, 이번 실행 코드 SHA와 사본은 `code_snapshots/`에 있다. 1A 원본 파일은 수정하지 않았다.

저장소 루트에서 아래 순서로 재실행한다. 새 이름을 사용해야 하며 기존 결과/로그가 있으면 중단한다. 학습을 모두 끝낸 후에만 조작 정답 채점이 가능하다.

```sh
PYTHONDONTWRITEBYTECODE=1 1A_bayesdag_extension/.venv/bin/python 1C_model_check/scripts/execute.py smoke --name new_smoke
PYTHONDONTWRITEBYTECODE=1 1A_bayesdag_extension/.venv/bin/python 1C_model_check/scripts/execute.py fit --name new_run
PYTHONDONTWRITEBYTECODE=1 1A_bayesdag_extension/.venv/bin/python 1C_model_check/scripts/execute.py evaluate --name new_run
PYTHONDONTWRITEBYTECODE=1 1A_bayesdag_extension/.venv/bin/python 1C_model_check/scripts/execute.py verify --name new_run
```

실행 한도는 smoke 180초, 학습 전체 900초 및 시드별 240초, 평가 180초, 검증 240초이다. 시드별 자료·모델을 저장하고 BayesDAG native best checkpoint도 보존한다. 재개 학습 기능은 추가하지 않았다. 실패 시 같은 폴더에 덮어쓰지 말고 로그를 확인해 새로운 이름으로 실행한다. 중단된 학습은 완료로 간주하지 않는다. 최종 예측용 posterior는 고정 128 epoch 종료 상태에서 생성하며 native best checkpoint와 구분한다. posterior 추출에는 기존 저자 구현의 추가 업데이트가 포함된다.

## 방법

세 시드마다 무처리 256개를 학습 128/검증 128로 분리한다. BayesDAG는 기존 masked 경로에 전부 0인 mask를 전달하여 관측 likelihood만 사용한다. 회귀 모델은 기존 `select_candidates`로 부모 수 최대 2인 모든 DAG의 학습 전처리/회귀를 적합하고 관측 검증 NLL로 하나를 선택한다. 정답 edge를 사용하는 기존 `run_seed`는 호출하지 않는다.

회귀는 log 발현을 RBF/tanh/상호작용 특징의 ridge 회귀로 적합한 lognormal DAG이다. 관측에서 선택한 DAG의 위상 순서로 생성하되 표적 값을 0으로 고정하여 그 영향을 자손에 전파한다. 자체 신규 회귀 모델을 도입한 것이 아니다. 양수/lognormal 가정, 최대 부모 수 제한, 검증 기반 그래프 선택은 BayesDAG와 다른 가정/활용 방식이다. 구조 식별 정답을 어느 모델에도 제공하지 않는다.

예측은 각 모델의 독립 잡음으로 4096개, 정답은 별도 SCM 잡음으로 4096개를 생성한다. 각 모델 내부에서 control과 억제에 같은 잡음을 쓰며 평가 잡음은 모든 모델 채점에 동일하다. 예측 잡음과 평가용 정답 잡음은 분리한다. A/B/C/D 100% 억제의 비표적 3개 평균 변화 RMSE를 계산한다. 50% 억제는 섞지 않는다. 변화 없음은 모든 변화 0이다.

방향 문턱은 학습 평균에서만 계산한 `max(0.01, 0.05*abs(mean))`이다. 수치적으로 작은 변화는 near_zero로 구분하며 생물학적 유의성이라고 해석하지 않는다. 정답 RMSE가 0인 조건의 오차 비율은 빈칸이며 절대 오차는 평균에서 제외하지 않는다.

## 전달 파일

주 결과 폴더: `results/observational_3seeds_v1/`

- `config.json`, `fit_lock.json`: 고정 설정 및 평가 이전 자료/모델 SHA.
- `predictions.csv`: 모든 시드·표적·모델·유전자의 실제/예측 평균 변화, 방향, 오차, 포함 여부, 학습 평균 대비 백분율. 직접 표적 행은 `included=False`.
- `metrics.csv`, `seed_summary.csv`, `target_summary.csv`: 조건별/시드별/표적별 RMSE. macro는 12조건 RMSE의 산술평균.
- `rmse_comparison.png`, `response_changes.png`, `direction_magnitude_summary.csv`: 성능과 변화 크기 비교.
- `decision.json`: 사전 기준 판정 및 각 조건 충족 여부.
- `verification.json`, `recomputed_metrics.csv`: 저장 상태·자료로 예측/정답을 다시 생성해 지표 재계산.
- `epoch_losses.csv`, `support_diagnostics.csv`: 학습 loss와 생성 시 부모 입력의 학습 범위 이탈 진단.
- 시드별 `observational_splits.npz`, `validation.csv`, `all_graph_scores.csv`, `regression_model.json`, `regression_prediction_noise.npy`, `observational_diagnostics.csv`, `fit_complete.json`.
- 시드별 `bayesdag/training.csv`, `intervention_mask.csv`, `fit.json`, `predictive_snapshot.pt`, `adjacency.npy`: 학습 자료, 전부 0인 mask와 복원 가능한 예측 상태. snapshot 복원은 예측용이며 optimizer 재개가 아니다.
- 시드별 `evaluation_samples.npz`: 평가 잡음, 정답 control/조작 표본 및 두 모델의 control/조작 예측 표본. 채점 외 학습/선정에는 사용하지 않는다.
- `logs/`, `code_snapshots/`: 실행 명령·시간·종료 코드·소스 SHA 및 실행 시점 코드 사본. 큰 native model 디렉터리는 Git 제외이지만 로컬 보존한다.

## 1B 인계

먼저 RESULTS.md와 decision.json의 판정을 확인한다. 반응 예측기를 1B에 연결할 때는 저장 predictive snapshot과 regression_model.json을 이용한 복원을 verify.py처럼 수행한다. 이 비교는 추천 전략, 부분 억제 학습, 실제 생물 데이터, 논문 성능 재현을 검증하지 않는다. 향후 학습 예산/모델을 바꾸는 실험은 새 사전 설계와 새로운 평가 자료로 분리한다. 평가 결과를 현재 코드의 선택 규칙이나 정답 구조 주입에 사용하지 않는다.
