# BayesDAG 기반 부분 억제 확장 실험

## 2026-11-22: 재선택을 허용한 4라운드 실행

새 실행은 A/C/D 재선택을 허용하고 **B의 100% 억제만 평가**한다. 아래 기존 2라운드 예비 실행의 혼합 RMSE와 구분한다. 설계·재실행은 [four_round/README.md](four_round/README.md), 실제 수치·검증은 [four_round/RESULTS.md](four_round/RESULTS.md), 전달 안내는 [HANDOFF_1B.md](HANDOFF_1B.md)의 추가 절을 참고한다. 기존 코드와 결과는 보존하며 새 진입점 `scripts/execute_four_round.py`를 사용한다.

기존 저자 코드 연결 재현은 `../1A_author_reproduction`에 보존되어 있다. 이 폴더는 저자 BayesDAGNonLinear를 이용해 부분 억제 예측과 실험 선택을 확인하는 **프로젝트 확장**이다. 자체 회귀 모델로 대체하지 않으며, 논문 자체가 이 기능을 구현했다는 의미는 아니다.

## 이번에 구현한 범위

| 항목 | 구현 |
|---|---|
| 학습 모델 | 저자 비선형 신경망, 그래프 표현, SG-MCMC와 VI 갱신을 상속 |
| 부분 억제 예측 | 해당 유전자의 `f(부모 발현)+외생 잡음` 전체를 `(1-alpha)`배 한 뒤 자손에 전파 |
| 억제율 경계 | 0%는 무처리, 100%는 정확한 0 고정. native 생성기와 동일 잡음에서 일치 검사 |
| 조작 데이터 학습 | 표적 밀도를 제외하는 masked 방식과, 억제율의 변수변환 밀도를 사용하는 scaled 방식 추가 |
| 논문 선택 기준 | 저자 edge-entropy 함수의 점수와 순위를 별도로 기록 |
| 추가 선택 기준 | BayesDAG의 posterior별 비표적 평균 반응 변화의 분산. 프로젝트용 비교 기준이며 EIG가 아님 |
| 반복 | 선택, 실제 50% 억제 자료 생성, 누적 자료 재학습, 평가를 연결 |
| 독립 평가 | 추천 후보에서 B를 제외하고 B의 50% 및 100% 억제 후 A/C/D의 평균 변화 RMSE 평가 |

정답 SCM은 기존 `1A_round1/01_scm_simulation.ipynb`에서 생성 함수만 읽어 재사용한다. 실제 RNA count가 아닌 연속 모의 발현값이다. 모델의 Gaussian additive noise와 정답의 양의 곱셈 잡음은 다르므로 억제율 외에도 생성 모형의 차이가 존재한다.

## 중요한 방법상의 구분

**기존 논문의 edge-entropy에는 억제율 입력이 없다.** 같은 초기 posterior라면 억제율 숫자만 바꿔도 첫 후보 점수는 변하지 않는다. 이 사실을 실행 검사한다. 억제율에 따라 예상 반응과 후보 점수가 달라질 수 있는 분석에는 추가한 반응 불일치 기준을 사용한다. 이를 논문의 정보이득 기준 재현이나 새 강건 알고리즘으로 표현하지 않는다.

**기본 비교 실행의 학습에는 실제 조작 표적의 관측값을 그대로 사용한다.** 조작한 유전자의 밀도만 제외하고 나머지 유전자의 생성 기전을 학습한다. 억제율은 예측과 추천에 사용되며 이 목적함수에는 직접 들어가지 않는다. 따라서 이번 비교는 추천 가정의 영향을 결과 해석의 오류와 분리하는 설계이다. 학습 가정 오류까지 분석하는 본격적인 반복 비교는 이번 실행에 포함하지 않는다.

위 설명은 기본 비교 실행의 `masked` 방식에 해당한다. 별도 `scaled` 방식은 `s=1-alpha`, `X_j=s*(f_j+Z_j)`에서 잔차 `X_j/s-f_j`와 변수변환 항 `-log(s)`를 함께 사용한다. `fit_model(..., likelihood_mode='scaled', assumed_alpha=0.5)`로 실행하며, scalar 또는 행/유전자별 배열을 받을 수 있다. 정확한 100% 억제에서는 해당 변수를 0 고정인 원자로 다루고 그 밀도 항을 제외한다. 실제 표적이 0이 아닌데 100% 억제로 학습하라고 하면 support mismatch 오류를 명시적으로 낸다. scaled 학습과 posterior 추출은 작은 실행으로 검증하며, 본 비교의 2라운드 실험에는 masked 방식을 사용한다.

`scaled`는 저자 Gaussian 가법 기전에 대한 프로젝트 확장이며 정답 SCM의 lognormal likelihood가 아니다. 잘못된 억제율에 따른 학습 오류까지 분석하려면 `0.8 대 0.5`처럼 두 값이 모두 1 미만인 비교를 먼저 사용할 수 있다. `1.0 대 0.5`의 전체 생성 분포 불일치를 유한하게 모델링하려면 잔여 발현이나 관측 잡음을 어떻게 정의할지 추가 결정이 필요하다.

전체 joint likelihood와 구분해야 한다. 정확히 0이 되는 완전 억제를 가정한 생성 분포는 0이 아닌 실제 부분 억제 표적값과 양립하지 않는다. 이 불일치를 숨기려고 관측값을 0으로 덮어쓰거나 아주 작은 수로 나누지 않는다. 조건부 학습을 사용하는 이유와 범위를 명시한다.

기존 저자 학습 코드의 신경망, prior와 optimizer는 유지하지만 조작 자료의 목적함수는 달라졌다. 관측 자료만 주었을 때 원 목적함수와 정확히 일치하는지 검사하고, 조작 자료에서는 합산 전 표적 항이 제외되는지 독립 계산과 비교한다. `vendor/`는 기존 호환성 수정본의 복사본이며 이번 확장은 subclass로 구현한다.

## 실행

저장소 루트에서 실행한다. 기존 결과를 보존하도록 새 실행 이름을 사용한다.

```bash
1A_bayesdag_extension/.venv/bin/python -B 1A_bayesdag_extension/scripts/execute.py --name new_validation --validate --seconds 120
1A_bayesdag_extension/.venv/bin/python -B 1A_bayesdag_extension/scripts/execute.py --name new_experiment --seconds 600 --seed 20261119 --epochs 16 --rounds 2
```

기존 `run_extension.py` 경로는 후보 A/C/D를 소진하므로 최대 3라운드이다. 새 `execute_four_round.py` 경로는 재선택으로 4라운드를 실행한다. 기존 경로는 회당 32행, 초기 128행, 4개 체인, 8개 구조/기전 표본, 표본당 128개 모의 세포를 사용한다. 모든 방법은 같은 초기 모델에서 시작하고, 같은 표적에는 같은 실험 자료가 제공된다. 재학습은 같은 seed로 누적 자료를 처음부터 학습하는 방식이다. 무작위 선택 RNG는 별도로 고정한다.

현재 별도 `.venv`는 기존 `1A_author_reproduction/.venv`의 패키지를 읽기만 하고, 부족한 패키지는 새 환경에 설치하였다. 기존 설치를 바꾸지 않았다. 실제 import된 경로와 버전은 `logs/environment.json`, 재설치용 주요 버전은 `requirements-runtime.txt`이다. 기존 환경 경로가 없으면 Python 3.12 환경에 이 의존성을 별도로 설치한다. 다른 기기의 독립 설치는 미검증이다.

최종 새 프로세스 검사에서 Python 3.12의 `distutils` import가 실패하여, 별도 환경의 setuptools를 75.1.0으로 고정하고 모델 로드 전 호환성 초기화를 추가하였다. 수정 후 기능 검사와 결과 재계산을 다시 실행하였다. 이 실패 로그도 보존한다. vendor의 학습 코드를 바꾼 것은 아니다.

## 결과를 읽는 방법

- `results/validation.json`: 생성 정의, 원 저자 코드와의 경계 일치, 표지 정렬, 모델 보존 검사.
- `results/<실행명>/config.json`: 실행 설정과 학습/선택의 정의.
- `initial_candidate_scores.csv`: 초기 모델에서 억제율 가정별 후보 점수.
- `partial_predictions.csv`: 표적 및 억제율별 평균 발현 예측.
- `candidate_scores.csv`, `selection_history.json`: 라운드별 후보 점수와 선택.
- `metrics.csv`, `comparison.png`: 독립 평가용 B에서 비표적 반응 오차.
- `initial/`, `initial_recreated/`: 초기 데이터와 재현 검사에 사용한 자료.
- 각 라운드의 `training.csv`, `intervention_mask.csv`, `added_data.csv`, `fit.json`, `evaluation.csv`, `predictive_snapshot.pt`: 학습 자료, 표지, 출력과 고정된 예측 상태.
- `logs/`: 성공/실패 로그, 시간 상한, 종료 코드, 실행 당시 코드 해시.

작은 CPU 실행의 목적은 기능과 비교 과정의 검증이다. posterior 혼합과 수렴, 실제 유전자에 대한 정확도, 선택 방식의 우열은 입증하지 않는다. 특히 단일 실행에서 가정별 선택이 같아도 숨기지 않는다. 반응 분산 점수는 유한한 모의 표본 수에 영향을 받으며 순수한 정보이득 추정량이 아니다.

## 1B 전달

`HANDOFF_1B.md`에 저장된 초기 모델에서 점수를 다시 계산하는 방법과 전달 파일을 정리한다. 예측 snapshot은 고정된 그래프/기전/잡음 텐서이며 optimizer와 진행 중인 MCMC 전체 상태의 체크포인트가 아니다. 재학습은 저장된 데이터와 seed로 재생성한다.

원 논문: [Efficient structure learning of gene regulatory networks with Bayesian active learning](https://link.springer.com/article/10.1186/s12859-025-06149-6)

BayesDAG 원 코드: [Project-BayesDAG](https://github.com/microsoft/Project-BayesDAG)
