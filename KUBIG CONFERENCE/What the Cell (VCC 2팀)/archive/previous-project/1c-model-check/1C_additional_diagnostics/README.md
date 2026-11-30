# 1C 추가 진단: 학습 예산과 조작 자료

기존 1C를 보존한 별도 실험이다. 모델은 기존 BayesDAG 신경망, 학습은 기존 `fit_model(..., likelihood_mode='masked')`를 네 조건에서 공유한다. 모델 교체나 추천 전략 비교는 없다. 사전 설계는 [DESIGN_LOCK.md](DESIGN_LOCK.md), 실제 결과는 [RESULTS.md](RESULTS.md)를 참고한다.

## 환경과 재실행

기존 `1A_bayesdag_extension/.venv/bin/python`을 사용한다. 이 환경은 기존 `1A_author_reproduction/.venv` 라이브러리도 읽는다. 설치·전역 환경 변경은 없다. 정확한 Python/패키지 버전은 `environment.json`에 기록한다. 시작 커밋은 `f57cf4781892603b2961ebc1c22b4bdd513fb3dc`, 브랜치는 `1a-author-reproduction`이다. 기존 미추적 `1C_model_check/` 전체도 SHA manifest로 보존을 확인한다.

저장소 루트에서 실행한다. 아래 명령은 전달용 재실행 절차이며 이번 실행은 이미 직접 수행했다. 기존 결과 이름을 사용하면 덮어쓰지 않고 실패한다.

```sh
1A_bayesdag_extension/.venv/bin/python 1C_additional_diagnostics/scripts/execute.py smoke --name new_smoke
1A_bayesdag_extension/.venv/bin/python 1C_additional_diagnostics/scripts/execute.py fit --name new_run
1A_bayesdag_extension/.venv/bin/python 1C_additional_diagnostics/scripts/execute.py evaluate --name new_run
1A_bayesdag_extension/.venv/bin/python 1C_additional_diagnostics/scripts/execute_verify_v2.py verify --name new_run
```

smoke는 네 조건의 실제 자료 크기를 사용하되 2 epoch만 학습하며 평가용 B의 SCM 조작 정답을 생성하지 않는다. 본 fit은 12개 모델을 모두 적합하고 `fit_lock.json`을 만든다. 이후 evaluate에서 처음 B 조작 정답을 생성한다. verify는 저장 예측 상태와 고정 잡음에서 재계산한다. 제한은 smoke 180초, fit 전체 3600초/조건별 300초, evaluate 180초, verify 240초이다. 시드·조건별 학습자료, native best checkpoint, 최종 예측 상태를 중간 저장한다. 중간 optimizer 재개는 구현하지 않았으며 중단 시 완료로 취급하지 않는다.

## 네 조건과 갱신 횟수

| 조건 | 자료 | epoch | minibatch | 학습 p/weights 각 | helper | posterior p/weights 각 |
|---|---|---:|---:|---:|---:|---:|
| A | 관측 128 | 128 | 512 | 513 | 512 | 2 |
| B | 같은 관측 128 | 224 | 896 | 897 | 896 | 2 |
| C | 관측 128+새 관측 96 | 128 | 896 | 897 | 896 | 2 |
| D | 관측 128+50% 억제 A/C/D 각 32 | 128 | 896 | 897 | 896 | 2 |

p/weights의 +1은 native burnin이다. posterior에서 helper 갱신은 없고 p/weights 각 2회가 deepcopy에 적용된다. posterior에서 한 번에 사용하는 행은 A/B 128, C/D 224이므로 갱신 횟수와 전체 계산량/행 노출은 같은 개념이 아니다. B/C/D의 896 minibatch 각각에 세 optimizer 단계가 있다.

`CountedModel`은 기존 클래스를 상속해 호출 수와 A/B의 첫 512 batch 종료 digest만 기록한다. 목적함수/학습 알고리즘은 바꾸지 않는다. `b.fit_model`이 런타임에서 이 계측 클래스를 만들도록 새 스크립트 안에서 지정하며 기존 소스 파일은 수정하지 않는다.

초기 모델 seed, 초기 128행, identity 전처리를 공유한다. C/D 재표준화는 없다. D의 50% 억제는 실제 값을 그대로 넣고 mask로 표적 density만 제외한다. 억제율 가정 오류를 학습에 주입한 실험이 아니다. B는 조작 학습에서 제외한다. 검증 관측은 독립 128행으로 설정 선정에 사용하지 않고 진단만 기록한다.

예측 표준정규 난수는 시드별로 네 조건에서 정확히 공유한다. GaussianBase의 chain interleave 순서로 학습된 Gaussian mean/scale을 적용한다. 원 신경망 생성기와 native posterior는 유지한다. 평가 SCM 잡음은 별개이며 모든 조건에서 같은 정답에 채점한다. 이는 posterior 구조 자체가 조건별로 대응한다거나 Monte Carlo 오차가 없다는 뜻은 아니다.

## 파일 안내

주 실행: `results/matched_budget_v1/`

- `config.json`, `loader_checks.json`, `fit_lock.json`: 고정 설정, 실제 loader batch 크기, 평가 전 파일 SHA.
- `updates.csv`: 조건·시드별 실제 batch, p/weights/helper 갱신, posterior 추가 갱신, 초기 digest, A/B prefix digest와 시간.
- `predictions.csv`: control·조작 평균 예측/정답, 변화량, 오류, 방향과 문턱. `included=False`인 B는 주 지표에서 제외한다. zero_change는 변화만 정의하므로 절대 발현 예측은 빈칸이다.
- `metrics.csv`, `summary.csv`, `decision.json`: 15개 시드×조건(기준 포함)의 RMSE, 요약과 사전 판단.
- `rmse_comparison.png`, `response_changes.png`, `direction_magnitude_summary.csv`: 성능 및 방향·크기 비교.
- `verification.json`, `recomputed_metrics.csv`: 재생성 및 지표 검증. `epoch_losses.csv`: 모든 학습 scalar의 epoch 기록. native 기록은 epoch 마지막 batch의 loss이므로 epoch 전체 평균으로 해석하지 않는다.
- `seed_*/shared_data.npz`, `direction_thresholds.npy`: 공통 초기/검증 자료와 초기 자료에서 정한 방향 문턱.
- `seed_*/evaluation_truth.npz`: 고정 SCM 평가 잡음과 control/B100% 조작 자료. 학습·설정 선정에 사용하지 않는다.
- `seed_*/A|B|C|D/training.csv`, `intervention_mask.csv`, `fit.json`, `updates.json`: 실제 학습 자료·표지·학습 설정·계측.
- 조건별 `predictive_snapshot.pt`: 신경망 posterior/구조·실제 예측 잡음·공통 표준 난수·Gaussian scale. 기존 `inspect_initial.restore_predictor`로 복원 가능하다. 예측 복원이며 optimizer 재개가 아니다.
- 조건별 `predictions.npz`, `validation_diagnostics.csv`: 생성 표본과 관측 조건부 예측 진단.
- `code_snapshots/`, `logs/`: 실행 당시 소스 사본과 SHA, 명령·시간·상태·로그. vendor 전체 Python 소스도 보존한다.
- `preservation_before.json`, `final_audit.json`: 기존 1C 보존 및 최종 감사. 큰 native `model/`과 cache는 Git 제외지만 로컬 보존한다.

## 해석과 인계 주의

A→B, B→C, C→D만 미리 정한 가설 비교이다. 사전 기준은 평균 RMSE 10% 이상 감소와 세 시드 모두 개선을 함께 요구한다. 모델 유지 판정은 사후 최선 조건 선택 없이 D를 대상으로 한다. 자세한 규칙은 DESIGN_LOCK에 있다.

이번 주 지표는 B100% 억제의 A/C/D 평균 변화 RMSE이며 기존 1C 네 표적 평균과 직접 비교하지 않는다. 방향 문턱은 공학적 판독용이고 생물학적 유의성을 뜻하지 않는다. 추가 학습이 실패해도 수렴 증거가 아니며 C/D에서 조작 자료 분포와 관측 기전 정보가 함께 바뀐다. 단일 SCM과 표적, 세 시드의 결과를 전체 원인 분리나 본실험 성능 보증으로 확대하지 않는다. 1B는 RESULTS와 decision.json을 먼저 확인하고 새 추천 기준이나 모델 변경의 근거로 자동 적용하지 않는다.

검증 v1의 JSON 완전 일치 검사가 CSV float 왕복 오차 1.11e-16에 중단되어 verify_v2에서 실수만 rtol/atol 1e-12로 비교하도록 수정했다. 판정 문자열·정수는 여전히 정확히 비교한다. 원 검증 코드/실패 로그는 보존했고 학습·평가·판정 규칙은 변경하지 않았다. verification_float_diagnosis.json에 차이를 기록했다.
