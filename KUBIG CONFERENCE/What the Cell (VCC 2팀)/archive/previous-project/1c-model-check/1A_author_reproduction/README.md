# 1A 저자 코드 연결 재현

Git에는 코드, 실행 설정, 로그, 작은 결과와 그림을 보관한다. 가상환경과 약 77 MiB의 `checkpoint.pkl` 파일은 로컬에 유지하며 커밋하지 않는다. Git에서 받은 사본은 초기 seed로 재학습해 체크포인트를 생성해야 한다. `DELIVERY_MANIFEST.csv`에는 로컬 체크포인트도 기록되어 있으므로 Git 파일 목록과 구분한다. 실행 당시 해시는 로그에 보존되며 이후 보완된 실행 래퍼·요약 스크립트와 다를 수 있다. 실제 학습·선택 코드인 `run_experiment.py`와 `author_adapter.py`의 해시는 당시 실행 기록과 일치한다.

저자 DAG-GFlowNet 신경망과 논문의 Edge Entropy 선택을 연결한 작은 CPU 실험이다. `1A_round1`의 자체 회귀/불일치 점수를 사용하지 않는다. **실행 연결 검증이며 논문 성능·수렴·올바른 조작 추론을 재현했다는 뜻이 아니다.**

## 실행 결과

최종 수치와 실행 시간은 `results/main/metrics.csv`, `logs/main_execution.json`, `results/main/completion.json`을 기준으로 확인한다. 완료 파일이 없는 실행은 완료로 간주하지 않는다. `results/smoke_local`는 3변수·12 update의 1라운드 준비 점검이고 본 실험은 4변수·128 update·최대 4라운드다. 각 posterior는 64개 구조 표본이다. 결과 설명은 `RESULTS.md`에 정리한다.

## 환경과 재실행

기존 환경은 조회 후 그대로 보존했다. 기존 환경의 파일 읽기 지연으로 `1A_author_reproduction/.venv`에 별도 설치한 환경으로 실제 검증을 수행했다. Python 3.12.3, JAX/JAXlib 0.4.35, NumPy 1.26.4, Haiku 0.0.13, Optax 0.2.4, pgmpy 0.1.25. 실제 실행 전체 버전은 `requirements-executed-lock.txt`, 기존 환경은 `requirements-lock.txt`와 `logs/environment.json` 참고. 핵심 학습 버전은 동일하고 PyTorch는 2.15.0 → 2.2.2, tqdm은 4.67.1 → 4.70.1이다. PyTorch는 pgmpy 의존성으로 사용되며 학습 엔진은 JAX다. 설치 로그와 pip check 통과 기록을 보존한다.

저장소 루트에서 실행한다. 출력 이름은 새 이름이어야 한다. 기존 결과를 덮어쓰지 않도록 출력 폴더가 있으면 오류로 종료한다.

```bash
PY='1A_author_reproduction/.venv/bin/python'
"$PY" -B 1A_author_reproduction/scripts/execute.py --name rerun_smoke --seconds 600 --rounds 1 --variables 3 --updates 12
"$PY" -B 1A_author_reproduction/scripts/execute.py --name rerun_main --seconds 1800 --rounds 4 --variables 4 --updates 128
"$PY" -B 1A_author_reproduction/scripts/summarize.py 1A_author_reproduction/results/rerun_main
```

다른 기기에서는 별도 Python 3.12 가상환경을 만들고 `requirements-executed-lock.txt`를 설치한 뒤 그 Python으로 위 스크립트를 실행한다. 다른 OS/버전에서의 설치와 비트 단위 재현성은 검증하지 않았다. 각 fit/sample에 600초, 전체 프로세스에 지정한 시간 상한을 적용한다. 라운드마다 결과를 저장한다. 중단 시 완료된 라운드의 파일은 남지만 자동 이어학습은 구현하지 않았다.

## 저자 버전과 선택 근거

- 논문 코드: `sandordani/active_bayes_grn`, `2a256285fd788cd23f7915e341bbc9afbc37aadc`.
- DAG-GFlowNet: `53350bbfba3ab24f9ffa8196a3de42f139d9c5cc`.
- `source_manifest.json`: 복사한 소스 SHA-256 및 참조 저장소 상태. 원본 소스와 기존 환경은 변경하지 않았다.
- 선택 이유: 기존 재현에서 CPU 학습이 가능했던 저자 Linear Transformer/BGe 경로를 이어 사용한다. BayesDAG 환경 이식이나 새 회귀 모델을 도입하지 않는다.
- 선택 함수: `vendor/upstream/active/DAG_acquisition_functions.py:edge_entropy`. 저자 함수가 전달하는 entropy 행렬을 기록하여 저자 `choose_based_on_edge_matrix`의 점수를 산출한다. `argsort` 결과와 일치하는지 검사한다. 자체 점수를 만들지 않는다.
- `active/active_DAG_learning_framework.py`처럼 전체 변수 순위를 요청한 뒤 역순으로 읽고 아직 남은 후보를 선택한다. `n_query=1` 직접 호출은 가장 낮은 점수를 반환하므로 사용하지 않는다. 동점 처리는 저자 NumPy argsort 순서를 그대로 따른다. entropy는 log2이며 `1-H`가 음수가 되어 점수가 음수인 경우도 원 코드를 그대로 유지한다.

논문: [Efficient structure learning of gene regulatory networks with Bayesian active learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC12135439/), DOI 10.1186/s12859-025-06149-6. 논문은 구조 posterior와 knockout 선택을 다룬다. 본 실행은 논문 데이터·학습량을 사용하지 않는 연결 확인이다.

## 수정·우회와 논문 방식과의 차이

| 위치 | 처리와 이유 | 한계 |
|---|---|---|
| `scripts/author_adapter.py:load_author_estimator` | 원 클래스 AST를 그대로 로드, 사용하지 않는 BayesDAG import와 절대 경로 의존 분리 | 원 통합 CLI 전체 실행 아님 |
| `get_supplied_data_scorer` | 누락된 `dream` 분기를 원 BGeScore/UniformPrior로 연결 | BGe 수식 변경 없음 |
| `new_model` | worker 0, replay RNG 고정, CPU 및 작은 batch/prefill/update | 학습 예산 축소 |
| `run_experiment.py:fit` | 매 fit마다 새 estimator와 scorer/replay/optimizer로 전체 누적 데이터 재학습 | upstream 두 번째 fit이 `init_env(X)`를 호출하지 않아 새 X를 무시하는 버그 우회. warm-start가 아님 |
| `Laboratory.observe` | 저자 선형 Gaussian sampler로 target의 입력 edge 제거, CPD를 0 고정 | GNW 대신 작은 합성 DAG, full knockout만 실행 |
| `rank` | 저자 점수와 순위를 로깅하고 기존 순서 검증 | ECES/EBALD 실행하지 않음 |

`author_adapter.py`는 기존 `paper_smoke.py`의 경로를 이 저장소 vendor 위치로 바꾼 복사본이다. 기존 smoke main 함수는 보존되어 있으나 본 실행은 `run_experiment.py`를 진입점으로 사용한다. vendor 소스는 수정하지 않는다.

## 공정 비교와 복원

초기 관측 128행, 동일한 학습된 초기 가중치와 posterior, 후보 A–D, 회당 1개 target·32행, 동일한 128 update, prefill 32, batch 4, 환경 2개, replay capacity 256, posterior 64개를 사용한다. 무작위 선택은 학습 RNG와 별개의 고정 RNG다. 두 방법 모두 선택한 후보를 제거한다. 각 라운드에서 동일한 신경망 초기화 seed로 누적 데이터를 처음부터 재학습한다.

가상 실험 결과 RNG는 후보별로 고정하여 같은 target을 관측하면 두 방법이 같은 표본을 받는다. 평가 표본은 별도 seed이며 선택이 끝난 뒤 생성한다. 4라운드 후에는 양쪽 모두 모든 후보를 관측하므로 동일한 데이터 집합을 갖는다. 따라서 최종 결과가 비슷하거나 같아지는 것은 설계상 자연스럽다. 중간 라운드가 선택 순서 비교의 대상이다.

`initial_recreated/`는 seed만 기록한 것이 아니라 초기 학습 전체를 다시 실행한 결과다. 가중치 해시와 posterior 배열의 정확한 일치를 assert한다. `initial/checkpoint.pkl`에는 online/target 가중치, optimizer 상태, key/subkey를 저장한다. 새 estimator에 초기 데이터를 연결한 다음 체크포인트를 실제 복원해 posterior 재추출이 일치하는지 검사한다. **replay와 env 진행 상태는 저장하지 않으므로 중간 optimizer-step부터 완전히 동일한 학습 재개용 체크포인트는 아니다.** 본 비교는 restart 방식이며 초기 학습 재생성 또는 저장 posterior/상태 복원으로 시작한다. pickle은 신뢰할 수 있는 이 로컬 산출물만 로드해야 한다.

## 데이터 반영과 누출 경계

각 fit에서 scorer 행 수뿐 아니라 scorer.data의 전체 값이 누적 데이터와 같은지 검사한다. 초기 가중치 해시는 동일하고, 새 데이터 후 BGe 통계 R와 학습 가중치 해시가 모두 변하는지 검사한다. loss가 유한한지, update 수가 예산과 맞는지, 표본이 DAG인지도 검사한다. 기존 행 보존과 target=0, 추가 행 수를 확인한다.

`Laboratory`만 정답 그래프와 CPD를 보유한다. `fit(cls,data,out)`은 관측된 데이터만, `rank(acquisition,columns,posterior)`는 구조 posterior와 변수명만 받는다. 정답은 생성과 사후 평가에만 사용하고 평가 수치로 선택·학습 예산을 조정하지 않는다. 이는 코드 호출 경계의 분리이며 별도 프로세스 보안 격리는 아니다. `evaluation_only_*`와 `truth_evaluation_only.csv`를 1B의 학습/선택 입력에 합치지 않는다.

## 평가와 지원 범위

구조 평가에는 저자 `utils.py`의 directed SHD, undirected SHD, directed edge F1을 그대로 사용하여 posterior 표본별 값을 평균한다. directed SHD는 방향 반전을 1회 세고, 추가 진단 `adjacency_disagreements`는 방향 반전을 2회 셀 수 있다. 둘을 혼용하지 않는다. `expected_edges`도 보고한다. `summarize.py`가 저장 posterior에서 지표를 다시 계산하고 CSV 일치를 검증한다.

논문/저자 평가 코드에는 PDAG SHD/F1 및 다른 진단도 있지만 이번에는 실행하지 않았다. `create_pdag`의 정확성을 별도 검증하지 않았으므로 이를 검증된 CPDAG 평가로 포장하지 않는다. 논문 구조 평가 일부를 사용했을 뿐 전체 평가 프로토콜 재현이 아니다.

**반응 예측 RMSE는 계산하지 않는다.** `DAGEstimator.predict`는 pass이고 `GFlowDAGEstimator.score`는 -1이며 연속 반응 예측 API가 없다. posterior는 구조 표본일 뿐 반응 생성 기전의 추정치가 아니다. 별도 평가 KO 표본은 추후 1B 인터페이스 검토용이며 예측 성공 결과가 아니다.

`dag_gflownet/scores/bge_score.py`는 관측 전용이며 INT도 연속 변수로 처리한다고 명시한다. 추가 KO 데이터를 학습에는 반영하지만 조작 likelihood로 다루지 않는다. `alpha_mu`, `alpha_w`는 prior이며 억제율이 아니다. 부분 억제와 intervention-aware 학습/반응 예측은 미지원이다. 이를 위해서는 조작 표지/효율을 포함하는 likelihood와 반응 기전 또는 검증된 다른 저자 경로가 필요하며 이번 범위에서 대체 모델을 구현하지 않았다.

## 1B 전달 자료

- 코드·환경: `scripts/`, `vendor/`, `source_manifest.json`, `requirements-executed-lock.txt`.
- 초기 상태: `initial_observations.csv`, `initial/`, `initial_recreated/`, `verification.json`.
- 후보와 선택: `candidate_scores.csv` (소진 여부 포함), `selection_history.json`.
- 각 라운드: `training.csv`, `added_data.csv`, `loss.csv`, `fit.json`, `scorer_R.npy`, `checkpoint.pkl`, `posterior.npy`.
- 평가: `metrics.csv`, `comparison.png`, `losses.png`, `artifact_verification.json`, 정답 그래프·CPD 및 평가 전용 KO CSV.
- 실행 근거: `logs/`, `config.json`, `completion.json`, `RESULTS.md`.

단일 seed·작은 합성 자료·축소 학습이므로 우열·수렴·실제 유전자 생물학 해석을 주장하지 않는다. 1B는 부분 억제 실험 전에 반응 모델과 조작 likelihood의 정의를 결정해야 한다.

환경 로딩 진단 중 APFS 환경 복사를 시도했으나 같은 읽기 지연을 보여 중단했다. `.venv-incomplete/`는 불완전한 미사용 복사본이며 Git에서 제외한다. 이 폴더의 Python을 실행 환경으로 사용하지 않는다. 실제 실행은 새로 설치한 `.venv`를 사용한다. 관련 기록은 `logs/environment_clone.json`에 있다.
