# 1C 저장 그래프–반응 진단

**조건 D**는 조작 자료를 추가해 학습했던 조건이며, **유전자 D**는 반응을 채점하는 유전자다. 이 폴더는 조건 D의 세 시드, 24개 저장 표본을 변경 없이 분석한다. 새 학습이나 posterior 재추출, 그래프 수정, 표본 선택·가중치 변경은 없다. 핵심 결과는 [RESULTS.md](RESULTS.md)에 있다.

## 환경과 실행

기존 `1A_bayesdag_extension/.venv/bin/python` 사용. 기존 extension vendor와 `1A_author_reproduction/.venv` 라이브러리를 읽으며 추가 설치는 없다. Python 3.12.3, torch 2.2.2, NumPy 1.26.4, pandas 2.2.3, matplotlib 3.9.2. 기반 커밋 `f57cf4781892603b2961ebc1c22b4bdd513fb3dc`, 브랜치 `1a-author-reproduction`. 기존 1C 폴더들은 미추적 상태였으며 그대로 보존했다.

최초 분석 실행 명령:

```sh
1A_bayesdag_extension/.venv/bin/python 1C_graph_response_diagnostics/scripts/execute.py
```

이미 최초 결과가 있으면 덮어쓰지 않고 중단한다. 새 이름으로 독립 재실행하려면 저장소 루트에서:

```sh
1A_bayesdag_extension/.venv/bin/python 1C_graph_response_diagnostics/scripts/replay.py --name new_replay
```

이 명령은 같은 분석 코드·설정·저장 모델을 사용하고 `replays/new_replay/`에 별도 로그와 결과를 만든다. 새 이름이 이미 있으면 중단한다. 이번 작업에서 `verification_replay` 이름으로 재실행도 검증했다. 실행별 timeout은 180초이고 CPU 1 thread를 사용한다. 학습과 native posterior 추출 메서드는 호출 시 오류를 내도록 차단했다.

## 복원과 숫자 해석

원본 `1C_additional_diagnostics/results/matched_budget_v1/seed_*/D/predictive_snapshot.pt`의 그래프, 신경망 파라미터, buffers, 잡음을 동일 인덱스로 복원한다. 원본 `predictions.npz`의 모든 control/조작 표본과 정확히 일치해야 분석을 계속한다. 각 표본을 따로 생성해도 원 batched 출력과 일치하는지 확인한다.

각 시드의 8표본×512세포를 원래대로 유지하며 표본 가중치는 1/8이다. 같은 이진 그래프라도 파라미터/잡음이 다를 수 있으므로 합치거나 대표 표본으로 바꾸지 않는다. `graph_frequencies.csv`는 중복 빈도의 요약일 뿐, 정확한 사후확률이 아니다.

원 RMSE 재현은 float32 `mean((0,1))`을 그대로 사용한다. 표본별 기여도는 float64 평균으로 계산하며 재합산과 기존 값의 미세한 reduction 차이를 별도로 기록한다. 사전에 고정한 재합산 허용치는 atol=1e-5/rtol=1e-6이고, 무경로 셀 반응 허용치는 1e-6이다. 기존 방향 판독 문턱은 저장된 유전자별 값을 그대로 사용한다. 두 문턱을 혼동하지 않는다. `signed_fraction_of_total`은 전체 변화가 0일 때 빈칸이다.

## 파일

- `DESIGN.md`, `config.json`: 분석 범위, 수치 허용치, 집계 규칙.
- `scripts/analyze.py`, `execute.py`, `replay.py`: 분석, 제한 시간 실행, 새 경로 재실행.
- `source_snapshot/`, `execution_before.json`, `execution.json`, `logs/analysis.log`: 실행 당시 소스·SHA·명령·시간·원본 보존 여부.
- `results/original_false_effects.csv`: 기존 조건 D의 A/C 거짓 효과 확인.
- `results/graph_samples.csv`: 시드/표본 index별 edge 목록, 가중치, 그래프·파라미터·buffers·잡음 SHA.
- `results/graph_frequencies.csv`: 반복 이진 그래프의 원 빈도.
- `results/sample_responses.csv`: 24표본×3반응 유전자=72행. 모든 직접/간접 경로, control/조작 평균, 변화, 원 가중 기여도, 방향 문턱, 셀 수준 최대 변화.
- `results/path_groups.csv`: 경로 유무별 수·조건부 평균·전체 평균 기여도·부호 수.
- `results/gene_D_decomposition.csv`: 유전자 D의 무경로 혼합 항/경로 보유 반응 항과 상쇄량. 산술 분해이지 인과 기여 추정이 아니다.
- `results/orientation_jacobians.csv`: 원 인접행렬과 저장 신경망의 한 단계 입력–출력 미분 비교.
- `results/reaggregated_metrics.csv`, `verification.json`: 원 집계 재현과 표본 기여도 재합산 검증.
- `results/sample_response_paths.png`, `gene_D_bias_decomposition.png`: 비교 그림.
- `replays/verification_replay/`: 독립 재실행 결과 및 코드 사본.
- `preservation_before.json`, `final_audit.json`: 기존 두 1C 폴더와 추적 파일 보존 확인.

표본별 그래프 존재 여부는 실제 weighted adjacency의 `!=0` support로 판정한다. 경로를 만들거나 제거하는 threshold는 사용하지 않는다. 원 신경망은 Wᵀ×embedding으로 부모를 합산하므로 행=원인, 열=결과이며 실제 저장 신경망 Jacobian으로 검증했다.

정답 구조(A→B, A→C, B→D, C→D)는 원 SCM 코드와 진단상 비교할 때만 언급한다. 모델에 전달하거나 그래프를 교정하지 않았다. 원 정답 평가 표본을 그대로 사용했으며 새로운 평가 SCM 표본도 생성하지 않았다.

코드 위치 정정: DESIGN.md의 `ContractiveInvertibleGNN.feed_forward` 표기는 클래스명 오기이다. 실제 합산 메서드는 `generation_functions.py`의 `FGNNI.feed_forward`(195~223행)이며 `ContractiveInvertibleGNN.predict`가 이를 호출한다. 방향 검증은 이 실제 코드와 저장 모델에서 수행했다. 실행 전 설계 및 소스 사본은 원문대로 보존한다.
