# 조건 D 저장 모델의 B 입력–유전자 D 기전 곡선

조건 D는 **조작 자료 추가 학습 조건**, 유전자 D는 **반응 유전자**다. 기존 3개 시드의 24개 그래프/신경망/잡음 표본을 유지한 읽기 전용 분석이다. 신규 학습·posterior 추출·그래프 수정·표본 선택·재가중·기준 변경은 없다. 결론과 한계는 [RESULTS.md](RESULTS.md), 실행 전 설계는 [DESIGN.md](DESIGN.md)를 참고한다.

## 환경과 실행

기반 커밋 `f57cf4781892603b2961ebc1c22b4bdd513fb3dc`, 브랜치 `1a-author-reproduction`. 기존 `1A_bayesdag_extension/.venv/bin/python`과 vendor 및 `1A_author_reproduction/.venv` 라이브러리를 재사용했다. Python 3.12.3, PyTorch 2.2.2, NumPy 1.26.4, pandas 2.2.3, matplotlib 3.9.2. 설치나 기존 환경 변경은 없다. CPU 1 thread, 단계별 timeout 300초를 적용했다.

최초 실행 과정은 다음과 같다. 이미 결과/로그가 있으므로 같은 명령은 기존 자료를 덮어쓰지 않고 중단한다.

```sh
1A_bayesdag_extension/.venv/bin/python 1C_mechanism_curve_diagnostics/scripts/execute.py prepare
1A_bayesdag_extension/.venv/bin/python 1C_mechanism_curve_diagnostics/scripts/execute_v2.py analyze
1A_bayesdag_extension/.venv/bin/python 1C_mechanism_curve_diagnostics/scripts/execute_v3.py verify
```

저장소 루트에서 새 이름으로 전체 핵심 분석과 검증을 재실행하려면:

```sh
1A_bayesdag_extension/.venv/bin/python 1C_mechanism_curve_diagnostics/scripts/replay.py --name new_replay
```

`replays/new_replay/`에 준비→분석 v2→검증 v3를 실행하며, 이미 있는 이름은 거부한다. 이번 작업에서 `independent_replay`로 실행해 동일 핵심 CSV/검증 결과를 확인했다. 실행 시 소스 사본·SHA, 명령, 시간, 로그를 저장한다. 학습 및 native posterior API는 호출 시 예외를 발생시키도록 차단했다.

## 분석 정의

- 원본: `../1C_additional_diagnostics/results/matched_budget_v1/seed_*/D/`의 학습 CSV, mask, predictive snapshot. 평가 잡음과 원 정답은 시드별 `evaluation_truth.npz`에서 읽는다.
- 준비 단계는 학습 자료만 사용해 112개 공통 b 격자와 유한차분 간격 0.00418604945를 고정한다. near-zero 구간은 0~0.1160514725. 실제 격자/anchor는 `prepared/grid_lock.json`에 있다.
- **전체 곡선**은 모든 생성 단계에서 `B=b`를 고정하고 다른 유전자에 전파한다. alpha를 바꾸는 부분 억제 실험이 아니다. 자연 control과 `do(B=평균값)`을 동일시하지 않는다. CSV에 자연 control 대비 변화도 별도 기록한다.
- **국소 곡선**은 기존 학습 행의 다른 입력을 고정하고 B만 바꿔 저장 신경망의 D 조건부 평균을 계산한다. 실제 행 중 A/C가 중앙값에 가까운 D 비조작 행을 선택했다. anchor는 시드별 row 80/63/121이며 예측/정답을 보고 선택하지 않았다.
- **SCM 전체 기준**은 기존 네 생성 식과 `exp(.2*z-.2²/2)`를 유지한 평가 전용 고정값 개입 함수다. 기존 4096행 표준정규 잡음을 그대로 쓴 Monte Carlo 평균이다. z=0을 평균으로 가정하지 않는다.
- **SCM 국소 기준**은 잡음의 수학적 평균 1을 이용한 `0.1 + 1.3*hill(B,0.8) + 0.9*hill(C,0.8)`이다. 정답 구조·식을 모델에 넣지 않는다.
- D가 50% 조작된 학습 32행은 D likelihood가 제외됐으므로 주 실제 입력 평가에서는 제외하고 따로 기록한다. 해당 행의 관측 조건 평균은 구조 평균의 0.5배다. 비조작 D 192행에서 구조 평균 오차와 관측값 오차를 구분한다.
- 원 표본 가중치는 1/8, 그래프/파라미터/잡음의 인덱스 대응은 그대로다. 반복 구조도 보존했다. 희소한 표본 빈도를 정확한 사후확률로 해석하지 않는다.
- B 주변 범위와 D 부모의 결합 입력 범위는 다르다. `joint_parent_proxy.csv`는 학습 D 비조작 부모 벡터의 IQR 정규화 최근접 거리와 leave-one-out 95% 값을 제공하는 진단용 proxy다. 분포 지지영역 보증이나 새로운 판정 기준이 아니다.

## 파일 안내

최종 주 결과 폴더는 **`results_v2/`**이다. 실패한 최초 `results/`는 그대로 보존했다.

- `prepared/training_ranges.csv`: 전체/무처리/조작/각 표적 조작/D likelihood 적용 행을 구분한 모든 유전자 입력의 min/max/분위수.
- `prepared/grid_lock.json`: 학습 자료 SHA, 공통 격자, anchor, near-zero 경계, 차분 h.
- `path_metadata.csv`: 시드·표본별 D 부모, 직접/간접/무경로, 잘못된 B→A/C 경로, 정답 부모와 차이.
- `full_sample_curves.csv` (8064행): b별·표본별 A/C/D 평균, 자연 control 대비 변화, 1/8 기여도, SCM 기준.
- `full_aggregate_curves.csv` (1008행): 원 float32 집계와 float64 재합산, 기준 곡선, A/C 거짓 효과.
- `local_curves.csv` (2688행): 유전자 D 국소 평균·정답·오차·수치 민감도. 차분은 `[max(0,b-h), b+h]`이며 0에서는 전진차분.
- `training_row_mechanisms.csv` (5376행): 실제 학습 행에서 D 기전 평균, 구조 평균, 조작 후 조건 평균, 관측값 및 서로 다른 잔차.
- `training_mechanism_summary.csv`: 표본별 실제 입력 RMSE. `training_fit_aggregate.csv`: 원 1/8 집계 후 RMSE.
- `curve_summary.csv`: q25→q75 및 0→학습 최소 구간 contrast, 구간 비율, b=0/학습 최소 오차, q05~q95 및 near-zero 격자점 MAE.
- `joint_parent_proxy.csv`, `support_proxy_summary.csv`: 국소 곡선 부모 입력의 범위/최근접 거리 진단.
- `curve_group_summary.csv`, `sensitivity_summary.csv`, `AC_curve_summary.csv`: 보조 요약. `scripts/summarize.py`가 검증된 주 CSV로 계산하며 로그는 `logs/summarize.log`에 있다.
- `seed_*_curve_samples.npz`: 모든 b에서의 모델/정답 생성 표본, 자연 control, 국소 예측, 실제 입력 예측. 지표 재계산 근거다.
- `B_training_distribution.png`, `full_response_curves.png`, `local_mechanism_curves.png`: 분포·전체·국소 곡선. 녹색은 B q05~q95, 세로 점선은 min/max이며 결합 입력 지지영역 표시는 아니다.
- `analysis_checks.json`, `verification.json`: b=0/자연 control 정확 재현, 원 가중 집계 및 SCM 곡선 analytic increment 검증.
- `source_snapshots/`, `logs/`: 실행 당시 소스/설정/명령/실패와 성공 로그. `preservation_before.json`, `final_audit.json`: 기존 파일 보존 확인.

## 수치 검증 수정 기록

최초 분석은 상수 B의 float32 4096행 평균 누적오차로 검사에서 중단됐다. A/C/D 응답은 허용치 안이었다. v2에서는 분석 대상 A/C/D에 동일 atol=1e-5/rtol=1e-6을 유지하고, 고정한 B는 모든 셀이 지정한 float32 값과 정확히 일치하는지 검사한다. B 평균 reduction 오차도 별도로 기록한다. 곡선이나 학습 설정은 바꾸지 않았다.

최초 v2 검증은 float32 실제 입력 예측을 CSV의 float64 값과 1e-14로 비교해 중단됐다(최대 약 5.9e-8). v3는 그 열을 원 dtype float32로 복원하여 NPZ와 **정확 일치**를 검사한다. 다른 검사/허용치/결과는 그대로다. 실패 코드·로그·사본은 보존했다.
