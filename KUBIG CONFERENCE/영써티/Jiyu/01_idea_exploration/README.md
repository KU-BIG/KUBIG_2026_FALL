# 01. 연구 아이디어와 초기 탐색

팩터별 국면 신호를 한국 44개 팩터에 적용하면 어떤 결과가 나오는지 먼저 살펴본 단계다.
여기서 나온 "국면 신호의 성과가 잡음일 수 있다"는 문제의식이 본 연구(사전 등록 진단)로 이어졌다.
본 연구의 확증 분석은 [`Youngwoo/05_pipeline_prereg`](../../Youngwoo/05_pipeline_prereg/)에 있고, 이 폴더의 결과는 사전 등록 전의 탐색 결과다.

## 문서 (번호 순서로 읽으면 된다)

| 파일 | 내용 |
|:---|:---|
| [docs/01_idea_proposal.md](docs/01_idea_proposal.md) | 아이디어 제안서 |
| [docs/02_idea_proposal_draft.md](docs/02_idea_proposal_draft.md), [03_methodology_notes.md](docs/03_methodology_notes.md) | 초기 아이디어와 방법론 정리 |
| [docs/04_regime_exploration_results.md](docs/04_regime_exploration_results.md) | 팩터별 국면 탐색 결과 (2026-12-04) |
| [docs/05_design_revised.md](docs/05_design_revised.md) | H1'~H3' 중심 진단 설계 (수정안) |
| [docs/06_reply_2026-12-10.md](docs/06_reply_2026-12-10.md) | 1차 작업 답변: 가중 방식 재구축, 진단 결과 |
| [docs/08_reply_protocol_v0_2_2026-12-19.md](docs/08_reply_protocol_v0_2_2026-12-19.md) | 프로토콜 v0.2 검토 답변, 미국 자료 확보 결과 |

(07번 미국 자료 확보 가능성 문서는 [`02_data/docs`](../02_data/docs/)에 있다.)

## 코드 (`code/analysis/`)

| 파일 | 내용 |
|:---|:---|
| `run_mvp.py` | 팩터별 jump model 국면 → PCA(k=5) → Σ⁻¹v 포트폴리오 백테스트, 진단 패널 저장. 옵션 `--lam`, `--volscale`, `--long`, `--ncand`, `--ddonly` |
| `diagnose.py` | H1'~H3' 진단: 축별 위험 비중, 축별 회귀, 순위 구간표, 정적 대 타이밍 패널 |
| `regimes.py` | 44개 팩터의 사후·실시간 국면, 다음 달 예상치, 국면 통계(전환 횟수, 지속일, 실시간-사후 일치율) |
| `pca_compare.py` | 원래 z와 변동성 조정 z의 PCA 축 비교 |
| `test_jm.py` | jump model 자체 검사(알려진 국면 4구간 복원) |

```bash
# 프로젝트 루트에서 실행. data/ 폴더(팩터 long 파일)는 저장소에 없다.
python3 code/analysis/run_mvp.py --lam 10 --volscale --long data/04_factors_long/korea_data_factor_capw.csv
python3 code/analysis/diagnose.py results/mvp_lam10_vs_sym_capw
```

## 결과 (`results/`)

주 사양(λ=10, 변동성 조정, symfeat)을 가중 방식 4가지로 돌린 결과다. OOS 88개월(판단 2019-06~2026-09, 채점 2019-07~2026-10).

| 폴더 | 가중 방식 |
|:---|:---|
| `mvp_lam10_vs_sym_base` | 시총가중 |
| `mvp_lam10_vs_sym_ex2` | 시총가중, 삼성전자(005930)·SK하이닉스(000660) 제외 |
| `mvp_lam10_vs_sym_capw` | 종목 시총을 코스피 80분위로 상한 (본 연구의 주 가중) |
| `mvp_lam10_vs_sym_capshare` | 분위 안 비중 상한 max(10%, 1/n) |

각 폴더에는 `summary.txt`(전략 성과), `diagnose.txt`(진단), `pc_r2.csv/png`(주성분별 설명력), `strategy_returns.csv`(월별 전략 수익률)가 있다.
이 결과는 jump model 초기값 10개(`--ncand 10`)로 돌렸다. 현재 `run_mvp.py` 기본값은 프로토콜에 맞춘 2개다.

Python 3.9.6, numpy 2.0.2, pandas 2.3.3, scikit-learn 1.6.1, matplotlib 3.9.4, statsmodels 0.14.6.
