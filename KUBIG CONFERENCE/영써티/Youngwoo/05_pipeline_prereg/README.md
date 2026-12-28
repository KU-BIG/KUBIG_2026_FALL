# 05_pipeline_prereg

담당: 서영우. 고정 파이프라인, 단계별 분석 스크립트, 사전 등록 문서.

## 들어 있는 것
| 폴더 | 내용 |
|---|---|
| `pipeline/` | 고정 파이프라인(20개 파일, 테스트 포함). 사전 등록 뒤 바꾸지 않았다. 해시 목록: `prereg/code_snapshot_v1_manifest.txt` |
| `code/` | 단계별 스크립트(65개). 아래 표 |
| `prereg/` | 프로토콜 v0 ~ v1, 부속 결정 기록, 코드 스냅숏 목록, 실행 환경 |

## pipeline/
| 파일 | 내용 |
|---|---|
| `__init__.py` | Market Regime 파이프라인 (2단계 준비). 이전 단계 코드(work/code/run_mvp_p0.py, p1*_analysis.py)와 같은 계산을 모듈로 정리한다. |
| `config.py` | 사양을 하나의 설정 객체로. |
| `data.py` | 입력 어댑터. 공통 형식 Data |
| `diagnostics.py` | 덤프 하나(run.run 결과)에서 프로토콜 통계 묶음을 계산한다 (시뮬레이션용). |
| `estimators.py` | 프로토콜 4절 추정량. |
| `jm_numba.py` | [P4] jump model 가속: 거리 행렬 L 과 DP (regime._loss, regime._dp) 를 numba 로 컴파일한 것. |
| `portfolio.py` | PCA, D/R 분해, 비중과 정규화, 회전율(z, 금액), 손익분기 비용, 위험 몫. |
| `regime.py` | z 조정, volscale, 국면 특징, 2국면 jump model, 국면 예상치. |
| `run.py` | 설정 하나로 OOS 루프 전체를 돌리고 덤프를 저장한다 (oos_dump.npz, is_dump.npz, strategy_returns.csv, summary.txt). |
| `simulate.py` | 시뮬레이션 자료 생성 (프로토콜 8절, p2prep Part B). |
| `tests/common.py` | 테스트 공용: 경로, 실행 캐시(한 프로세스 안), 덤프 비교, 기준 없음 건너뛰기. |
| `tests/conftest.py` | pytest 용 경로 설정 (pytest 가 설치되어 있을 때만 쓰임). |
| `tests/run_tests.py` | 테스트를 한 번에 돌린다 (pytest 없이). pytest 가 있으면 `python -m pytest work/pipeline/tests` 로도 돈다. |
| `tests/test_equivariance.py` | 등변성: symfeat 에서 롱숏 부호를 뒤집어도 모든 전략 월수익이 같은지. |
| `tests/test_estimators.py` | A-2.4 추정량. |
| `tests/test_leak.py` | A-2.2 누수: 리밸런싱 t 이후 일별·월별 자료를 잡음으로 바꾸거나 행 순서를 섞어도 t 의 산출이 같은지 (0단계 p0_leak 과 같은 방식). |
| `tests/test_p4.py` | [P4] 4단계 준비 작업 테스트. |
| `tests/test_p5.py` | [P5] 5단계 테스트. |
| `tests/test_repro.py` | 재현. |
| `tests/test_simulate.py` | [P3] 시뮬레이션 생성기 (실행 없이 생성만 확인). |

## code/ (단계별)
| 단계 | 스크립트 |
|---|---|
| 0단계: 자료 점검, 누수 점검, 원래 결과 재현 | `p0_analysis.py`, `p0_data_diff.py`, `p0_inspect_data.py`, `p0_inspect_data2.py`, `p0_inspect_vw.py`, `p0_leak.py`, `p0_run_all.sh` |
| 1단계: 탐색 결과 재분석(η, 자기상관 등) | `p1_analysis.py`, `p1_run_all.sh`, `p1b_analysis.py`, `p1b_run_all.sh`, `p1c_analysis.py`, `p1c_fetch_kospi.py`, `p1c_q1_eta_fe.py`, `p1c_q1b_acf.py` |
| 2단계: 시뮬레이션 설계 시험 | `p2sim_analyze.py`, `p2sim_run.py`, `p2sim_v2_analyze.py`, `p2sim_v2_korea.py`, `p2sim_v2_part3.sh`, `p2sim_v3_analyze.py`, `p2sim_v3_korea.py`, `p2sim_v3_partBC.sh`, `p2sim_v3_run.py` |
| 3단계: 팀 자료 통합, 가중 방식 비교, SJY 진단 대조 | `p3_make_runs.py`, `p3_part0_copy.py`, `p3_part1_inspect.py`, `p3_part2_old_repro_sign.py`, `p3_part2_sjy_compare.py`, `p3_part2_sjy_diag_check.py`, `p3_part3_korea.py`, `p3_report_tables.py`, `p3b_korea.py` |
| 4단계: 준비 작업(가속, 가중 비교, 미국 HKS) | `p4_make_runs.py`, `p4_part1_copy.py`, `p4_part2_capw_compare.py`, `p4_part2b_capw_jhp_run.py`, `p4_part35_compare.py`, `p4_part5_korea_timing.py`, `p4_part6_hks.py`, `p4_part7_timing.py` |
| 5단계: 미국 패널, Rm, 기준 통계 | `p5_part1_us_panel.py`, `p5_part2_rm_timing.py`, `p5_part3_timing_nv.py`, `p5_part4_stats_ref.py` |
| 6단계: 한국 최종 실행, 합치기, 판정 | `p6_judge.py`, `p6_merge.py`, `p6_part0_record.py`, `p6_run.py`, `p6_tables.py`, `p6b_share.py`, `p6b_verify.py`, `p6d_test_rules.py`, `p6e_analysis.py` |
| 7단계: BB-dm 치우침 진단(탐색적) | `p7b3_summary.py`, `p7b_bbdm_diag.py` |
| 8단계: 미국 확증 실행, 합치기, 판정 | `p8_us_run.py`, `p8d_analysis.py` |
| 재현 확인(컴퓨터 등급), 입력 확인 | `verify_grade.py`, `verify_inputs.py`, `verify_machine.py` |
| 국면 탐색 원래 코드(MVP 백테스트, 국면, PCA 비교)를 가져와 점검·수정한 사본([P0] 표시) | `pca_compare.py`, `regimes.py`, `run_mvp.py`, `run_mvp_p0.py` |

각 스크립트 첫 줄에 하는 일이 적혀 있다.

### 국면 탐색 코드 사본 4개와 원본의 차이
원본은 SJY의 국면 탐색 묶음 `국면탐색_분석/code/`(2026-12-04, `run_mvp.py`는 `--volscale` 추가본)이다. SJY 2026-12-10 묶음의 `pca_compare.py`, `regimes.py`도 같은 원본이다. 네 파일 모두 원본과 같지 않아서(서영우가 고친 판) 여기에 넣었다. 고친 곳에는 `[P0]` 주석이 있다.

| 파일 | 원본과 다른 점 |
|---|---|
| `code/pca_compare.py` | 1줄: 원본 docstring에 닫는 따옴표가 없어 SyntaxError가 나던 것을 닫음. 계산은 같다 |
| `code/regimes.py` | 1줄: 출력 경로를 `results/`에서 `work/results/`로 바꿈. 계산은 같다 |
| `code/run_mvp.py` | 입력 읽기만 바꿈: 원본 `load()`는 팩터별 wide csv(`data/04_factors/{ret10,totalme10,bmc10}_{팩터}.csv`)를 읽었고, 이 판은 long csv 하나(`korea_data_factor.csv`)를 피벗해 같은 모양으로 돌려준다. 팩터 순서는 알파벳 순(원본 `name_map.csv` 순서를 알 수 없어서), 출력 경로는 `work/results/`. 계산식은 같다 |
| `code/run_mvp_p0.py` | 원본에 없는 새 파일. `run_mvp.py`의 점검용 사본으로, 옵션을 모두 끄면 `run_mvp.py`와 월수익까지 같다. 추가: 시드 고정(`--seed`), 중간값 저장, `--flip`, `--start88`, `--ncand 10`, `--bmlag`, `--symfeat`, 병렬 실행. 자세한 목록은 파일 첫머리 docstring |

## prereg/
| 파일 | 내용 |
|---|---|
| `protocol_v0.md`, `protocol_v0_2.md`, `protocol_v0_3.md` | 프로토콜 초안과 개정 |
| `protocol_v1_candidate.md`, `protocol_v1_1_candidate.md` | v1 확정 후보 |
| `protocol_v1.md` | **확정본**(2026-12-21, SHA-256 `adf577f8a1c3ba6ee4aede8520f7912af0d227b70e632e5d3894d6c6ecdf13ca`) |
| `protocol_record.md` | 확정 기록과 부속 결정 A1~A7(각 결정까지의 기록 해시) |
| `code_snapshot_v1_manifest.txt` | 고정 코드 파일별 SHA-256 목록(SHA-256 `61254f06…07b1`) |
| `env_v1/` | conda 환경(Windows 명시 목록, `environment.yml`, `environment_linux.yml`) |
| `environment.txt`, `environment_p4.txt` | 실행 환경 패키지 버전 목록(`p4`는 numba 추가 뒤). `protocol_v1.md` 3절과 `protocol_record.md`가 해시로 참조 |
| `input_hashes_v2.csv`, `input_hashes_v3.csv` | 입력 자료 파일의 원천·사본 경로와 SHA-256 대조표(자료 값은 없음) |
| `share_manifest_v1.txt` | 팀 공동 실행용 자료 묶음의 파일별 SHA-256 목록(자료 값은 없음) |

- **JKP 미국 대응표**(`prereg/jkp_map_v1/`, 부속 결정 A1)는 여기 넣지 않았다. JHP가 올리는 `04_jkp_comparison/task4_jkp_us_map/`을 참조한다(같은 파일, 해시는 `protocol_record.md` A1).

## 관련 보고서
`../07_results_reports/p6_report.md`(한국), `p7_report.md`(BB-dm 진단), `p8_report.md`(미국).
