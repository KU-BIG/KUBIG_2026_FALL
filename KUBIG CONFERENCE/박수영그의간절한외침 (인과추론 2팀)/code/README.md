# 코드

분석에 쓴 파이썬 파일 76개입니다. 핵심 계산만 보려면 [노트북](../노트북/이중차분법_따라가기.ipynb)이 편합니다.

- 저장소 맨 위 폴더에서 `python code/run_B2.py`처럼 실행합니다.
- `raw/`(국토교통부 실거래가)와 `kb/`(KB 시세) 폴더가 있어야 합니다. 받는 방법은 [데이터 안내](../데이터/README.md)에 있습니다. KB 시세가 없으면 대부분 실행되지 않습니다.
- 코드 안의 `kb/...사전기록.md`, `kb/...결과.md`는 작업할 때의 위치입니다. 이 저장소에서는 [`시행착오/`](../시행착오/README.md)에 주제별로 있습니다.

## 자료 준비와 공통

| 파일 | 하는 일 |
|---|---|
| [build_dataset.py](build_dataset.py) | 팀 공통 데이터 생성: raw/ → 공유/서울아파트매매_2018_2021.csv |
| [fetch_trades.py](fetch_trades.py) | 국토부 아파트 매매 실거래 수집. 시군구 × 계약월 단위로 raw/에 저장. 키는 파일에서 읽음. |
| [kb_build.py](kb_build.py) | KB 수집 결과(kb/raw) → 단위 매핑, 월별 시세, 실거래 패널. |
| [kb_check.py](kb_check.py) | KB 수집 결과 점검: 연결률, 실거래 평균 vs KB 2019.11 시세 분류 비교. |
| [load.py](load.py) | 강남 3구 실거래를 읽는 공통 함수 |
| [post_results.py](post_results.py) | 설계 확정 후 대책 후 효과: B2(메인) + 지역별, A 추세 보정, 민감도 분석. 그리고 봉인 파일 출력. |

## 대조군 설계 비교

| 파일 | 하는 일 |
|---|---|
| [diagnostics.py](diagnostics.py) | 실험군(15\~18억)·대조군(12\~15억) 진단: 비슷한가 / 대책 전 평행한가 / 대안 비교 / 수요 이동. |
| [experiments.py](experiments.py) | 대조군 설계 비교 실험: A(같은 단지 다른 평형), B(같은 동·평형 다른 단지), C1(다른 동네 비슷한 가격대), C2(다른 동네 같은 평형·연식), D(추세가 가장 비슷한 짝). |
| [explore_basics.py](explore_basics.py) | 집값 구성 요소 탐색 (2019년, 서울, 해제 제외): 면적·층·단지/연식. |
| [explore_trends.py](explore_trends.py) | 대책 전(2018Q1\~2019Q4) 상승률 흐름이 집단끼리 나란한가. 같은 단지·평형의 시간 변화만 사용(단위 고정효과 + 층 통제). |
| [run_B2.py](run_B2.py) | B2: kb/B2_사전기록.md의 규칙대로 B를 다듬은 버전. 대책 전 진단만 출력. |
| [verify.py](verify.py) | 실험 코드 검증: ① 분류 점검 ② 가짜 효과 심기 ③ 집단 뒤섞기. |
| [walkthrough.py](walkthrough.py) | 그림의 점 하나(2020Q2)를 손계산으로 재현: 단위별 분기 평균 → 단위별 변화 → 칸별 이중차분 → 칸 평균. |

## 본 결과와 평행추세

| 파일 | 하는 일 |
|---|---|
| [cell_audit.py](cell_audit.py) | 칸 전수조사: 대책 전 정보만 사용. |
| [cell_check.py](cell_check.py) | 칸별 이중차분을 하나하나 보면 무엇이 보이나: 칸별 숫자의 퍼짐이 우연보다 큰가, 구별 차이가 대책 전에도 있었나. |
| [combos7.py](combos7.py) | 조건 일곱 조합의 대책 전 나란함. |
| [eventstudy_plot.py](eventstudy_plot.py) | B2 이벤트 스터디 그림: 분기별 실험군-대조군 차이와 무작위 뒤섞기 범위. |
| [leave_one_out.py](leave_one_out.py) | 구, 동, 칸을 하나씩 빼고 본 결과 다시 계산. 대조군 가격대를 바꾼 결과. |
| [post_map.py](post_map.py) | 대책 후 지도: 대책 전 지도와 같은 묶음·같은 섞기(같은 씨앗)로 대책 뒤 가격 격차. |
| [pretrend_map.py](pretrend_map.py) | 대책 전 나란함 지도: (A) B2 같은 동·평형 칸 안의 대책 전 흐름, (B) 칸을 얼마나 잘게 맞추느냐에 따른 흔들림, (C) 구별·동별 흔들림. |
| [pretrend_small.py](pretrend_small.py) | 대책 전 나란함: B2 안의 작은 묶음(구별, 동별, 거래 많은 칸/적은 칸). pretrend_map.py의 C를 다시 계산. |
| [real_lines.py](real_lines.py) | 실험군의 실제 가격 흐름과, 대조군만큼 움직였을 때의 흐름. 대조군이 15억을 넘은 비율. |
| [run_B2_trim.py](run_B2_trim.py) | 칸 점검 강건성 (kb/칸점검_사전기록.md 결정 2): 대책 전 KB 흐름이 칸 중앙값에서 10%p 넘게 벗어난 단위를 빼고 B2 재추정. |
| [spec_curve.py](spec_curve.py) | 본 설계의 세팅을 하나씩 바꿔 6개월 효과를 다시 계산. |

## 예측 모델로 풀기

| 파일 | 하는 일 |
|---|---|
| [blank_test.py](blank_test.py) | 예측 모델(M4)이 틀린 이유: 빈칸이 통째로 비어서인가, 재료(집 평균 가격) 때문인가. |
| [cf_predict.py](cf_predict.py) | 반사실 예측 실험: 모델 사다리(M0\~M4)로 실험 집의 '대책이 없었다면' 가격을 예측. |
| [hole_test.py](hole_test.py) | 흩어진 구멍 시험과 오차의 금액. |
| [r2_rmse.py](r2_rmse.py) | 같은 시험을 R², RMSE, MSE로 채점. |

## 가장 비슷한 집을 찾으면 생기는 과적합

| 파일 | 하는 일 |
|---|---|
| [pair_compare.py](pair_compare.py) | 데이터가 고른 짝(추세) 대 아무 집 대 같은 동·평형 짝. |

## 중간에 15억을 넘은 집

| 파일 | 하는 일 |
|---|---|
| [area_mix.py](area_mix.py) | 대책이 금지하지 않은 9\~15억 집: 강남·서초구와 나머지 구의 흐름 차이. |
| [cross15.py](cross15.py) | 15억 선을 넘나든 집: 달마다 KB 시세로 다시 나눈 불연속 비교. |
| [cross15_explore.py](cross15_explore.py) | 넘나든 집: 결과를 본 뒤에 한 탐색(판정에 쓰지 않음). |
| [cross_rules.py](cross_rules.py) | 15억을 넘은 집을 다루는 세 방법, 그리고 집단 나누는 기준만 바꾼 선행 연구식 비교. |
| [doubt3_far_control.py](doubt3_far_control.py) | 의심 3: 15억을 넘을 수 없는 9\~12억을 비교 상대로. 가격과 거래량. |
| [fixed_groups.py](fixed_groups.py) | 단계 2 (1차 확인): 집단을 대책 전 실거래가로 고정. |
| [regroup_side.py](regroup_side.py) | 거래될 때 가격으로 나누는 기준을 실험군과 대조군에 한쪽씩만 적용. |
| [replicate.py](replicate.py) | 임현묵 논문 표 23·26·27 재현. 집단 = 각 거래의 실거래가(논문 방식). |

## 통제집단합성법

| 파일 | 하는 일 |
|---|---|
| [scm.py](scm.py) | 통제집단합성법 (kb/SCM_사전기록.md 설계대로). |
| [scm_check.py](scm_check.py) | 통제집단합성법 결과 정리용 점검 두 가지 + 그림. |
| [scm_donors.py](scm_donors.py) | 재료(묶는 방법)를 바꿔 본다. |
| [scm_example_plot.py](scm_example_plot.py) | 통제집단합성법 설명용 그림: 서초구·강남구 15\~20억 지수(실제)와 가짜 쌍둥이. 2019.11 = 100. |
| [scm_overfit.py](scm_overfit.py) | 통제집단합성법 과적합 점검: 앞 2·3·4년으로만 비율을 정하고, 남은 대책 전 기간에서도 쌍둥이가 맞는지 본다. |
| [scm_real.py](scm_real.py) | 실거래가 통제집단합성법 + 과적합 방지 장치(합성 이중차분법, 책 9.8). |
| [scm_tune.py](scm_tune.py) | 제약(벌점) 정도 고르기: 2017·2018로 고르고 2019로 시험. |
| [scm_vs_did.py](scm_vs_did.py) | 맞히기 시험 (KB 시세): 2015\~2018년만 보고 2019년을 맞힌다. 이중차분법(같은 칸) vs 통제집단합성법. |
| [scm_vs_did_real.py](scm_vs_did_real.py) | −3.5 대 −4.9: 실거래, 같은 실험 집(B2 260개)에 대조군만 바꿔 비교. |

## 성향점수와 메타러너

| 파일 | 하는 일 |
|---|---|
| [meta_age_gn.py](meta_age_gn.py) | 메타러너: 연식과 강남3구 여부에 따라 효과가 달랐나 (kb/메타러너_사전기록.md). |
| [meta_jeonse.py](meta_jeonse.py) | 대출에 더 기대던 집(전세가율 낮은 집)이 더 눌렸나. |
| [meta_jeonse_real.py](meta_jeonse_real.py) | 3번 시험: 메인(B2) 실거래 회귀에 실험 × 분기 × 전세가율을 넣는다. |
| [ps_did.py](ps_did.py) | 성향점수 이중차분(IPW-DiD). |

## 우연, 원래 흐름, 코로나, 옮겨 간 수요

| 파일 | 하는 일 |
|---|---|
| [doubt12_ladder.py](doubt12_ladder.py) | 의심 12: 거리 사다리. 옆(N) / 같은 구 다른 동(F1) / 먼 구(F2)의 9\~15억을 같은 평형·같은 1억대 칸 안에서 비교. |
| [doubt1_scale.py](doubt1_scale.py) | 의심 1: 집값은 금액으로 오르나, 비율로 오르나? 대책 전 KB 시세만 사용. |
| [doubt2_spread.py](doubt2_spread.py) | 의심 2: 뷰·인테리어·흥정처럼 측정 못 하는 것이 값을 얼마나 벌리나? |
| [doubt4_composition.py](doubt4_composition.py) | 의심 4(급매·저층)와 2-b(한강뷰 유행) 시험. |
| [doubt5_rolling.py](doubt5_rolling.py) | 의심 5: 15억 금지가 없던 달마다 가짜 대책을 놓고 같은 규칙으로 격차를 잰다. |
| [doubt7_covid.py](doubt7_covid.py) | 의심 7 (코로나): 두 달 구간마다 비싼 집 - 덜 비싼 집 격차. |
| [doubt7b_covid_dates.py](doubt7b_covid_dates.py) | 의심 7b (코로나): 31번 환자(2020.2.18) 전후로 다시 자르기. |
| [doubt9_anticipation.py](doubt9_anticipation.py) | 의심 9: 미리 움직였나? |
| [fetch_trades_hist.py](fetch_trades_hist.py) | 국토부 아파트 매매 실거래 2006\~2017 수집 (의심 5용). raw_old/에 저장해 기존 raw/와 섞이지 않게 한다. |
| [placebo_B2.py](placebo_B2.py) | B2 규칙 그대로, 문턱만 옮긴 가짜 문턱 시험. |
| [shuffle200.py](shuffle200.py) | 실험군과 대조군의 이름을 200번 섞기. |
| [placebo_fixed.py](placebo_fixed.py) | 가짜 시점 검정: 1년 앞으로 옮겨 같은 절차 반복. 배정 = 2018.01\~11 평균가, 기준 = 2018Q4, 창 = 2019Q3까지(실제 대책 전). |

## 대출 금지만의 효과를 떼어 낼 수 있을까

| 파일 | 하는 일 |
|---|---|
| [band_raw.py](band_raw.py) | 1억 단위 줄마다 실제 상승률 그대로 (9억대 대비 아님). 표본은 의심 8과 같다. 서술용. |
| [build_2223.py](build_2223.py) | 해제(2022.12.1) 분석용 데이터 준비: raw_new/(2022\~2023 실거래) + kb/raw_2223/(KB 시세) → kb/panel_2223.csv, kb/series_2223.csv |
| [curve.py](curve.py) | 가격 구간별 효과 곡선: 같은 동·평형(7단계) 칸 안에서 각 KB 2019.11 가격 구간을 기준 구간(9\~12억)과 비교. |
| [doubt13_lift.py](doubt13_lift.py) | 의심 13: 2022.12.1 15억 대출 금지 해제. |
| [doubt8_bands.py](doubt8_bands.py) | 의심 8: 1억 단위 줄마다 대책 전 반년 -> 후 반년 상승률(9억대 대비). 15억에서 계단이 있나. |
| [growth_5y.py](growth_5y.py) | 가격대별 반년 상승률, 2017 상반기\~2021 하반기 (실거래, 집 고정효과·층 보정). 표본·분류는 의심 8과 같다(2019.11 KB 시세). 서술용. |
| [plot_curve.py](plot_curve.py) | 가격대별 효과 곡선 그림 |
| [plot_growth_5y.py](plot_growth_5y.py) | 가격대별 반년 상승률 그림. 자료: kb/가격대별_반년상승률.csv (growth_5y.py) |
| [step15_exposure.py](step15_exposure.py) | 15억 계단 시험: 비탈(β) + 노출(γ). |
| [band_slope_pre.py](band_slope_pre.py) | 비쌀수록 덜 오르는 모양이 대책 전에도 있었나. doubt8_bands와 같은 비교를 반년씩 앞당겨 계산. |

## 거래량

| 파일 | 하는 일 |
|---|---|
| [covid_volume_bands.py](covid_volume_bands.py) | 대책 전후 두 달의 거래 건수를 다른 해와 비교 |
| [covid_volume_counts.py](covid_volume_counts.py) | 코로나 전후 거래 건수 세기 |
| [volume_did.py](volume_did.py) | 같은 동, 같은 평형끼리 비교한 거래량 차이. 비교하는 해를 2019년과 2018년으로 바꿔 본다. |
| [volume_simple.py](volume_simple.py) | 거래량 단순 비교: KB 2019.11 가격대별 월 거래 건수를 대책 전 수준 = 100으로 맞춰 비교. |
