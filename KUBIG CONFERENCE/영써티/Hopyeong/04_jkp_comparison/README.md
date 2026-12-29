# task2_jkp_korea: JKP 한국 자료와 우리 팩터 대조

> 이 폴더에는 코드와 작은 표만 있다. JKP 한국 원자료(`data_raw/`, 문서 `docs/`)와 우리 팩터 44개 CSV(`our_data/`, 80MB)는 용량과 자료 이용 조건 때문에 올리지 않았다. 아래 파일 목록의 해시는 원본 확인용으로 남겨 둔 것이다.

자료 대조만 했다. 국면, PCA, 타이밍 분석은 하지 않았다.

## 먼저 볼 파일

| 파일 | 내용 |
|---|---|
| opinion.md | 장기 표본으로 쓸 만한가, 이유, 주의점 |
| mapping_table.csv | 우리 44개 팩터와 JKP 팩터의 대응표, 판정 근거, 방향 |
| correlation_table.csv | 2016-07~2025-12 월간·일간 상관 (capw, base). `_n` 은 겹친 달 수 또는 날 수 |
| status_by_factor.csv | JKP 팩터별 시작일, 빈 달, 종목 수 (153개 전체) |
| n_stocks_by_year.csv | 팩터별·연도별 종목 수 (1994~2025) |
| market_daily_by_year.csv | 한국 시장 일간 자료의 연도별 점검 |
| split_stability.csv | 월간 상관을 앞뒤 57개월로 나눈 안정성 (split_stability.py가 만듦) |
| threshold_sensitivity.csv | 장기 표본 선정 기준(월간 상관)을 바꿨을 때 목록과 기간 (threshold_sensitivity.py가 만듦) |
| niss_check.csv | nissa, nissm이 JKP chcsho_12m과 상관이 낮은 이유 시험 (niss_check.py가 만듦) |
| fx_check_1997_98.csv | 1997~98년 일간 수익률의 환율 영향 확인 (fx_check.py가 만듦) |

## 자료 출처와 이용 조건

- JKP Global Factor Data (https://jkpfactors.com), 한국(kor), vw_cap. 2026-12-17에 내려받음.
- 이용 조건: 사이트에 "Data is licensed under CC BY-NC 4.0"(비상업, 출처 표시)이라고 적혀 있다.
- 사이트의 인용 요청: Jensen, Kelly, Pedersen (2023), "Is There a Replication Crisis in Finance?", Journal of Finance 78(5), 2465-2518.
- 대응표 근거 확인에 쓴 JKP 계산 코드: https://github.com/bkelly-lab/ReplicationCrisis 의 GlobalFactors/ (accounting_chars.sas, char_macros.sas, market_chars.sas), 커밋 67174c7f170bf8b952b3c86876f187fd9970b5ba (2026-05-29). 코드는 이 폴더에 넣지 않았다.
- 환율: 한국은행 ECOS, 원/미국달러 매매기준율(통계표 731Y001, 일별). fx_check_1997_98.csv에 1997-06~1998-12분만 담았다.
- 내려받기 주소 형식: https://data.jkpfactors.com/public/%5Bkor%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bvw_cap%5D.zip (all_factors 또는 mkt, daily 또는 monthly)
- our_data/korea_data_factor_capw_44.csv 는 KRX 자료로 만든 것이라 팀 안에서만 쓴다.

## 우리 자료

- capw: 코스피 시가총액 80번째 백분위로 cap 한 가중. 이번에 age, roa, roe, rome, valuem 을 더해 44개가 됐다(our_data/).
  5개 팩터는 신지유 코드의 복사본에 cap 만 더해 만들었다. 원래 가중으로 돌리면 v4 와 모든 칸이 같고, base·capw 수익률을 따로 계산해 일치를 확인했다.
- base: v4 파일(korea_data_factor_v4.csv, 12-10 전달본 계열)을 그대로 썼다.
- 롱숏 = p10 - p1 (p10 = 문헌상 사는 쪽. price 만 데이터셋 관례로 높은 주가).

## 다시 만들기

make_mapping.py, compare_corr.py, long_sample_status.py, fx_check.py(ECOS 키 필요), niss_check.py, threshold_sensitivity.py, split_stability.py, make_readme.py 순서로 이 폴더에서 실행한다.
make_mapping.py 와 compare_corr.py 는 옆 폴더의 우리 작업 파일(작업2 문헌방향 목록, v4, capw 44)을 읽으므로 이 폴더만으로는 다시 돌릴 수 없다.

## SHA-256

### JKP 원본 (압축 파일과 푼 CSV)

| 파일 | SHA-256 |
|---|---|
| data_raw/[kor]_[all_factors]_[daily]_[vw_cap].csv | `1d7edbb5fec49f187f70a1d84ed49cdd189d9399c0b49940fbbef60cf21f6cbe` |
| data_raw/[kor]_[all_factors]_[monthly]_[vw_cap].csv | `e90e75c7f2320da74a849d0d532ed8be5ab1ecc04a85395b2b3916cef6795201` |
| data_raw/[kor]_[mkt]_[daily]_[vw_cap].csv | `533426ecb5d6632a80bb0fce8c3847599e0dc3af23a2a7a49f944f86d30c3a3d` |
| data_raw/[kor]_[mkt]_[monthly]_[vw_cap].csv | `091de6b0f0b8f90d4ce0a012ba07159bca0a1a3f443096b765bddc6c413fb919` |

### JKP 설명 자료

| 파일 | SHA-256 |
|---|---|
| docs/Documentation.pdf | `141c9571f00445937356328e22fd030e69dea4b68dea986f85dda6859ca3cc7d` |
| docs/factor_details.xlsx | `4c579e4dcb93eed0897941d8f5f84e9cc784a2d3fc696be68a29a24e68206141` |
| docs/doc.txt | `ed8fe06247bdde10495753393bdebaa017ff0963b44da1d2f3be97ab28438d69` |

### 우리 자료

| 파일 | SHA-256 |
|---|---|
| our_data/korea_data_factor_capw_44.csv | `3bc474f4b85acf6604be224a88fcb26d385f28ea42bf92beb5c26ea97065e771` |

### 결과 표

| 파일 | SHA-256 |
|---|---|
| correlation_table.csv | `7953cceecd3cdee6fec2dd223961a46a837bd426b001dab0b563810d3f0451c0` |
| fx_check_1997_98.csv | `089a8de8f9643b9c7201732d5aa887cb266fa377b26cc671c63da47c8fb68fbd` |
| mapping_table.csv | `ff9e741b7b8bbab51486813e6042e6952c71a514f4417f5f14acc9d0786736dc` |
| market_daily_by_year.csv | `415ccb55fdee5620d4cd3ab0b9cba01c6ddf031b3dd6b9fa2330d87cb973d230` |
| n_stocks_by_year.csv | `6ffe97fe348aa24f7c8b2be01450c0931839b4a6506a9a3578cb126c7968783e` |
| niss_check.csv | `d79b4dd8c9617874daae6b806ae084f54cdfea7f651dcb21e2ba18489b93949e` |
| split_stability.csv | `a039ef145e6522d5ee9eb75e7108477f16926e11b1c1f9a6269a9773d291bf5c` |
| status_by_factor.csv | `1c65a632dcfd1c4a5a3d89aa5740450026a1d2a7c4d83f041d41505e48f07d94` |
| threshold_sensitivity.csv | `5fbaebe5f4d6db87c6aa4d378438ad3c93f6974e0bae3ba7b69bf6eb974b89fe` |


(보내는 용량을 줄이려고 data_raw의 내려받은 zip 4개는 뺐다. 같은 내용이 풀린 csv 4개로 들어 있고, 해시는 위 표의 csv 기준이다.)
