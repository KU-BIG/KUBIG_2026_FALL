# data/ 폴더 구조

한국 주식시장 팩터 데이터 전체가 이 폴더에 있다. 폴더 번호는 **데이터가 만들어지는 순서**다.

```
01_raw  →  02_tidy  →  03_panel  →  04_factors        05_macro (별도)
원자료      정제 테이블    종목 패널     팩터 포트폴리오      거시 지표
```

분석에 바로 쓰는 것은 **`04_factors/`**(팩터)와 **`05_macro/`**(거시 지표)뿐이다. 나머지는 팩터를 다시 만들 때만 필요하다.

---

## 한눈에 보기

```
data/
├── README.md                ← 이 문서
├── 01_raw/                  API 응답 원본 (가공 없음). 재수집 없이 다시 빌드할 때 쓴다
│   ├── krx_daily/           KRX 일별 시세 (시장_YYYYMMDD.json.gz)
│   ├── krx/                 KRX 월말 시세 (시장_YYYYMM_YYYYMMDD.json)
│   ├── krx_base/            KRX 종목기본정보 (상장일 LIST_DD → age 팩터)
│   ├── dart_full/{FY}/      DART 전체 재무제표, 사업보고서 (FY2015~2025)
│   ├── dart_q/{FY}_{보고서}/ DART 분기 재무제표 (11013=1분기, 11012=반기, 11014=3분기)
│   ├── dart_multi/          DART 주요계정 (다중회사)
│   ├── dart_company/        DART 기업개황 (업종코드, 설립일)
│   ├── dart_filings/        DART 공시검색 (사업보고서 최초 접수일)
│   └── ecos/                ECOS 국고채 1년 일별
├── 02_tidy/                 원자료를 정리한 기업 단위 테이블
├── 03_panel/                종목 × 날짜 패널 (수익률, 시총)
├── 04_factors/              ★ 팩터 포트폴리오 (분석용)
│   ├── monthly/             월별: ret10, bmc10, totalme10, n10 × 45팩터 = 180개 파일
│   ├── daily/               일별: ret10, totalme10, n10 × 45팩터 = 135개 파일 (bmc10 없음)
│   └── name_map.csv         한국 45개 팩터 목록 (index, name, short_name)
├── 05_macro/                ★ ECOS 거시 지표 (분석용)
├── reference/               참고 자료 (분석 입력 아님)
│   ├── us_ft_monthly/       HKS(2020) 미국 원본 팩터 파일 + anom_doc.pdf (팩터 정의서)
│   ├── factor_specs/        50개 팩터 정의·데이터 출처 조사표 (Status 열은 갱신 안 됨)
│   └── name_map_us50.csv    미국 원본 50개 팩터 목록
└── _archive/                지난 빌드 백업, 테스트, 로그. 지워도 분석에 영향 없음
```

---

## 04_factors/ — 팩터 포트폴리오

### 파일 이름 규칙: `{값}10_{팩터}.csv`

| 접두어 | 내용 | 월별 | 일별 |
|---|---|:-:|:-:|
| `ret10_` | 분위별 시총가중 수익률 | ✓ | ✓ |
| `totalme10_` | 분위별 시가총액 합계 | ✓ | ✓ |
| `n10_` | 분위별 종목 수 | ✓ | ✓ |
| `bmc10_` | 분위별 B/M (HKS valuation 신호용) | ✓ | ✗ |

### 파일 형식

```
date,p1,p2,...,p10
07/2014,0.0029,-0.0104,...,0.0804        ← 월별: MM/YYYY
07/01/2014,0.0078,-0.0005,...,0.0123     ← 일별: MM/DD/YYYY
```

- `p1`~`p10`은 10분위 포트폴리오다. **p10이 long 쪽이다.** 미국 원본과 방향을 맞추려고 18개 팩터는 정렬 방향을 이미 뒤집었다(size, growth, inv, igrowth, invcap, sgrowth, nissa, accruals, noa, ciss, lrrev, momrev, strev, indrrev, indrrevlv, ivol, betaarb, shvol). 그래서 long-short 수익률은 항상 `p10 − p1`이다.
- 일별 파일은 월별과 같은 보유 종목을 그 달 안의 매 거래일에 평가한 값이다.

### 팩터 45개와 시작 시점 (끝은 모두 2026-10)

| 시작 | 팩터 |
|---|---|
| 2014-07 | size, value, ep, sp, valmom, mom, mom12, momrev, indmom, indrrev, strev, season, roaa, roea, nissa, nissm, price, betaarb, age, shvol |
| 2014-11 | ivol, indrrevlv, indmomrev |
| 2015-07 | growth, ciss, lrrev |
| 2016-04 | valuem |
| 2016-06 | roa, roe, rome |
| 2016-07 | prof, valprof, valmomprof, fscore, cfp, lev, noa, inv, invcap, igrowth, sgrowth, aturnover, gmargins, accruals |
| 2018-12 | sue |

- HKS 50개 중 빠진 5개: debtiss, repurch, gltnoa, shortint, dur. 이유는 [data_audit_and_todo.md](data_audit_and_todo.md)에 있다.
- 알려진 결측: fscore는 점수가 정수라 빈 분위가 생긴다(NaN). indmom은 2018-10 p2 한 칸이 비어 있다. 둘 다 미국 원본에서도 나타나는 현상이다.
- 2014~2015 재무값은 FY2015 보고서의 전기 열에서 가져왔다. 그래서 이 구간에는 생존편향이 있다.

---

## 05_macro/ — 거시 지표 (ECOS)

| 파일 | 열 | 빈도 | 기간 |
|---|---|---|---|
| ECOS-BASE.csv | BASE (기준금리) | 일별 | 2013-01~ (최신 날짜가 위) |
| ECOS-CALL.csv | CALL1D (콜금리 1일) | 일별 | 2013-01~ (최신 날짜가 위) |
| ECOS-KTB.csv | KTB01 (국고채 1년) | 일별 | 2013-01~ (최신 날짜가 위) |
| ECOS-KTB10.csv | KTB10 (국고채 10년) | 일별 | 2013-01~ (최신 날짜가 위) |
| ECOS-CLI.csv | cli_lead, cli_coin, cli_lag, cycle_lead, cycle_coin (경기종합지수) | 월별 | 2009-01~ |
| ECOS-IP.csv | ip_all, ip_mfg (+ `_sa` 계절조정) (산업생산지수) | 월별 | 2009-01~ |
| inflation.csv | inflation | 월별 | 2010-01~ |

아직 수집하지 않은 것: VKOSPI, 원/달러 환율, 외국인 순매수, S&P 500, 미국 금리.

---

## 02_tidy/, 03_panel/ — 중간 산출물

| 파일 | 내용 | 만드는 스크립트 |
|---|---|---|
| 02_tidy/krx_dart_map.csv | 종목코드 ↔ DART corp_code | |
| 02_tidy/accounts_annual.csv | 연간 주요계정 (공시일 포함) | make_tidy_accounts.py |
| 02_tidy/accounts_full.csv | 연간 전체 재무제표에서 뽑은 계정 | |
| 02_tidy/accounts_quarterly.csv | 분기 재무 (2016 1분기~) | make_tidy_quarterly.py |
| 02_tidy/filings_annual.csv | 사업보고서 접수 내역 | collect_dart_filings.py |
| 02_tidy/industry.csv | 업종코드 (KSIC) | collect_dart_company.py |
| 02_tidy/krx_listdate.csv | 최초 상장일 | collect_krx_listdate.py |
| 02_tidy/factors.csv, factor_variables.csv, constants.csv | 팩터 정의·변수·상수 표 | |
| 03_panel/monthly_stock.csv | 종목 × 월 (수익률, 시총, 거래량, 시장구분), 2010-07~ | |
| 03_panel/monthly_stock_2013start.csv | 위와 같고 2013년 시작 | |
| 03_panel/daily_panel.npz | 일별 4,018일 × 3,619종목 (`ret`, `mktcap`, `adj`, `dates`, `codes`) | |

스크립트는 모두 [code/trans/](../code/trans/)에 있고, 팩터를 만드는 스크립트는 `build_korea_ft_data.py`다. 빈칸으로 둔 파일은 이를 만드는 스크립트가 `code/trans/`에 없다.

---

## 스크립트에서 경로를 찾는 방식

스크립트는 `code/`를 기준(BASE)으로 아래 바로가기(심볼릭 링크)를 통해 데이터를 찾는다. 바로가기가 새 위치를 가리키므로 **기존 스크립트를 고치지 않고 그대로 쓸 수 있다.**

| 스크립트가 쓰는 경로 | 실제 위치 |
|---|---|
| `code/data_raw/` | `data/01_raw/` |
| `code/tidy/`, `code/데이터/tidy/` | `data/02_tidy/` |
| `code/데이터/panel/` | `data/03_panel/` |
| `code/데이터/korea_ft/` | `data/04_factors/monthly/` |
| `code/데이터/korea_ft_daily/` | `data/04_factors/daily/` |
| `code/데이터/korea_data/` | `data/05_macro/` |

새로 짜는 분석 코드는 바로가기를 거치지 말고 `data/04_factors/...`를 직접 쓴다.

---

## 정리 전 경로 → 현재 경로 (2026-11-27 정리)

| 정리 전 | 현재 |
|---|---|
| data/korea_ft/ | data/04_factors/monthly/ |
| data/korea_ft_daily/ | data/04_factors/daily/ |
| data/korea_data/name_map.csv | data/04_factors/name_map.csv |
| data/korea_data/*.csv | data/05_macro/ |
| data/name_map.csv (미국 50개) | data/reference/name_map_us50.csv |
| code/tidy/ (실제 폴더) | data/02_tidy/ (`code/tidy`는 바로가기로 남김) |
| data/data_raw/{dart_*, krx*, ecos} | data/01_raw/ |
| data/data_raw/derived/ 의 패널 3개 | data/03_panel/ |
| data/data_raw/derived/ 의 audit·summary·log | data/_archive/logs/derived/ |
| data/data_raw/backup_* | data/_archive/backups/ |
| data/data_raw/{dart_test, krx_test, tmp_nodelist} | data/_archive/tests/ |
| data/data_raw/*.log | data/_archive/logs/ |
| data/data_raw/build_korea_ft_data_before_*.py | data/_archive/old_scripts/ |
| data/data_raw/accounts_full_backup.csv | data/_archive/ |
| data/data_raw.zip (1.4GB, 정리 전 data_raw 압축본) | data/_archive/ |
| FT-17APR19-monthly/ (프로젝트 루트) | data/reference/us_ft_monthly/ |
| csv/ (프로젝트 루트) | data/reference/factor_specs/ |

경로를 고친 파일: `code/qa_korea.py`, `code/trans/build_korea_ft_data.py`, `code/trans/make_tidy_accounts.py` (`data_raw/derived` → `데이터/panel`).

[data_audit_and_todo.md](data_audit_and_todo.md)에는 정리 전 경로가 그대로 적혀 있다. 위 표로 바꿔 읽으면 된다.

---

## 쓰는 예

```python
import pandas as pd, numpy as np
F = "data/04_factors/monthly"
names = pd.read_csv("data/04_factors/name_map.csv").short_name

ls = pd.concat({f: pd.read_csv(f"{F}/ret10_{f}.csv", index_col="date").eval("p10 - p1")
                for f in names}, axis=1)                              # 45개 long-short 수익률
bm = pd.concat({f: np.log(pd.read_csv(f"{F}/bmc10_{f}.csv", index_col="date"))
                   .eval("p10 - p1") for f in names}, axis=1)        # HKS bm spread
```
