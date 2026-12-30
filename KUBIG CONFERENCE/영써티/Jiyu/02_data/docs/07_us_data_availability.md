# 미국 자료 확보 가능성 점검 (작업 3)

작성: 2026-12-08. 분석은 하지 않았다. 각 자료의 표본 파일을 직접 받아서 형식과 기간을 확인했다.

## 요약

| 자료 | 일별 | 가중 | 기간 | 분위 | run_mvp.py 입력 |
| --- | --- | --- | --- | --- | --- |
| **JKP** | 있음 | vw_cap, vw, ew | 미국 ~2025-12, 한국 1994-05~2025-12 | 3분위 + 롱숏 | 작은 변환으로 가능 |
| **HKS** (Factor Timing) | 있음 (제3자 사본) | vw | 1963-07~2018-06 | 10분위 | 경로만 바꾸면 가능 (형식이 우리와 같음) |
| **KNS** (Shrinking the Cross-Section) | 확인 못 함 | – | – | – | 공개 경로 없음 |

**추천**
- 확증 표본의 주 자료: **HKS 미국** (1963~2018, 10분위). 한국과 같은 10분위 방식이고 형식도 같아서 같은 코드로 바로 돌릴 수 있다.
- 강건성: **JKP 미국 vw_cap** (~2025). 기간이 길고, 한국 (a) 사양과 같은 capped 가중이다.
- 데이터 검증: **JKP 한국 vw_cap**. 우리 (a) 버전과 독립적으로 비교할 수 있다.

---

## 1. JKP Global Factor Data (jkpfactors.com)

| 항목 | 확인 결과 |
| --- | --- |
| 일별 | 있음. 한국과 미국 모두 일별·월별 제공. 월별만 있는 것은 frontier 시장의 2개 팩터(aliq_mat, ocfq_saleq_std)뿐 |
| 가중 | `vw_cap`(capped value weight, 기본값), `vw`, `ew` |
| 한국 포함 | 있음 (`kor`). 93개국과 4개 지역(world, developed, emerging, frontier) 중 하나 |
| 팩터 수 | 153개(13개 테마). 시장수익률 `mkt`도 따로 있음 |
| 기간 (vw_cap, 일별) | 한국: 팩터 1994-05-02 ~ 2025-12-30, 시장 1986-01-06 ~ 2025-12-30<br>미국: 팩터(be_me 기준) 1950-11-01 ~ 2025-12-31, 시장 1926-01-02 ~ 2025-12-31 |
| 포트폴리오 | 롱숏 수익률을 바로 제공한다. 구성 포트폴리오는 3분위(pf 1, 2, 3)이고 10분위는 없다 |
| 수익률 | USD 기준 초과수익률, 소수 |
| 접근 | 로그인 없이 공개 S3에서 받는다. 라이선스는 CC BY-NC 4.0(비상업). 인용: Jensen, Kelly & Pedersen (2023), *Journal of Finance* 78(5) |

**파일 형식**

```
# 팩터 롱숏: [kor]_[be_me]_[daily]_[vw_cap].csv
location,name,freq,weighting,direction,n_stocks,n_stocks_min,date,ret
kor,be_me,daily,vw_cap,1,37,15,1994-05-02,0.0174...

# 3분위 포트폴리오: portfolios/[kor]_[be_me]_[daily]_[vw_cap].csv
location,name,pf,n,freq,weighting,date,ret
kor,be_me,1.0,15,daily,vw_cap,1994-05-02,0.0201...
```

**다운로드 URL 패턴** (각 선택값을 `%5B`, `%5D`로 감싼다)

```
https://jkpfactors-data.s3.amazonaws.com/public/[{지역}]_[{팩터}]_[{daily|monthly}]_[{vw_cap|vw|ew}].zip
https://jkpfactors-data.s3.amazonaws.com/public/portfolios/[{지역}]_[{팩터}]_[{daily|monthly}]_[{가중}].zip
```

- 팩터 자리에는 개별 팩터 이름, `mkt`, `all_factors`(153개 전체), `all_themes`를 넣을 수 있다.
- 받을 수 있는 조합의 목록은 `public/availability.json`에 있다.

**run_mvp.py 입력으로 바꾸기: 가능 (작은 변환 필요)**
- `ret`을 팩터 × 날짜 표로 펼치면 롱숏 수익률 `ls`가 되고, 시장수익률은 `[mkt]` 파일을 쓴다.
- bmc(B/M)가 없어서 V_valuation 전략은 돌릴 수 없다. 주 분석(국면, PCA, H1'~H3')에는 영향이 없다.

**주의할 점**
- 초기 표본이 얇다. 한국은 1994년 초에 팩터당 약 40종목, 미국은 1950년대에 약 13종목이다. 표본 시작을 늦춰야 한다(예: 미국 1963년 이후).
- 2025-12에서 끝나서, 한국에서 문제가 된 2026년 쏠림 구간은 확인할 수 없다.
- 3분위 롱숏이라 우리의 10분위(p10 − p1) 롱숏보다 신호가 약하고 잡음이 적다.
- 수익률이 USD 기준이다. 롱숏은 양쪽이 같은 통화라 환율 영향이 거의 상쇄되지만, 시장수익률에는 환율이 들어간다.
- capped 가중의 정확한 정의(NYSE 시총 80분위에서 자르는지 등)는 문서 PDF를 읽지 못해 확인하지 못했다.

---

## 2. HKS: Haddad, Kozak, Santosh (2020) "Factor Timing" 50개 anomaly

| 항목 | 확인 결과 |
| --- | --- |
| 월별 | 이미 로컬에 있다: `data/reference/us_ft_monthly/FT-17APR19-monthly/` (55개 × ret10, n10, bmc10, totalme10) |
| 일별 | 있다: `FT-17APR19-daily` (55개 × ret10, n10, totalme10. bmc10 없음) |
| 기간 | 1963-07 ~ 2018-06 (일별 1963-07-02 ~ 2018-06-29, 13,844일) |
| 형식 | 10분위 p1~p10, 시총 가중. 우리 한국 데이터와 형식이 완전히 같다(우리 빌더가 이 형식을 따라 만들었다) |
| 가중 | 시총 가중만 있다. capped 없음 |
| 접근 | Kozak 홈페이지의 데이터 페이지(serhiykozak.com/data)가 지금은 404다. 일별은 제3자 복제 저장소(GitHub, lukaskoerber/Replication-Factor-Timing)의 사본으로만 확인했다 |

**run_mvp.py 입력으로 바꾸기: 가장 쉽다.** 데이터 경로와 name_map만 바꾸면 된다. 시장수익률도 지금처럼 size 분위로 계산할 수 있다.

**주의할 점**
- 일별 파일의 출처가 원저자가 아닌 제3자 사본이다. 논문에 쓰려면 원본과 같은지 확인해야 한다(예: 일별을 월별로 복리 합산한 값과 로컬 월별 원본을 비교).
- 2018-06에서 끝나서 한국 기간(2016~2026)과 겹치지 않는다.

---

## 3. KNS: Kozak, Nagel, Santosh (2020) "Shrinking the Cross-Section"

- 공개 다운로드 경로를 찾지 못했다. Kozak 홈페이지의 데이터 페이지가 404이고, 사본을 올린 저장소도 찾지 못했다.
- 쓰려면 저자에게 직접 문의하거나 학교 WRDS로 다시 만들어야 한다.

---

## 확인하지 않은 것

- 전체 다운로드는 하지 않았다. 표본 파일(한국·미국의 mkt, be_me 일별·월별, 한국 be_me 3분위)만 받아서 확인했다.
- JKP capped 가중의 정확한 정의
- HKS 일별 사본이 원본과 같은지

## 출처

- [JKP Factors](https://jkpfactors.com/), [데이터 페이지](https://jkpfactors.com/data), [availability.json](https://jkpfactors-data.s3.amazonaws.com/public/availability.json)
- [tidyfinance `download_data_jkp` 소스(URL 패턴)](https://rdrr.io/cran/tidyfinance/src/R/download_data_jkp.R), [문서](https://rdrr.io/cran/tidyfinance/man/download_data_jkp.html)
- [lukaskoerber/Replication-Factor-Timing (FT-17APR19-daily 사본)](https://github.com/lukaskoerber/Replication-Factor-Timing)
- [Factor Timing, NBER w26708](https://www.nber.org/papers/w26708)
- [Shrinking the Cross-Section, NBER w24070](https://nber.org/papers/w24070)
