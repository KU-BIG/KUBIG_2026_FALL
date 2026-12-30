# 아이디어 제안서: 한국 주식시장 팩터 국면 신호의 허위 국면 진단 — Near-Arbitrage 부재 조건을 이용한 검증

<aside>
💡

**한 줄 요약**: HKS(2020)의 anomaly 50개를 한국 시장에 직접 구축한 **45개 long-short anomaly**에 대해 anomaly별로 국면 신호(Shu & Mulvey 계열)를 독립 추정한다. 그중 **얼마가 허위 국면인지**를 Haddad·Kozak·Santosh(2020)의 near-arbitrage 부재 조건으로 진단하고, 실시간(OOS) 기준으로 검증한다.

</aside>

<aside>
📝

**v2 변경 사항 (2026-11-27)**: 분석 대상을 스타일 팩터 6개(DataGuide)에서 **직접 구축한 HKS anomaly 45개(DART·KRX)**로 바꿨다. 이에 따라 기간, 포트폴리오 구성, 국면 모형 입력, 위험 요소를 고쳤다. v1은 `논문/아이디어 제안서_v1_스타일6개 (백업).md`에 있다.

</aside>

---

## 1. 배경: 두 논문 요약

### Haddad, Kozak, Santosh (2020) — *Factor Timing*

- 최적 factor timing 포트폴리오는 SDF와 동치이다.
- 수십 개 anomaly를 하나씩 예측하면 과적합과 허위 예측력이 생긴다. 이를 막기 위해 두 가지를 가정한다.
    - 조건부 factor 모형: $b_t = C_t\,\delta_t$
    - near-arbitrage 부재: $E[SR_t^2]$에 상한이 있다.
- 이 가정에서 다음 분해가 성립한다.

$$
E[SR_t^2] = \sum_i \frac{E[PC_i]^2}{\lambda_i} + \sum_i \frac{R_i^2}{1-R_i^2}
$$

- 결론: 고유값 $\lambda_i$가 작은 PC가 예측 가능하면 비현실적인 Sharpe ratio가 나오므로, **예측력은 상위 PC 몇 개에만 있어야 한다.**
- 실증 결과: 50개 anomaly의 상위 5개 PC를 own book-to-market으로 예측해 OOS total $R^2$ 0.93%를 얻었다. 제약 없이 개별 anomaly를 예측하면 OOS $R^2$가 크게 음수였다.

### Shu & Mulvey (2024) — *Dynamic Factor Allocation Leveraging Regime-Switching Signals*

- 미국 long-only factor 지수 6개와 시장 지수의 일간 active return을 쓴다.
- **factor마다 따로** 2-state Sparse Jump Model(SJM)을 적합해 bull·bear 국면을 찾는다.

$$
\min_{\theta, s} \sum_{t} \tfrac12 \lVert x_t - \theta_{s_t} \rVert_2^2 + \lambda \sum_{t} \mathbf{1}\{s_{t-1} \neq s_t\}
$$

- 국면별 평균 active return을 Black-Litterman(BL) view로 넣어 long-only 포트폴리오를 구성한다.
- 실증 결과: 동일가중 벤치마크 대비 IR 0.4~0.5. 거래비용 5bp와 1일 실행 지연을 반영했다.

---

## 2. 문제의식

Shu & Mulvey는 factor 6개의 국면을 **각각 독립적으로** 추정한다. 이 방식을 HKS처럼 anomaly 수십 개로 넓히면, "anomaly 수만큼 독립적인 기대수익 변동 요인이 있다"고 암묵적으로 가정하게 된다. HKS의 논리에 따르면 이 가정은 틀렸을 가능성이 크다.

- anomaly들은 서로 강하게 상관되어 있어서, 실질적으로 독립적인 방향은 몇 개뿐이다.
- 고유값이 작은 방향에서 강한 국면 신호가 나온다면, 이는 비현실적인 Sharpe ratio를 뜻한다.
- 따라서 **anomaly별 국면 신호 중 작은 PC 방향에 실린 부분은 허위일 가능성이 높다.**

**한국 데이터의 예비 확인.** 44개 anomaly의 월별 long-short 수익률(2016-07~2026-10, 124개월, 표본 전체, 시장 조정 전)로 고유값 구조를 계산했다.

| | PC1 | PC1~5 | PC1~10 |
|---|---|---|---|
| 누적 분산 설명 비율 | 35% | 69% | 82% |

- 44개 방향 중 상위 5개가 분산의 약 70%를 차지한다. 즉 한국 anomaly도 저차원 구조를 갖는다.
- 반대로 나머지 39개 방향이 약 30%를 차지한다. anomaly별 국면 신호가 이 방향들에 얼마나 실리는지가 이 연구의 진단 대상이다.

이 연구는 국면 신호를 지배 성분과 잔여 성분으로 분해해서, 잔여 성분이 실제로 허위 국면인지를 실시간 성과로 검증한다.

**6개가 아니라 45개를 쓰는 이유.** factor가 6개면 고유값도 6개뿐이라 "작은 PC" 구간이 좁고 H3 검정의 검정력이 낮다. HKS 원 논문도 50개 anomaly로 논리를 전개했으므로, 45개 anomaly를 쓰면 HKS의 설정과 직접 대응한다.

---

## 3. 선행연구와 차별점

| 연구 | 내용 | 이 연구와의 차이 |
| --- | --- | --- |
| 「국면전환과 스타일 수익률변동: 주성분분석을 중심으로」(2017) | 스타일 지수 수익률에서 주성분을 추출하고 국면전환 모형으로 국면을 식별해 동적 스타일 배분 전략 구성 | PC를 **국면 식별 도구**로 사용. 이 연구는 PC를 **국면 신호의 진위 판별 기준**으로 사용 |
| 이준행·김류미, 국면전환모형을 활용한 동태적 스타일 배분전략 (가치주 vs 성장주) | KOSPI에 Hamilton 국면전환 모형을 적용해 2개 국면을 식별하고 스타일 배분 | 시장 단일 국면. 이 연구는 anomaly별 국면과 그 허위 성분을 다룸 |
| Park, Bae, Lee (2021), 선물연구 | OCIO 구조에서 한국 시장 스타일 배분·factor timing 전략의 유효성 검증 | 이 연구는 국면 신호의 진단 방법론에 초점 |
| Kim (2021), Pacific-Basin Finance Journal | 한국 long-only factor 투자 전략 종합 분석 | factor 구성 방식의 참고 문헌 |
| Kang, Kim, Kang (2019), APJFS | 한국 시장의 신규 factor 모형 비교 | 한국 anomaly 구축 방식의 참고 문헌 |
| Shu & Mulvey (2024), Bosancic et al. (2024) | factor별 jump model 국면 기반 배분 (미국, factor 6개) | 이 연구는 anomaly 45개로 넓혀 허위 신호를 진단하고 한국에 적용 |

**이 연구의 기여**

1. **허위 국면 진단 프레임워크**: HKS의 near-arbitrage 부재 조건을 국면 모형 검증에 처음 적용한다. 짧은 검색 범위에서는 선행 사례를 찾지 못했으므로 착수 전 재확인이 필요하다.
2. **한국판 HKS anomaly 데이터**: HKS 50개 중 45개 anomaly를 DART·KRX 공개 데이터로 원 정의에 맞춰 구축한다(10분위, 시총가중, 월별·일별).
3. **실시간 검증**: Markov 국면전환 모형과 SJM을 filtered 확률 기반 실시간 추론, 1일 지연, 거래비용 조건에서 비교한다.
4. **신호 비교**: 같은 포트폴리오 구성에서 regime 신호와 HKS valuation 신호를 비교한다.

---

## 4. 연구 질문

<aside>
❓

**RQ1.** 한국 anomaly별 국면 신호 중 지배 성분(상위 PC)에 실린 부분과 잔여 성분에 실린 부분은 OOS 성과가 다른가?

**RQ2.** 잔여 성분은 표본 내에서는 성과가 있지만 OOS에서 사라지는가? 즉 허위 국면인가?

**RQ3.** 잔여 성분을 제거하면 성과는 유지되면서 회전율이 줄어드는가?

**RQ4.** regime 신호와 valuation 신호 중 실시간 조건에서 더 견고한 것은 무엇인가?

</aside>

---

## 5. 제안 방법: 허위 국면 진단 프레임워크

### 5.1 국면 신호의 분해

anomaly $j = 1, \dots, N$($N = 44$)의 long-short 수익률 $F_{j,t} = r^{p10}_{j,t} - r^{p1}_{j,t}$를 HKS처럼 시장 beta를 제거하고 분산을 맞춘다. 학습 구간에서 이 수익률에 PCA를 적용해 고유벡터 행렬 $Q = [q_1, \dots, q_N]$과 고유값 $\lambda_1 \ge \dots \ge \lambda_N$을 얻는다.

anomaly별 국면 모형에서 나온 기대수익 view $v_t \in \mathbb{R}^N$를 지배 성분과 잔여 성분으로 나눈다.

$$
v_t = \underbrace{Q_k Q_k' v_t}_{\text{지배 성분 } v^{D}_t} + \underbrace{(I - Q_k Q_k')\, v_t}_{\text{잔여 성분 } v^{R}_t}
$$

여기서 $Q_k$는 상위 $k$개 고유벡터이다. 각 성분으로 timing 포트폴리오를 따로 만들어 성과를 비교한다(5.6절).

### 5.2 가설

- **H1 (허위 국면)**: 잔여 성분 전략의 OOS 정보비율은 0이다.

$$
H_0: \; IR\big(v^{R}\big) = 0
$$

- **H2 (지배 성분 충분성)**: 지배 성분 전략의 OOS 성과는 전체 view 전략과 같거나 더 좋다.

$$
H_0: \; IR\big(v^{D}\big) - IR\big(v\big) \le 0
$$

- **H3 (과적합 패턴)**: 표본 내 대비 OOS 성과 하락 폭은 작은 PC 성분일수록 크다.

### 5.3 예측력 진단

국면 신호가 PC $i$ 방향에 만드는 OOS 예측력 $R^2_i$를 계산하고, 이것이 Sharpe ratio에 기여하는 양을 고유값과 함께 보고한다.

$$
SR^2_{\text{timing}, i} = \frac{R_i^2}{1 - R_i^2}
$$

HKS 논리가 맞다면 $R_i^2$는 $\lambda_i$가 작아질수록 0에 가까워야 한다. 표본 내 $R_i^2$가 작은 PC에서 크게 나오다가 OOS에서 사라지면 허위 국면의 직접 증거가 된다. PC가 44개이므로 $(\lambda_i, R^2_i)$ 관계를 44개 점으로 그릴 수 있다.

### 5.4 국면 모형

| 모형 | 설명 |
| --- | --- |
| Markov 국면전환 (HMM) | 2-state Gaussian. 한국 선행연구와 비교하기 위해 사용 |
| Sparse Jump Model (SJM) | Shu & Mulvey와 동일한 설정. jump penalty $\lambda$와 특징 선택 $\kappa$는 시계열 CV로 선택 |

- 입력: anomaly별 **일별** long-short 수익률(약 2,500거래일)과 거기서 만든 특징 변수(6.3절). 일별 데이터가 있어서 국면 추정에 쓸 관측치가 월별보다 20배 많다.
- 출력: 매월 말 filtered 국면 확률로 계산한 다음 달 기대수익 $v_{j,t}$.
- 대안 구현 P: anomaly 대신 PC 수익률에 직접 SJM을 적합한다.

### 5.5 비교 신호: Valuation (HKS)

각 anomaly의 long·short 간 valuation spread $bm_{j,t} = \log BM^{p10}_{j,t} - \log BM^{p1}_{j,t}$로 PC별 기대수익을 예측한다.

$$
E_t[PC_{i,t+1}] = a_i + b_i\,(q_i' bm_t)
$$

$BM$은 구축한 데이터의 분위별 B/M(`bmc10`, 월별)을 쓴다. HKS와 같은 정의이다.

### 5.6 포트폴리오 구성

- **주 사양 (HKS 방식)**: PC 공간에서 mean-variance timing 포트폴리오를 만든다.

$$
w_t = \sum_{i} \frac{E_t[PC_{i,t+1}]}{\lambda_i}\, q_i
$$

  view를 $v$, $v^D$, $v^R$ 중 무엇으로 넣는지만 바꾼다. 전략 간 비교를 위해 사후 변동성을 연 10%로 맞춘다. 잔여 성분은 $1/\lambda_i$로 크게 증폭된다. 이 증폭이 바로 HKS가 지적하는 위험이므로, 그대로 보고한다.
- **보조 사양 (long-only 실행 가능 버전)**: 공매도가 금지되거나 제한된 기간이 있으므로 long 쪽(p10) 포트폴리오만 쓴다. 시총가중 시장 대비 active return에 BL과 tracking error 제약을 적용한다(Shu & Mulvey 방식).

---

## 6. 데이터: 한국판 HKS anomaly

### 6.1 구축한 anomaly 데이터

HKS(2020)의 anomaly 정의(Kozak, Nagel, Santosh의 `anom_doc`)를 따라 DART·KRX 공개 데이터로 직접 구축했다. 상세 구조는 `data/README.md`에 있다.

| 항목 | 내용 |
|---|---|
| anomaly 수 | HKS 50개 중 **45개**. 빠진 5개: debtiss, repurch(이진 정렬이라 별도 합의 필요), gltnoa(주석 파싱 필요), shortint(2016-06 이후만 존재), dur(정의 불명확) |
| 투자 대상 | KOSPI·KOSDAQ 보통주 전체. 스팩·투자회사·리츠 제외, BE > 0 |
| 포트폴리오 | 10분위, **분위 경계는 KOSPI 종목만으로 계산**(미국 NYSE 경계에 해당), 직전 월말 시총가중. long-short = p10 − p1 |
| 리밸런싱 | 연간 팩터는 매년 6월 말, 월간 팩터는 매월 말 |
| 공시 시차 | 사업보고서 최초 공시일 기준. 분기 재무는 공시월 말부터 사용 |
| 빈도 | 월별(수익률, B/M, 시총, 종목 수)과 일별(수익률, 시총, 종목 수). 일별은 같은 보유 종목을 그 달 매 거래일에 평가 |
| 기간 | 2014-07 ~ 2026-10. 시작 시점은 anomaly마다 다름 (아래) |

| 시작 | anomaly 수 | 비고 |
|---|---|---|
| 2014-07 | 20 | 가격·시장 기반과 연간 이익 계열 (size, value, mom, mom12, ep, sp, roaa, roea 등) |
| 2014-11 ~ 2016-06 | 10 | ivol, growth, lrrev, valuem, roa, roe, rome 등 |
| 2016-07 | 14 | prof, fscore, cfp, lev, noa, inv, accruals 등 전체 재무제표 기반 |
| 2018-12 | 1 | sue |

**주 표본**: sue를 뺀 44개 anomaly가 모두 있는 **2016-07 ~ 2026-10 (124개월, 약 2,500거래일)**.

### 6.2 벤치마크와 대형주 쏠림

시총가중 분위 포트폴리오에서는 삼성전자처럼 큰 종목 하나가 한 분위를 지배할 수 있다. 이러면 여러 anomaly에 같은 종목 효과가 섞여 PC1을 왜곡할 수 있다.

- 주 사양: 구축한 시총가중 분위 그대로 사용
- 보조 사양: 종목당 비중 상한(예: 10%)을 두고 분위를 다시 만들어 PC1 loading을 비교한다. 종목 단위 패널(`data/03_panel/`)이 있으므로 빌드 스크립트에 상한만 추가하면 된다.

### 6.3 국면 모형 특징 변수

| 구분 | 특징 변수 | 상태 |
| --- | --- | --- |
| 자기 추세 (Shu & Mulvey와 동일) | anomaly별 일별 long-short 수익률로 만든 8·21·63일 수익률, RSI, %K, MACD, 하방편차 | 원자료 있음, 계산 필요 |
| 한국 금리·경기 | 기준금리, 콜금리, 국고채 10Y−1Y 기간 스프레드, 경기선행지수 순환변동치, 산업생산, 물가 | **수집 완료** (ECOS) |
| 한국 시장 환경 | VKOSPI, 원/달러 환율 21일 변화, 외국인 순매수 21일 누적 | 수집 필요 |
| 해외 | 전일 S&P 500 수익률, 미국 10Y 금리 변화 | 수집 필요 |

국고채 3년물은 수집하지 않았으므로 기간 스프레드는 10Y−1Y로 정의한다.

### 6.4 공매도 제약

주 사양(5.6절)은 long-short 포트폴리오이므로 한국의 공매도 금지 기간(2020-03~2021-05 전면 금지, 2023-11~2025-03 전면 금지)에는 실행할 수 없는 "논문상 포트폴리오"이다. 이 점은 HKS와 같다. 그래서 진단(H1~H3)은 주 사양으로 하고, 실행 가능성은 long-only 보조 사양으로 따로 보고한다.

---

## 7. 실험 설계

### 7.1 비교 전략

| 전략 | 신호 | 역할 |
| --- | --- | --- |
| M0 | 없음 (anomaly 동일가중 또는 학습구간 평균수익 기반 정적 포트폴리오) | 벤치마크 |
| M1-HMM | anomaly별 HMM 국면 view $v$ | 한국 선행연구 방식 |
| M1-SJM | anomaly별 SJM 국면 view $v$ | Shu & Mulvey 방식을 45개로 확장 |
| D | 지배 성분 $v^{D} = Q_kQ_k'v$ | H2 검정 |
| R | 잔여 성분 $v^{R} = (I-Q_kQ_k')v$ | **H1 검정 (허위 국면)** |
| P | PC별로 직접 SJM 적합 | D의 대안 구현 |
| V | HKS valuation 신호 | 신호 비교 |

### 7.2 사양

| 항목 | 설정 |
| --- | --- |
| 기간 | 주 표본 2016-07 ~ 2026-10 (44개). OOS는 **2019-07부터** (학습창 최소 36개월, 이후 확장창) |
| 강건성 표본 | ① 2014-07 시작 20개 anomaly, 학습창 60개월, OOS 2019-07~ ② sue 포함 45개, 2018-12~ ③ 학습창 최소 60개월(OOS 2021-07~) |
| PCA | 학습창마다 재추정. 공분산은 학습창의 **일별** 수익률로 추정(관측치 확보). $k \in \{1, 3, 5, 10\}$ 민감도 분석. 직전 창 loading과의 내적으로 부호 정렬 |
| 국면 모형 | 2-state, 매월 재적합, 하이퍼파라미터는 시계열 CV |
| 리밸런싱 | 매월 말 (regime 신호와 월별 valuation 신호를 같은 빈도로 비교하기 위해). Shu & Mulvey식 일별 리밸런싱은 강건성 분석 |
| 실행 | 1일 지연 (t일 말 추론 → t+2일 적용) |
| 거래비용 | 편도 5bp 기본. 한국 증권거래세를 반영한 시나리오 별도 |

---

## 8. 평가 지표

- **포트폴리오 성과**: M0 대비 IR, Sharpe ratio, MDD, 회전율
- **국면 품질**: 연간 국면 전환 횟수, 실시간 국면과 사후 국면의 일치율

$$
\text{일치율} = \frac{1}{T}\sum_t \mathbf{1}\{\hat s_{t|t} = \hat s_{t|T}\}
$$

- **허위 국면 진단**: PC별 표본 내·OOS $R^2_i$와 그 차이, 고유값 $\lambda_i$와의 관계 (44개 점)
- **통계적 검정**: H1~H3에 대해 stationary bootstrap 신뢰구간
- **다중검정 보정**: 하이퍼파라미터와 $k$ 선택에 대해 Deflated Sharpe Ratio 또는 White's Reality Check

---

## 9. 예상 결과와 해석

| 결과 | 해석 |
| --- | --- |
| $IR(v^R) \approx 0$, $IR(v^D) \ge IR(v)$ | **주 결론**: anomaly별 국면의 잔여 성분은 허위 국면이며, 제거하면 성과는 유지되고 회전율은 줄어든다 |
| 작은 PC에서 표본 내 $R^2$는 크고 OOS $R^2$는 사라짐 | 허위 국면의 직접 증거 |
| $IR(v^R) > 0$ (유의) | 한국 anomaly 국면은 고유 성분에도 정보가 있다 (그 자체로 의미 있는 반대 결과) |
| SJM > HMM | jump penalty가 허위 전환을 줄인다 |
| V가 실시간 조건에서 더 견고 | 관측 가능한 신호의 장점 |

결과가 어느 방향으로 나와도 "국면 신호의 진위를 판별하는 기준"이라는 기여는 남는다.

---

## 10. 투고 전략

| 구분 | 후보 | 비고 |
| --- | --- | --- |
| 국내 1순위 | 선물연구 (Journal of Derivatives and Quantitative Studies) | 한국 스타일 배분·factor timing 연구 게재 사례 있음 |
| 국내·아시아 | Asia-Pacific Journal of Financial Studies, 금융공학연구 | 한국 factor 연구 게재 사례 있음 |
| 해외 현실적 | The Journal of Financial Data Science, Finance Research Letters, Journal of Asset Management | JFDS는 jump model 기반 factor 배분 연구 게재처 |
| 해외 도전 | Pacific-Basin Finance Journal, Journal of Portfolio Management | 해외 투고 시 미국 표본 재현을 추가하는 것을 권장 |

**미국 표본**: HKS 원 데이터(55개 시계열, 월별 1963-07~2018-06)를 이미 갖고 있다(`data/reference/us_ft_monthly/`). 그래서 같은 진단을 미국에 먼저 적용하고 한국을 2차 시장으로 두는 구조를 바로 시도할 수 있다. 다만 이 데이터는 월별뿐이라, 미국에서 국면 모형을 일별로 추정하려면 일별 anomaly 수익률을 따로 구해야 한다.

---

## 11. 위험 요소와 대응

| 위험 | 대응 |
| --- | --- |
| **표본 기간이 짧음** (주 표본 약 10년, OOS 약 7년) | 국면 추정과 공분산 추정에 일별 데이터 사용, bootstrap 신뢰구간, 하위 기간별 결과 분리, 미국 표본으로 보완 |
| **N/T 비율이 큼** (44개 anomaly, 학습창 36~120개월) → 고유벡터 추정이 불안정 | 공분산은 일별로 추정, 공분산 shrinkage(Ledoit-Wolf), loading 안정성 보고 |
| PC loading이 학습창마다 회전·부호 반전 | 직전 창 loading과의 내적으로 부호 정렬, 부분공간 각도(principal angle)로 안정성 보고 |
| 2014~2015 재무값의 생존편향 (FY2013/14는 FY2015 보고서 전기 열에서 가져옴) | 주 표본을 2016-07부터 시작. 2014-07 표본은 강건성 분석에만 사용 |
| 일부 anomaly의 빈 분위 (fscore: 점수가 정수라 동점, indmom: 2018-10 한 칸) | fscore는 분위를 합쳐 상·하위 포트폴리오로 쓰거나 제외. 결측 처리 규칙을 사전에 고정 |
| 일부 anomaly의 부호가 미국과 다름 (prof, strev, indrrev, betaarb 등) | 정렬 방향은 원 정의대로 두고 한국 결과로 보고. PCA는 부호에 영향받지 않음 |
| 2017년 선행연구와 기여가 겹칠 수 있음 | 원문을 정독해 표본, 모형, OOS 검증 여부를 확인하고 차별점을 명확히 서술 |
| 하이퍼파라미터 과적합 | 시계열 CV 절차 고정, 다중검정 보정 |

---

## 12. 확인이 필요한 사항

- [x] ~~DataGuide 일간 데이터 접근 가능 여부~~ → DART·KRX로 직접 구축 완료 (45개, 월별·일별)
- [x] ~~유니버스 범위 확정~~ → KOSPI·KOSDAQ 보통주 전체, KOSPI 분위 경계
- [ ] 2017년 선행연구 원문 정독 (표본 기간, 국면 모형, OOS 검증 여부)
- [ ] Bosancic et al. (2024, JFDS) 원문 확인 (허위 신호 문제를 다뤘는지)
- [ ] SSRN·arXiv에서 "spurious regime", "no-near-arbitrage regime" 관련 선행연구 재검색
- [ ] SJM 구현 패키지(`jumpmodels`) 사용 가능 여부
- [ ] 특징 변수 추가 수집: VKOSPI, 원/달러 환율, 외국인 순매수, S&P 500, 미국 10Y
- [ ] debtiss, repurch 추가 구축 여부 팀 합의 (추가하면 47개)
- [ ] HKS식 시장 beta 제거·분산 표준화 방식 확정
- [ ] 한국 증권거래세·수수료 현행 수치 확인
- [ ] 지도교수님과 공동저자·투고처 상의

---

## 참고문헌

- Haddad, V., Kozak, S., & Santosh, S. (2020). *Factor Timing*. NBER Working Paper 26708. [링크](http://www.nber.org/papers/w26708)
- Shu, Y., & Mulvey, J. M. (2024). *Dynamic Factor Allocation Leveraging Regime-Switching Signals*. arXiv:2410.14841. [링크](https://arxiv.org/abs/2410.14841)
- Bosancic, T., Nie, Y., & Mulvey, J. (2024). Regime-aware factor allocation with optimal feature selection. *The Journal of Financial Data Science*, 6(3), 10–37.
- Shu, Y., Yu, C., & Mulvey, J. M. (2024). *Regime-Aware Asset Allocation: A Statistical Jump Model Approach*. arXiv:2402.05272. [링크](https://arxiv.org/abs/2402.05272)
- 「국면전환과 스타일 수익률변동: 주성분분석을 중심으로」 (2017). [링크](https://koreascience.kr/article/JAKO201734574215983.page)
- 이준행, 김류미. 「국면전환모형을 활용한 동태적 스타일 배분전략의 유용성: 가치주 vs 성장주」. [링크](https://m.earticle.net/Article/A307357)
- Park, J., Bae, J., & Lee, C. (2021). On the investigation of investment style allocation under the OCIO structure: Evidence from the Korean stock market. *Journal of Derivatives and Quantitative Studies: 선물연구*, 29(2). [링크](https://www.emerald.com/insight/content/doi/10.1108/JDQS-01-2021-0001/full/html)
- Kim, S. (2021). Enhanced factor investing in the Korean stock market. *Pacific-Basin Finance Journal*, 67. [링크](https://ideas.repec.org/a/eee/pacfin/v67y2021ics0927538x21000652.html)
- Kang, H., Kim, W., & Kang, J. (2019). A comparison of new factor models in the Korean stock market. *Asia-Pacific Journal of Financial Studies*. [링크](http://doi.org/10.1111/ajfs.12274)
