# 02. 팩터 구성과 미국 자료 확보

> 이 폴더에는 코드, 문서, 작은 표만 있다. 원자료(KRX·DART·ECOS)와 팩터 파일은 이용 조건과 용량 때문에 올리지 않았다.

## 한국 팩터 구성 (`code/`)

DART 재무제표, KRX 시세, ECOS 금리를 모아 HKS(2020) 정의를 따르는 이상현상 10분위 포트폴리오를 만든다. p10이 long 쪽이고 롱숏은 `p10 − p1`이다.

```
수집 (collect_*.py)  →  정제 (make_tidy_*.py)  →  팩터 (build_korea_ft_data.py)  →  long 파일 (make_factor_long.py)
```

| 파일 | 내용 |
|:---|:---|
| `trans/collect_dart_*.py` | DART 재무제표(연간·분기·주요계정), 기업개황, 공시 접수일 |
| `trans/collect_krx_*.py` | KRX 일별·월말 시세, 상장일 |
| `trans/collect_ecos_*.py` | ECOS 소비자물가, 국고채 10년, 산업생산·경기종합지수 |
| `trans/make_tidy_accounts.py`, `make_tidy_quarterly.py` | 기업 단위 재무 테이블 정리 |
| `trans/build_korea_ft_data.py` | 10분위 포트폴리오 빌더. `WEIGHT=base\|ex2\|capw\|capshare`, `ONLY=팩터,...` |
| `trans/make_factor_long.py` | 조호평 39개 + 신지유 5개(age, roa, roe, rome, valuem) → 44개 long 파일 |
| `qa_korea.py`, `qa_sign_check.py` | 팩터 포트폴리오 검수, 부호가 반대인 팩터 진단(EW/VW 롱숏 비교) |
| `dart_collect.py` | OpenDART 초기 수집(회사코드, 주요계정, 전체 재무제표) |
| `.env.example` | API 키 이름(DART, KRX, ECOS). `.env`로 복사해서 채운다 |

```bash
WEIGHT=capw ONLY=age,roa,roe,rome,valuem python3 code/trans/build_korea_ft_data.py
python3 code/trans/make_factor_long.py
```

가중 방식은 `base`(시총가중), `ex2`(삼성전자·SK하이닉스 제외), `capw`(종목 시총을 코스피 80분위로 상한, 본 연구의 주 가중), `capshare`(분위 안 비중 상한 max(10%, 1/n))이다.
자료 정정(v4)과 정정공시 이전 값 팩터는 [`Hopyeong/02_data`](../../Hopyeong/02_data/)에 있다.

## 문서 (`docs/`)

| 파일 | 내용 |
|:---|:---|
| [data_README.md](docs/data_README.md) | 데이터 폴더 구조, 파일 형식, 팩터 45개와 시작 시점 |
| [data_audit_and_todo.md](docs/data_audit_and_todo.md) | 자료 검수 기록과 남은 작업 |
| [07_us_data_availability.md](docs/07_us_data_availability.md) | 미국 자료(JKP, HKS, KNS) 확보 가능성 조사 |

## 미국 자료 (`us_data/`)

형식 확인과 원본 대조만 했다. 성과·분석 통계는 이 단계에서 계산하지 않았다(확증 표본 보호).

- **HKS(2020)**: 월별 원본과 일별 공개 사본(커밋 고정). 일별을 월로 복리 합산해 월별과 대조한 결과 상관 0.9937~0.99996(중앙값 0.99984), 논문 50개는 최솟값 0.9997. → `tables/hks_daily_vs_monthly.csv`, `tables/hks_anomaly_map.csv`
- 월별 폴더의 `n10_` 파일 55개는 실제로는 일별 자료다(일별 사본과 바이트 단위로 같음).
- **JKP usa vw_cap 일별**: 팩터 153개 + mkt, 3,149,846행, 한국 long 파일과 같은 형식으로 변환. 원본과 대조해 ret 최대 차이 3e-23, 종목 수 차이 0. → `tables/jkp_coverage.csv`
- 원자료 출처 주소, 파일 395개의 SHA-256, 대조 절차는 [us_data/README.md](us_data/README.md)에 있다. 원자료는 받아서 `us_data/hks/`, `us_data/jkp/`에 두고 `python3 us_data/scripts/build_us_data.py`로 다시 만든다.
