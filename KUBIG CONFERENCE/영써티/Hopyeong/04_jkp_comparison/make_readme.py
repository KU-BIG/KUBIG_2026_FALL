"""README.md 를 만든다. 데이터 파일마다 SHA-256 을 계산해 적는다. 우리 capw 44 파일도 our_data/ 로 복사한다."""
import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
(HERE / "our_data").mkdir(exist_ok=True)
shutil.copy2(HERE.parent / "C_2종목영향_재구축" / "결과" / "korea_data_factor_capw_44.csv", HERE / "our_data")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def table(folder, pattern):
    rows = ["| 파일 | SHA-256 |", "|---|---|"]
    for p in sorted(folder.glob(pattern)):
        rows.append(f"| {p.relative_to(HERE).as_posix()} | `{sha(p)}` |")
    return "\n".join(rows)


text = f"""# task2_jkp_korea: JKP 한국 자료와 우리 팩터 대조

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

{table(HERE / "data_raw", "*")}

### JKP 설명 자료

{table(HERE / "docs", "Documentation.pdf")}
{chr(10).join(table(HERE / "docs", "factor_details.xlsx").splitlines()[2:])}
{chr(10).join(table(HERE / "docs", "doc.txt").splitlines()[2:])}

### 우리 자료

{table(HERE / "our_data", "*.csv")}

### 결과 표

{table(HERE, "*.csv")}
"""
(HERE / "README.md").write_text(text, encoding="utf-8")
print("README.md 저장")
