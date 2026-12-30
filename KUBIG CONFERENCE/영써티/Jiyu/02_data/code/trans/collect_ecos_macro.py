"""ECOS 에서 소비자물가지수(월별)와 국고채 10년(일별)을 받아 korea_data/ 에 저장한다.
- inflation.csv : date(월 첫날), inflation(전년 동월 대비 %)  (미국 data/inflation.csv 와 같은 모양)
- ECOS-KTB10.csv: date, KTB10 (% 연, 일별, 최신 날짜가 위)  (미국 ust_rates10.csv 에 해당)
키는 URL 경로에 들어가므로 출력하지 않는다.
"""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent.parent
env = dict(l.split("=", 1) for l in (BASE / ".env").read_text(encoding="utf-8-sig").splitlines() if "=" in l)
K = env["ECOS_API_KEY"]


def get(path, n=1000):
    j = json.loads(urllib.request.urlopen(f"https://ecos.bok.or.kr/api/StatisticSearch/{K}/json/kr/1/{n}/{path}", timeout=60).read().decode("utf-8"))
    return j["StatisticSearch"]["row"]


cpi = pd.DataFrame(get("901Y009/M/200901/202610/0"))[["TIME", "DATA_VALUE"]]
cpi["date"] = pd.to_datetime(cpi["TIME"], format="%Y%m")
cpi = cpi.set_index("date")["DATA_VALUE"].astype(float).sort_index()
yoy = (cpi / cpi.shift(12) - 1) * 100
inf = yoy.dropna().rename("inflation").reset_index()
inf.to_csv(BASE / "데이터" / "korea_data" / "inflation.csv", index=False, encoding="utf-8")
print("inflation", len(inf), inf["date"].min().date(), inf["date"].max().date(), "| 평균 %.2f%% 최소 %.2f 최대 %.2f" % (inf.inflation.mean(), inf.inflation.min(), inf.inflation.max()))

rows = get("817Y002/D/20130102/20261110/010210000", 5000)
k10 = pd.DataFrame(rows)[["TIME", "DATA_VALUE"]]
k10["date"] = pd.to_datetime(k10["TIME"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
k10 = k10.assign(KTB10=k10["DATA_VALUE"].astype(float))[["date", "KTB10"]].sort_values("date", ascending=False)
k10.to_csv(BASE / "데이터" / "korea_data" / "ECOS-KTB10.csv", index=False, encoding="utf-8")
print("KTB10", len(k10), k10["date"].min(), k10["date"].max())

# 콜금리(1일, 전체거래)와 한국은행 기준금리 (일별, 연%)
for fn, col, path in (("ECOS-CALL.csv", "CALL1D", "817Y002/D/20130102/20261110/010101000"),
                      ("ECOS-BASE.csv", "BASE", "722Y001/D/20130102/20261110/0101000")):
    rows = get(path, 6000)
    x = pd.DataFrame(rows)[["TIME", "DATA_VALUE"]]
    x["date"] = pd.to_datetime(x["TIME"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    x = x.assign(**{col: x["DATA_VALUE"].astype(float)})[["date", col]].sort_values("date", ascending=False)
    x.to_csv(BASE / "데이터" / "korea_data" / fn, index=False, encoding="utf-8")
    print(fn, len(x), x["date"].min(), x["date"].max(), "| 값 범위", x[col].min(), x[col].max())
