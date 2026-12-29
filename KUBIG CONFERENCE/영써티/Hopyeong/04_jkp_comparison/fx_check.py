"""1997~98년 JKP 한국 시장 일간 수익률에 환율이 섞였는지 확인한다.
JKP 일간 시장수익률(ret)은 달러 기준이다. ECOS 원/미국달러 매매기준율(731Y001)로 원화 기준 수익률을 역산해 비교한다.
- local_same: 같은 날 환율 변화를 반영, local_next: 다음 거래일 환율 변화를 반영
  (매매기준율은 전 거래일 거래 평균이라 하루 늦게 반영될 수 있다고 보고 둘 다 계산했다)
결과: fx_check_1997_98.csv (1997-06~1998-12). ECOS 키는 ../.env 의 ECOS_API_KEY, 출력하지 않는다.
"""
import json
import urllib.request
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
env = dict(l.split("=", 1) for l in (HERE.parent / ".env").read_text(encoding="utf-8-sig").splitlines() if "=" in l)
K = env["ECOS_API_KEY"].strip()
rows = json.loads(urllib.request.urlopen(
    f"https://ecos.bok.or.kr/api/StatisticSearch/{K}/json/kr/1/100000/731Y001/D/19960101/19991231/0000001", timeout=90).read().decode("utf-8"))["StatisticSearch"]["row"]
fx = pd.DataFrame(rows)
fx = fx.set_index(pd.to_datetime(fx["TIME"].astype(str)))["DATA_VALUE"].astype(float).sort_index()
jkp = pd.read_csv(HERE / "data_raw" / "[kor]_[mkt]_[daily]_[vw_cap].csv", parse_dates=["date"]).set_index("date")["ret"]
j = pd.concat([jkp.rename("jkp_usd_ret"), fx.rename("usd_krw")], axis=1, join="inner").loc["1996":"1999"]
j["fx_chg_same"] = j["usd_krw"].pct_change()
j["fx_chg_next"] = j["fx_chg_same"].shift(-1)
j["local_same"] = (1 + j["jkp_usd_ret"]) * (1 + j["fx_chg_same"]) - 1
j["local_next"] = (1 + j["jkp_usd_ret"]) * (1 + j["fx_chg_next"]) - 1
s = j.loc["1997-06":"1998-12"]
print("상관(달러수익, 다음날 환율변화)", round(s["jkp_usd_ret"].corr(s["fx_chg_next"]), 3), "같은날", round(s["jkp_usd_ret"].corr(s["fx_chg_same"]), 3))
for c in ("jkp_usd_ret", "local_same", "local_next"):
    print(c, "표준편차", round(s[c].std(), 4), "12% 초과 일수", int((s[c].abs() > 0.12).sum()), "15% 초과", int((s[c].abs() > 0.15).sum()))
s.round(6).to_csv(HERE / "fx_check_1997_98.csv", encoding="utf-8-sig")
