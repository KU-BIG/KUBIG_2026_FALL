"""KRX 유가증권/코스닥 종목기본정보(LIST_DD, 상장일)를 받아 tidy/krx_listdate.csv 로 만든다. age 팩터용.

- 기본정보는 기준일(basDd)에 상장돼 있던 종목만 준다. 그래서 2009~2026년 매년 6월 말, 12월 말 기준일로 받아 합쳐
  그 사이 상장폐지된 종목도 채운다. 휴장이면 하루씩 앞으로 가며 데이터가 있는 날을 찾는다(최대 7일).
- 이전상장(코스닥 -> 유가증권)은 시장마다 상장일이 다를 수 있어 종목별 가장 이른 상장일(최초 상장)을 쓴다.
- 원자료는 data_raw/krx_base/ 에 기준일별 json 으로 저장하고, 있으면 건너뛴다(이어받기).
- 키는 .env 에서 읽고 출력하지 않는다. 401/403/429 면 즉시 중단한다.
출력 열: stock_code, list_dd(최초 상장일), list_dd_last(가장 늦은 값, 다르면 이전상장/재상장 의심), n_snap, market_last
"""
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data_raw" / "krx_base"
RAW.mkdir(parents=True, exist_ok=True)
env = dict(l.split("=", 1) for l in (BASE / ".env").read_text(encoding="utf-8-sig").splitlines() if "=" in l)
KEY = env["KRX_API_KEY"]
ENDPOINTS = {"kospi": "stk_isu_base_info", "kosdaq": "ksq_isu_base_info"}


def call(ep, d):
    req = urllib.request.Request(f"https://data-dbg.krx.co.kr/svc/apis/sto/{ep}?basDd={d}", headers={"AUTH_KEY": KEY})
    for attempt in range(3):
        try:
            rows = json.loads(urllib.request.urlopen(req, timeout=60).read().decode("utf-8")).get("OutBlock_1", [])
            time.sleep(0.5)
            return rows
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 429):
                sys.exit(f"FATAL HTTP {e.code} ({ep}): 중단")
            time.sleep(3 * (attempt + 1))
        except Exception:
            time.sleep(3 * (attempt + 1))
    sys.exit(f"{ep} {d}: 3번 실패. 인터넷 연결 확인 후 다시 실행")


today = date.today()
anchors = [date(y, m, 30 if m == 6 else 31) for y in range(2009, today.year + 1) for m in (6, 12)]
anchors = [a for a in anchors if a < today] + [today - timedelta(days=1)]
recs = []
for mkt, ep in ENDPOINTS.items():
    for a in anchors:
        f = RAW / f"{mkt}_{a:%Y%m%d}.json"
        if not f.exists():
            for back in range(8):   # 휴장일이면 앞으로
                d = a - timedelta(days=back)
                rows = call(ep, f"{d:%Y%m%d}")
                if rows:
                    break
            f.write_text(json.dumps({"basDd": f"{d:%Y%m%d}", "rows": rows}, ensure_ascii=False), encoding="utf-8")
        j = json.loads(f.read_text(encoding="utf-8"))
        print(mkt, j["basDd"], len(j["rows"]))
        recs += [(r["ISU_SRT_CD"], r["LIST_DD"], j["basDd"], mkt, r.get("KIND_STKCERT_TP_NM", "")) for r in j["rows"]]

df = pd.DataFrame(recs, columns=["stock_code", "list_dd", "bas_dd", "market", "kind"])
assert df.list_dd.str.fullmatch(r"\d{8}").all(), "상장일 형식이 YYYYMMDD 가 아니다"
out = df.sort_values("bas_dd").groupby("stock_code").agg(
    list_dd=("list_dd", "min"), list_dd_last=("list_dd", "max"), n_snap=("bas_dd", "nunique"),
    market_last=("market", "last")).reset_index()
out.to_csv(BASE / "데이터" / "tidy" / "krx_listdate.csv", index=False, encoding="utf-8-sig")
print("저장 tidy/krx_listdate.csv", len(out), "종목 | 상장일이 기준일마다 다른 종목", int((out.list_dd != out.list_dd_last).sum()))
