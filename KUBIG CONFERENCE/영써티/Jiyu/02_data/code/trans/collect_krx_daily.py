"""KRX 코스피/코스닥 일별매매정보를 모든 영업일에 대해 받아 data_raw/krx_daily/ 에 gzip JSON으로 저장한다.

- 목적: FLUC_RT(분할 반영 등락률)를 한 달치 곱해 월 수익률을 만들기 위함.
- 평일마다 코스피를 먼저 호출한다. 응답이 비면 휴장일로 보고 코스닥 호출을 생략한다.
- 이어받기: 이미 받은 날짜와 확인된 휴장일(_holidays.txt)은 건너뛴다.
- 키는 .env 에서 읽고 출력하지 않는다. 401/403/429가 나면 즉시 중단한다.
- 원자료 재배포 금지(KRX 약관)라서 data_raw/ 는 .gitignore 대상이다.
"""
import gzip
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data_raw" / "krx_daily"
OUT.mkdir(parents=True, exist_ok=True)
HOL = OUT / "_holidays.txt"
LOG = open(OUT / "_collect.log", "a", encoding="utf-8")

START = date(2010, 7, 1)   # 14년 확장(2012-07 시작)에 필요한 ME(2011-12)와 모멘텀 과거 12개월 때문에 2010-07부터. (이전 단계: 2013-07부터)
END = date(2026, 10, 31)
ENDPOINTS = {"kospi": "stk_bydd_trd", "kosdaq": "ksq_bydd_trd"}
SLEEP = 0.6
KEEP = ["BAS_DD", "ISU_CD", "ISU_NM", "MKT_NM", "SECT_TP_NM", "TDD_CLSPRC", "CMPPREVDD_PRC",
        "FLUC_RT", "ACC_TRDVOL", "ACC_TRDVAL", "MKTCAP", "LIST_SHRS"]

env = dict(l.split("=", 1) for l in (BASE / ".env").read_text(encoding="utf-8-sig").splitlines() if "=" in l)
KEY = env["KRX_API_KEY"]
holidays = set(HOL.read_text().split()) if HOL.exists() else set()


def log(msg):
    print(msg, flush=True)
    print(msg, file=LOG, flush=True)


def call(endpoint, bas_dd):
    url = f"https://data-dbg.krx.co.kr/svc/apis/sto/{endpoint}?" + urllib.parse.urlencode({"basDd": bas_dd})
    req = urllib.request.Request(url, headers={"AUTH_KEY": KEY})
    for attempt in range(3):
        try:
            body = urllib.request.urlopen(req, timeout=40).read().decode("utf-8")
            return json.loads(body).get("OutBlock_1", [])
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 429):
                log(f"FATAL HTTP {e.code}: 중단")
                sys.exit(1)
            time.sleep(3 * (attempt + 1))
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


def save(mkt, ds, rows):
    slim = [{k: r.get(k) for k in KEEP} for r in rows]
    with gzip.open(OUT / f"{mkt}_{ds}.json.gz", "wt", encoding="utf-8") as f:
        json.dump(slim, f, ensure_ascii=False)


n_calls = 0
d = START
while d <= END:
    if d > date.today():
        break
    if d.weekday() < 5:
        ds = d.strftime("%Y%m%d")
        if ds not in holidays:
            for mkt, ep in ENDPOINTS.items():
                if (OUT / f"{mkt}_{ds}.json.gz").exists():
                    continue
                rows = call(ep, ds)
                n_calls += 1
                time.sleep(SLEEP)
                if rows is None:
                    log(f"WARN {mkt} {ds}: 호출 실패")
                    continue
                if not rows:
                    if mkt == "kospi":
                        holidays.add(ds)
                        HOL.write_text("\n".join(sorted(holidays)))
                        break
                    log(f"WARN {mkt} {ds}: 코스닥만 비어 있음")
                    continue
                save(mkt, ds, rows)
            if n_calls and n_calls % 200 == 0:
                log(f"progress {ds} calls={n_calls}")
    d += timedelta(days=1)

log(f"완료: 호출 {n_calls}회, 휴장일 {len(holidays)}일")
