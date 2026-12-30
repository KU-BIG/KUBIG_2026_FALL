"""KRX 유가증권/코스닥 일별매매정보를 월말 영업일 기준으로 받아 data_raw/krx/ 에 저장한다.

- 키는 Factor Timing/.env 의 KRX_API_KEY 에서 읽는다. (코드와 출력에 키를 남기지 않는다)
- 이어받기: 이미 받은 파일은 건너뛴다.
- 월말이 휴장이면 하루씩 앞으로 가며 데이터가 있는 날을 찾는다 (최대 7일).
- 원자료 재배포 금지(KRX 약관)라서 data_raw/ 는 .gitignore 대상이다.
"""
import calendar
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data_raw" / "krx"
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "_collect.log", "a", encoding="utf-8")

START = (2015, 1)
END = (2026, 10)
ENDPOINTS = {"kospi": "stk_bydd_trd", "kosdaq": "ksq_bydd_trd"}
SLEEP = 0.7

env = dict(l.split("=", 1) for l in (BASE / ".env").read_text(encoding="utf-8-sig").splitlines() if "=" in l)
KEY = env["KRX_API_KEY"]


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
            if e.code in (401, 403):
                log(f"FATAL HTTP {e.code}: 인증/권한 문제. 중단")
                sys.exit(1)
            if e.code == 429:
                log("429 호출 한도 초과 가능성. 중단")
                sys.exit(1)
            time.sleep(3 * (attempt + 1))
        except Exception as e:
            time.sleep(3 * (attempt + 1))
    return None


def months():
    y, m = START
    while (y, m) <= END:
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


n_calls = n_skip = 0
for y, m in months():
    last = date(y, m, calendar.monthrange(y, m)[1])
    if last > date.today():
        continue
    for mkt, ep in ENDPOINTS.items():
        tag = f"{y}{m:02d}"
        if list(OUT.glob(f"{mkt}_{tag}_*.json")):
            n_skip += 1
            continue
        d = last
        saved = False
        for _ in range(8):
            if d.weekday() < 5:
                rows = call(ep, d.strftime("%Y%m%d"))
                n_calls += 1
                time.sleep(SLEEP)
                if rows:
                    (OUT / f"{mkt}_{tag}_{d.strftime('%Y%m%d')}.json").write_text(
                        json.dumps(rows, ensure_ascii=False), encoding="utf-8")
                    log(f"{mkt} {d} rows={len(rows)}")
                    saved = True
                    break
            d -= timedelta(days=1)
        if not saved:
            log(f"WARN {mkt} {tag}: 8일 안에 데이터 못 찾음")

log(f"완료: 호출 {n_calls}회, 건너뜀 {n_skip}건")
