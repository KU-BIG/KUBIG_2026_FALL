"""DART 다중회사 주요계정(fnlttMultiAcnt)을 사업연도별로 받아 data_raw/dart_multi/ 에 저장한다.

- 대상: tidy/krx_dart_map.csv 에서 DART와 연결된 기업 (KRX 3,319개 중 약 3,167개)
- 100개 기업씩 묶어 호출한다. 연간 사업보고서(reprt_code=11011)만 받는다.
- 각 파일에 '요청한 기업 목록'을 같이 저장해, 응답에서 빠진 기업을 나중에 찾을 수 있다.
- 이어받기: 이미 받은 (연도, 묶음)은 건너뛴다. 한도(020)나 인증 오류가 나면 즉시 중단한다.
- 키는 .env 에서 읽고 출력하지 않는다.
"""
import csv
import gzip
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data_raw" / "dart_multi"
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "_collect.log", "a", encoding="utf-8")
YEARS = range(2015, 2026)
REPRT = "11011"          # 사업보고서(연간)
BATCH = 100
SLEEP = 0.4

env = dict(l.split("=", 1) for l in (BASE / ".env").read_text(encoding="utf-8-sig").splitlines() if "=" in l)
KEY = env["DART_API_KEY"]


def log(msg):
    print(msg, flush=True)
    print(msg, file=LOG, flush=True)


rows = list(csv.DictReader(open(BASE / "데이터" / "tidy" / "krx_dart_map.csv", encoding="utf-8-sig")))
corp_codes = sorted({r["corp_code"] for r in rows if r["matched"] == "True" and r["corp_code"]})
batches = [corp_codes[i:i + BATCH] for i in range(0, len(corp_codes), BATCH)]
log(f"대상 기업 {len(corp_codes)}개, 묶음 {len(batches)}개, 연도 {YEARS.start}~{YEARS.stop - 1}")


def call(codes, year):
    q = urllib.parse.urlencode({"crtfc_key": KEY, "corp_code": ",".join(codes),
                                "bsns_year": str(year), "reprt_code": REPRT})
    url = "https://opendart.fss.or.kr/api/fnlttMultiAcnt.json?" + q
    for attempt in range(3):
        try:
            return json.loads(urllib.request.urlopen(url, timeout=90).read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 429):
                log(f"FATAL HTTP {e.code}: 중단")
                sys.exit(1)
            time.sleep(3 * (attempt + 1))
        except Exception:
            time.sleep(3 * (attempt + 1))
    return None


n_calls = 0
for year in YEARS:
    for i, codes in enumerate(batches):
        f = OUT / f"{year}_{i:03d}.json.gz"
        if f.exists():
            continue
        r = call(codes, year)
        n_calls += 1
        time.sleep(SLEEP)
        if r is None:
            log(f"WARN {year} 묶음{i}: 호출 실패")
            continue
        status = r.get("status")
        if status in ("020", "021"):          # 호출 한도 초과 등
            log(f"FATAL status {status} {r.get('message')}: 중단 (내일 이어받기)")
            sys.exit(1)
        if status not in ("000", "013"):
            log(f"WARN {year} 묶음{i}: status {status} {r.get('message')}")
            continue
        with gzip.open(f, "wt", encoding="utf-8") as fh:
            json.dump({"year": year, "batch": i, "requested": codes, "status": status,
                       "list": r.get("list", [])}, fh, ensure_ascii=False)
        got = len({x["corp_code"] for x in r.get("list", [])})
        log(f"{year} 묶음{i:02d} 요청 {len(codes)} 응답기업 {got} 행 {len(r.get('list', []))}")

log(f"완료: 호출 {n_calls}회")
