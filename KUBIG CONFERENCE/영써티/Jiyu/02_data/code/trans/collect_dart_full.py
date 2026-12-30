"""DART 단일회사 전체 재무제표(fnlttSinglAcntAll)를 기업 x 사업연도별로 받아 data_raw/dart_full/ 에 저장한다.

- 목적: 매출총이익, 영업현금흐름, 감가상각, 지배기업 소유주지분 등 주요계정 API에 없는 계정 확보
  (팀장 CSV의 DART_FS 경로). 연간 사업보고서(11011)만 받는다.
- 대상: tidy/krx_dart_map.csv 의 DART 연결 기업 중, 해당 회계연도 말에 KRX에 상장되어 있던 (기업, FY2015~2025)
- 연결(CFS)을 먼저 시도하고, 데이터가 없으면(013) 별도(OFS)를 시도한다.
- 파일 하나 = 기업 하나 x 연도 하나: data_raw/dart_full/{FY}/{corp_code}.json.gz
  데이터가 없으면 status 013 표시만 저장해서 다시 묻지 않는다.
- 이어받기: 이미 있는 파일은 건너뛴다.
- 안전장치: 하루 호출 상한(기본 19,000, _quota.json), 한도 응답(020) 즉시 중단, 연속 실패 10번이면 중단(오프라인 대비).
- 키는 .env 에서 읽고 출력하지 않는다.
사용: python collect_dart_full.py [--limit N]   (N개 대상만 처리하고 멈춤. 시험용)
"""
import csv
import gzip
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data_raw" / "dart_full"
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "_collect.log", "a", encoding="utf-8")
QUOTA_FILE = OUT / "_quota.json"
YEARS = range(2015, 2026)
DAILY_CAP = 19000
SLEEP = 0.2
LIMIT = None
if "--limit" in sys.argv:
    LIMIT = int(sys.argv[sys.argv.index("--limit") + 1])

env = dict(l.split("=", 1) for l in (BASE / ".env").read_text(encoding="utf-8-sig").splitlines() if "=" in l)
KEY = env["DART_API_KEY"]


def log(msg):
    print(msg, flush=True)
    print(msg, file=LOG, flush=True)


quota = json.loads(QUOTA_FILE.read_text()) if QUOTA_FILE.exists() else {}
today = date.today().isoformat()
used_today = quota.get(today, 0)


def save_quota():
    quota[today] = used_today
    QUOTA_FILE.write_text(json.dumps(quota))


# ---------------------------------------------------------------- 대상 만들기
rows = [r for r in csv.DictReader(open(BASE / "데이터" / "tidy" / "krx_dart_map.csv", encoding="utf-8-sig"))
        if r["matched"] == "True" and r["corp_code"]]
targets = []
for fy in YEARS:
    for r in sorted(rows, key=lambda r: r["corp_code"]):
        # 회계연도 말(12월)에 상장되어 있었고, 다음 해 6월까지는 거래된 기업
        if r["last_month"] >= f"{fy}12" and r["first_month"] <= f"{fy + 1}06":
            targets.append((fy, r["corp_code"]))
todo = [(fy, c) for fy, c in targets if not (OUT / str(fy) / f"{c}.json.gz").exists()]
log(f"대상 {len(targets)}건, 남은 것 {len(todo)}건 | 오늘({today}) 사용 호출 {used_today}/{DAILY_CAP}")

consec_fail = 0


def call(corp, fy, fs_div):
    """상태코드와 응답. 네트워크 오류는 (None, None)"""
    global used_today, consec_fail
    q = urllib.parse.urlencode({"crtfc_key": KEY, "corp_code": corp, "bsns_year": str(fy),
                                "reprt_code": "11011", "fs_div": fs_div})
    url = "https://opendart.fss.or.kr/api/fnlttSinglAcntAll.json?" + q
    for attempt in range(3):
        try:
            r = json.loads(urllib.request.urlopen(url, timeout=60).read().decode("utf-8"))
            used_today += 1
            consec_fail = 0
            time.sleep(SLEEP)
            return r.get("status"), r
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 429):
                log(f"FATAL HTTP {e.code}: 중단")
                save_quota()
                sys.exit(1)
            time.sleep(3 * (attempt + 1))
        except Exception:
            time.sleep(3 * (attempt + 1))
    consec_fail += 1
    return None, None


def write(fy, corp, fs_div, status, lst):
    d = OUT / str(fy)
    d.mkdir(exist_ok=True)
    with gzip.open(d / f"{corp}.json.gz", "wt", encoding="utf-8") as f:
        json.dump({"corp_code": corp, "year": fy, "fs_div": fs_div, "status": status, "list": lst}, f, ensure_ascii=False)


done = got = nodata = 0
for fy, corp in todo:
    if LIMIT is not None and done >= LIMIT:
        break
    if used_today >= DAILY_CAP:
        log(f"오늘 호출 상한 {DAILY_CAP} 도달. 내일 이어서 실행하세요. (이번 실행에서 {done}건 처리)")
        save_quota()
        sys.exit(0)
    status, r = call(corp, fy, "CFS")
    if status is None:
        if consec_fail >= 10:
            log("연속 실패 10번. 인터넷 연결 확인 후 다시 실행하세요.")
            save_quota()
            sys.exit(1)
        continue
    if status in ("020", "021"):
        log(f"호출 한도 응답 {status}. 중단 (내일 이어받기). 이번 실행 {done}건")
        save_quota()
        sys.exit(0)
    if status == "000":
        write(fy, corp, "CFS", status, r.get("list", []))
        got += 1
    elif status == "013":
        status2, r2 = call(corp, fy, "OFS")
        if status2 is None:
            continue
        if status2 in ("020", "021"):
            log(f"호출 한도 응답 {status2}. 중단 (내일 이어받기). 이번 실행 {done}건")
            save_quota()
            sys.exit(0)
        if status2 == "000":
            write(fy, corp, "OFS", status2, r2.get("list", []))
            got += 1
        else:
            write(fy, corp, None, "013", [])
            nodata += 1
    else:
        log(f"WARN {fy} {corp}: status {status} {r.get('message') if r else ''}")
        continue
    done += 1
    if done % 500 == 0:
        save_quota()
        log(f"progress FY{fy} done={done} 데이터있음={got} 없음={nodata} 오늘호출={used_today}")

save_quota()
log(f"완료: {done}건 처리 (데이터 있음 {got}, 없음 {nodata}) | 오늘 호출 {used_today}")
