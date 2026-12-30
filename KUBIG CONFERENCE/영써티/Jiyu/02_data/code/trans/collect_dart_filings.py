"""DART 공시검색(list.json)에서 기업별 사업보고서 접수 내역(정정 포함)을 받아 tidy/filings_annual.csv 로 저장한다.
- 정확한 공시일(point-in-time) 확보용. 지금까지는 회계연도 말 + 3개월로 근사했다.
- 대상: tidy/krx_dart_map.csv 의 DART 연결 기업 전체. 기업당 1회 호출(2014-01-01 ~ 오늘, 사업보고서 A001, page_count=100).
- 정정공시 여부: report_nm 에 '정정'이 들어가면 정정. 첫 접수일 = 같은 사업연도의 가장 이른 rcept_dt.
- 이어받기 지원(data_raw/dart_filings/{corp}.json). 키는 출력하지 않는다.
"""
import csv
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data_raw" / "dart_filings"
OUT.mkdir(parents=True, exist_ok=True)
env = dict(l.split("=", 1) for l in (BASE / ".env").read_text(encoding="utf-8-sig").splitlines() if "=" in l)
KEY = env["DART_API_KEY"]
corps = sorted({r["corp_code"] for r in csv.DictReader(open(BASE / "데이터" / "tidy" / "krx_dart_map.csv", encoding="utf-8-sig"))
                if r["matched"] == "True" and r["corp_code"]})
todo = [c for c in corps if not (OUT / f"{c}.json").exists()]
print(f"대상 {len(corps)}개, 남은 것 {len(todo)}개", flush=True)
today = date.today().strftime("%Y%m%d")
fail = 0
for i, c in enumerate(todo):
    q = {"crtfc_key": KEY, "corp_code": c, "bgn_de": "20140101", "end_de": today, "pblntf_detail_ty": "A001",
         "last_reprt_at": "N", "page_count": "100", "page_no": "1"}
    url = "https://opendart.fss.or.kr/api/list.json?" + urllib.parse.urlencode(q)
    try:
        r = json.loads(urllib.request.urlopen(url, timeout=60).read().decode("utf-8"))
        fail = 0
    except Exception:
        fail += 1
        if fail >= 10:
            print("연속 실패 10번. 중단"); sys.exit(1)
        time.sleep(3)
        continue
    if r.get("status") in ("020", "021"):
        print("호출 한도. 중단"); sys.exit(0)
    if r.get("status") not in ("000", "013"):
        print("WARN", c, r.get("status"), r.get("message")); continue
    lst = [{k: x.get(k) for k in ("rcept_no", "rcept_dt", "report_nm", "flr_nm")} for x in r.get("list", [])]
    (OUT / f"{c}.json").write_text(json.dumps({"corp_code": c, "status": r["status"], "total_page": r.get("total_page"), "list": lst}, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.2)
    if (i + 1) % 500 == 0:
        print("처리", i + 1, flush=True)

rows = []
for f in sorted(OUT.glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    for x in d["list"]:
        m = re.search(r"\((\d{4})\.(\d{2})\)", x["report_nm"])           # 예: 사업보고서 (2023.12)
        if not m:
            continue
        rows.append((d["corp_code"], int(m.group(1)), x["rcept_no"], x["rcept_dt"], "정정" in x["report_nm"], x["report_nm"]))
with open(BASE / "데이터" / "tidy" / "filings_annual.csv", "w", newline="", encoding="utf-8") as fo:
    w = csv.writer(fo); w.writerow(["corp_code", "fiscal_year", "rcept_no", "rcept_dt", "is_correction", "report_nm"]); w.writerows(rows)
print("저장 filings_annual.csv", len(rows), "행")
