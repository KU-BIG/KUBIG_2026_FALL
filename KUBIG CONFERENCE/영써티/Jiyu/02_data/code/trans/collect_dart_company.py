"""DART 기업개황(company.json)에서 업종코드(induty_code, 한국표준산업분류)와 설립일을 받아 tidy/industry.csv 로 저장한다.
대상: tidy/krx_dart_map.csv 의 DART 연결 기업 전체. 이어받기 지원(data_raw/dart_company/{corp}.json). 키는 출력하지 않는다.
"""
import csv
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent.parent
OUT = BASE / "data_raw" / "dart_company"
OUT.mkdir(parents=True, exist_ok=True)
env = dict(l.split("=", 1) for l in (BASE / ".env").read_text(encoding="utf-8-sig").splitlines() if "=" in l)
KEY = env["DART_API_KEY"]
corps = sorted({r["corp_code"] for r in csv.DictReader(open(BASE / "데이터" / "tidy" / "krx_dart_map.csv", encoding="utf-8-sig"))
                if r["matched"] == "True" and r["corp_code"]})
todo = [c for c in corps if not (OUT / f"{c}.json").exists()]
print(f"대상 {len(corps)}개, 남은 것 {len(todo)}개", flush=True)
fail = 0
for i, c in enumerate(todo):
    url = "https://opendart.fss.or.kr/api/company.json?" + urllib.parse.urlencode({"crtfc_key": KEY, "corp_code": c})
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
    (OUT / f"{c}.json").write_text(json.dumps({k: r.get(k) for k in ("status", "corp_code", "corp_name", "stock_code", "corp_cls", "induty_code", "est_dt")}, ensure_ascii=False), encoding="utf-8")
    time.sleep(0.2)
    if (i + 1) % 500 == 0:
        print("처리", i + 1, flush=True)
rows = []
for f in sorted(OUT.glob("*.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    rows.append((d["corp_code"], d.get("stock_code"), d.get("corp_cls"), d.get("induty_code"), d.get("est_dt"), d.get("status")))
with open(BASE / "데이터" / "tidy" / "industry.csv", "w", newline="", encoding="utf-8") as fo:
    w = csv.writer(fo); w.writerow(["corp_code", "stock_code", "corp_cls", "induty_code", "est_dt", "status"]); w.writerows(rows)
print("저장 industry.csv", len(rows), "행 | 업종코드 있음", sum(1 for r in rows if r[3]))
