"""Crossref 에 등록된 국내 4개 재무 학술지의 논문 전체를 받아 제목 키워드로 거른다. journal_scan.csv 저장."""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import csv

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
J = {"증권학회지": "2005-8187", "금융공학연구": "1738-124X", "재무연구": "1229-0351", "재무관리연구": "1225-0759"}
KEY = {"국면": r"regime|switching|국면|markov", "타이밍/스타일": r"timing|style|타이밍|스타일|rotation|allocation|배분",
       "팩터/이상현상": r"factor|anomal|momentum|value premium|요인|이상현상|모멘텀|size effect|profitab",
       "공매도": r"short[- ]?sal|short[- ]?sell|공매도", "집중": r"concentration|samsung|large[- ]cap|집중|삼성|value[- ]weight|시가총액"}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "literature-check/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["message"]


rows = []
for name, issn in J.items():
    items, cursor = [], "*"
    while True:
        m = get(f"https://api.crossref.org/journals/{issn}/works?rows=500&cursor={urllib.parse.quote(cursor)}")
        items += m["items"]
        if len(m["items"]) < 500:
            break
        cursor = m["next-cursor"]
        time.sleep(1)
    years = [i.get("issued", {}).get("date-parts", [[None]])[0][0] for i in items]
    years = [y for y in years if y]
    print(f"{name}: 등록 {len(items)}편, 연도 {min(years)}~{max(years)}")
    for i in items:
        title = " / ".join(i.get("title", []) + i.get("original-title", []))
        tags = [k for k, p in KEY.items() if re.search(p, title, re.I)]
        if tags:
            rows.append([name, " ".join(tags), i.get("issued", {}).get("date-parts", [[None]])[0][0], title,
                         "; ".join(a.get("family", a.get("name", "")) for a in i.get("author", [])),
                         i.get("volume"), i.get("issue"), i.get("page"), i.get("DOI"), "있음" if i.get("abstract") else ""])
rows.sort(key=lambda r: (r[0], r[1], -(r[2] or 0)))
with open(HERE / "journal_scan.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["학술지", "주제", "연도", "제목", "저자", "권", "호", "쪽", "DOI", "Crossref 초록"])
    w.writerows(rows)
for r in rows:
    print(f"{r[0]} | {r[1]} | {r[2]} | {r[3][:110]} | {r[8]}")
