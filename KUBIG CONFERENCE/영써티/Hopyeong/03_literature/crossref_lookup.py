"""논문 제목으로 Crossref 를 조회해 서지정보와 DOI 를 확인한다. 결과는 crossref_results.json 에 쌓는다."""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
OUT = Path(__file__).resolve().parent / "crossref_results.json"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "literature-check/1.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.load(r)


res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
for q in Path(sys.argv[1]).read_text(encoding="utf-8").strip().splitlines():
    items = get("https://api.crossref.org/works?rows=4&query.bibliographic=" + urllib.parse.quote(q))["message"]["items"]
    hits = []
    for it in items:
        hits.append({"doi": it.get("DOI"), "title": " ".join(it.get("title", [])), "journal": " ".join(it.get("container-title", [])),
                     "authors": [f"{a.get('family', a.get('name', ''))}, {a.get('given', '')}" for a in it.get("author", [])],
                     "year": (it.get("published-print") or it.get("published-online") or it.get("issued") or {}).get("date-parts", [[None]])[0][0],
                     "volume": it.get("volume"), "issue": it.get("issue"), "page": it.get("page"), "type": it.get("type")})
    res[q] = hits
    print("\n## " + q)
    for h in hits[:3]:
        print(f"  {h['year']} | {h['title'][:90]} | {h['journal'][:45]} {h['volume']}({h['issue']}) {h['page']} | {'; '.join(a.split(',')[0] for a in h['authors'][:4])} | {h['doi']}")
    time.sleep(1)
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
