"""DOI 로 OpenAlex 의 서지정보와 초록을 받아 abstracts.json 에 저장한다."""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "literature-check/1.0"})
    with urllib.request.urlopen(req, timeout=40) as r:
        return json.load(r)


for journal_issn, title in [("0304-405X", "Shrinking the cross-section"), ("0022-1082", "Is there a replication crisis in finance")]:
    u = f"https://api.crossref.org/journals/{journal_issn}/works?rows=2&query.title=" + urllib.parse.quote(title)
    for it in get(u)["message"]["items"]:
        print("학술지 조회:", " ".join(it.get("title", [])), "|", it.get("volume"), it.get("issue"), it.get("page"), "|", it.get("DOI"),
              "|", it.get("issued", {}).get("date-parts"))

out = {}
for doi in Path(sys.argv[1]).read_text(encoding="utf-8").split():
    try:
        w = get("https://api.openalex.org/works/https://doi.org/" + urllib.parse.quote(doi, safe="/():;<>-."))
    except Exception as e:
        print("\n##", doi, "실패", e)
        continue
    inv = w.get("abstract_inverted_index") or {}
    words = sorted((i, word) for word, pos in inv.items() for i in pos)
    ab = " ".join(word for _, word in words)
    loc = (w.get("primary_location") or {}).get("source") or {}
    out[doi] = {"title": w.get("title"), "year": w.get("publication_year"), "journal": loc.get("display_name"), "abstract": ab}
    print(f"\n## {doi} | {w.get('title')}\n{ab[:1500] if ab else '(초록 없음)'}")
    time.sleep(0.5)
(HERE / "abstracts.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
