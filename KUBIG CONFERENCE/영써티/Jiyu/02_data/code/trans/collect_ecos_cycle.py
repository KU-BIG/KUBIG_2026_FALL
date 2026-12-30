"""ECOS 에서 산업생산지수와 경기종합지수(월별)를 받아 korea_data/ 에 저장한다.
- ECOS-IP.csv : date(월 첫날), 전산업/광공업 생산지수 (원계열, 계절조정 열을 따로)
- ECOS-CLI.csv: date, 선행/동행/후행 종합지수, 선행/동행 순환변동치
키는 URL 경로에 들어가므로 출력하지 않는다. (collect_ecos_macro.py 는 import 시 전체 수집이 돌아서 get() 을 복사해 쓴다)
"""
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
BASE = Path(__file__).resolve().parent.parent
env = dict(l.split("=", 1) for l in (BASE / ".env").read_text(encoding="utf-8-sig").splitlines() if "=" in l)
K = env["ECOS_API_KEY"]
START, END = "200901", "202610"


def get(path, n=1000):
    j = json.loads(urllib.request.urlopen(f"https://ecos.bok.or.kr/api/StatisticSearch/{K}/json/kr/1/{n}/{path}", timeout=60).read().decode("utf-8"))
    return j["StatisticSearch"]["row"]


def series(stat, items):
    rows = [r for code, _ in items for r in get(f"{stat}/M/{START}/{END}/{code}", 2000)]
    df = pd.DataFrame(rows)
    name = dict(items)
    sub = df["ITEM_NAME2"].fillna("")
    df["col"] = df["ITEM_CODE1"].map(name) + sub.map(lambda s: "" if s in ("", "원계열") else "_sa" if "계절" in s else "_" + s)
    df["date"] = pd.to_datetime(df["TIME"], format="%Y%m")
    out = df.pivot_table(index="date", columns="col", values="DATA_VALUE", aggfunc="first").astype(float).sort_index()
    assert out.index.is_unique and out.notna().all().all(), "빠진 달이 있다"
    assert (out.index.to_series().diff().dropna().dt.days.between(28, 31)).all(), "월이 연속하지 않는다"
    return out.reset_index()


ip = series("901Y033", [("A00", "ip_all"), ("AB00", "ip_mfg")])
ip.to_csv(BASE / "데이터" / "korea_data" / "ECOS-IP.csv", index=False, encoding="utf-8")
print("IP", ip.shape, ip["date"].min().date(), ip["date"].max().date(), list(ip.columns[1:]))

cli = series("901Y067", [("I16A", "cli_lead"), ("I16B", "cli_coin"), ("I16C", "cli_lag"), ("I16E", "cycle_lead"), ("I16D", "cycle_coin")])
cli.to_csv(BASE / "데이터" / "korea_data" / "ECOS-CLI.csv", index=False, encoding="utf-8")
print("CLI", cli.shape, cli["date"].min().date(), cli["date"].max().date(), list(cli.columns[1:]))
