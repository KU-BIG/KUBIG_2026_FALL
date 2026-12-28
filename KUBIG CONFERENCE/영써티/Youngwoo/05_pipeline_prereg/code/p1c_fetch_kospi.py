r"""[P1c] KOSPI 지수 일별 자료 받기. work\.venv 파이썬으로 실행한다 (FinanceDataReader는 거기에만 설치).

사용: work/.venv/Scripts/python.exe work/code/p1c_fetch_kospi.py
출력: work/data_ext/kospi_KS11_daily.csv (원자료 그대로), work/data_ext/hashes.csv (sha256, 받은 시각, 출처, 버전)
"""
import hashlib
from datetime import datetime
from pathlib import Path

import FinanceDataReader as fdr
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "work/data_ext"
OUT.mkdir(exist_ok=True)
df = fdr.DataReader("KS11", "2016-06-01", "2026-10-31")
p = OUT / "kospi_KS11_daily.csv"
df.to_csv(p)
h = hashlib.sha256(p.read_bytes()).hexdigest()
row = pd.DataFrame([{"file": p.name, "sha256": h, "rows": len(df), "first": df.index.min().date(), "last": df.index.max().date(),
                     "source": "FinanceDataReader.DataReader('KS11')", "fdr_version": fdr.__version__,
                     "fetched_at": datetime.now().isoformat(timespec="seconds")}])
row.to_csv(OUT / "hashes.csv", index=False)
print(df.head(3).to_string()); print(df.tail(3).to_string()); print(row.T.to_string())
