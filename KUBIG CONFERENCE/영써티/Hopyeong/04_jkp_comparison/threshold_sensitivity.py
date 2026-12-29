"""장기 표본용 팩터 선정 기준(월간 상관 임계값)을 바꾸면 목록과 쓸 수 있는 기간이 어떻게 달라지는지 계산한다.
조건: 방향이 같은 쌍, 월간 상관(capw 또는 base)이 기준 이상, JKP 빈 달이 없음. 공통 시작 = 선정된 JKP 팩터 시작일 중 가장 늦은 날.
결과: threshold_sensitivity.csv (correlation_table.csv, status_by_factor.csv 를 읽는다)
"""
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
cr = pd.read_csv(HERE / "correlation_table.csv", encoding="utf-8-sig")
st = pd.read_csv(HERE / "status_by_factor.csv", encoding="utf-8-sig").set_index("jkp_name")
c = cr[cr["방향"] == "같음"].merge(st[["월간 시작", "빈 달"]], left_on="jkp_name", right_index=True)
rows = []
for th in (0.8, 0.7, 0.6, 0.5, 0.4):
    for basis in ("월간_capw", "월간_base"):
        s = c[(c[basis] >= th) & (c["빈 달"] == 0)]
        j = sorted(set(s.jkp_name))
        start = max(st.loc[j, "월간 시작"]) if j else ""
        n = (2025 - int(start[:4])) * 12 + 12 - int(start[5:7]) + 1 if j else 0
        rows.append(dict(기준=th, 상관기준=basis, JKP팩터수=len(j), 우리팩터수=s.factor.nunique(), 공통시작=start, 월수=n,
                       빈달로제외=",".join(sorted(set(c[(c[basis] >= th) & (c["빈 달"] > 0)].jkp_name))), JKP목록=",".join(j)))
pd.DataFrame(rows).to_csv(HERE / "threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).drop(columns="JKP목록").to_string(index=False))
