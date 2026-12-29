"""우리 44개 팩터와 JKP 한국 팩터의 대응표. 판정: 같음(같은 개념의 계산식), 비슷(계산 창, 분모, 시점 등이 다름), 없음."""
import pandas as pd
M = [  # ours, jkp, 판정, 근거, 우리가 사는 쪽, JKP가 사는 쪽
("accruals","oaccruals_at","비슷","둘 다 (순이익-영업현금흐름)/자산. 우리는 평균총자산, JKP는 기말총자산으로 나눔","발생액 낮음","발생액 낮음"),
("age","age","비슷","둘 다 기업 나이(개월). JKP는 데이터베이스에 처음 나타난 시점(수익률 또는 재무제표의 첫 관측, 재무제표는 1년 전으로 앞당김) 기준이라 한국 자료가 시작되기 전에 상장한 기업은 나이가 짧게 나온다. 우리는 신지유 코드(상장 기준)","어린 기업","어린 기업"),
("aturnover","at_turnover","비슷","매출/총자산. 우리는 기말총자산, JKP는 당기와 전기의 평균총자산","회전율 높음","회전율 높음"),
("betaarb","betabab_1260d","비슷","약 5년 일별 베타. 우리는 동일가중 시장 단순회귀, JKP는 상관계수x변동성 비율(Frazzini-Pedersen)","베타 낮음","베타 낮음"),
("cfp","ocf_me","비슷","영업현금흐름/시총. 우리는 전년 12월 시총, JKP는 현재 시총","비율 높음","비율 높음"),
("ciss","eqnpo_12m","비슷","Daniel-Titman 복합 발행. 우리는 t-60~t-13의 5년 창, JKP는 최근 12개월","발행 적음","발행 적음"),
("ep","ni_me","비슷","순이익/시총. 우리는 전년 12월 시총(지배주주 순이익), JKP는 현재 시총","비율 높음","비율 높음"),
("fscore","f_score","비슷","Piotroski 9개 신호. 4개가 다름: ROA 변화와 자산회전율 변화의 분모(우리 기말 자산, JKP 기초 자산), 부채(비유동부채 vs 장기차입금), 신주발행(주식수 1% 초과 증가 vs 주식 발행 현금흐름이 0이 아님)","점수 높음","점수 높음"),
("gmargins","ebit_sale","비슷","우리는 매출총이익/매출, JKP는 영업이익(EBIT)/매출. JKP 153개에 매출총이익/매출 팩터는 없음","마진 높음","마진 높음"),
("growth","at_gr1","같음","총자산 증가율","증가율 낮음","증가율 낮음"),
("igrowth","capx_gr1","같음","설비투자 증가율","증가율 낮음","증가율 낮음"),
("indmom",None,"없음","JKP에 업종 모멘텀이 없음","업종수익 높음",""),
("indmomrev",None,"없음","JKP에 없음 (업종 모멘텀과 반전의 결합)","",""),
("indrrev",None,"없음","JKP에 업종 대비 반전이 없음","",""),
("indrrevlv",None,"없음","JKP에 없음","",""),
("inv","ppeinv_gr1a","비슷","(설비+재고) 증가/전년 자산. 우리는 순유형자산, JKP는 감가상각 전 총유형자산","투자 적음","투자 적음"),
("invcap",None,"없음","설비투자/유형자산 수준에 해당하는 팩터가 없음 (capex_abn은 다른 정의)","",""),
("ivol","ivol_ff3_21d","비슷","FF3 잔차 변동성. 우리는 3개월(직전 달 제외), JKP는 최근 21거래일","변동성 낮음","변동성 낮음"),
("lev","at_me","비슷","총자산/시총. 우리는 전년 12월 시총, JKP는 현재 시총","비율 높음","비율 높음"),
("lrrev","ret_60_12","비슷","t-60~t-13 수익. 우리는 월수익 단순합, JKP는 복리 누적","과거수익 낮음","과거수익 낮음"),
("mom","ret_6_1","비슷","우리는 t-7~t-2의 6개월 단순합, JKP는 t-6~t-2의 5개월 복리 (t=보유월)","과거수익 높음","과거수익 높음"),
("mom12","ret_12_1","비슷","최근 1개월을 뺀 11개월 수익. 우리는 월수익 단순합, JKP는 복리 누적","과거수익 높음","과거수익 높음"),
("momrev",None,"없음","t-19~t-14 창에 해당하는 팩터가 없음","",""),
("nissa","chcsho_12m","비슷","12개월 주식수 변화. 우리는 변화 없는 기업 제외, JKP는 포함. 상관이 0 근처인 원인은 niss_check.csv 참고: 우리 주식수로 JKP 방식을 재현해도 JKP chcsho_12m과는 -0.20, JKP eqnpo_12m과는 0.76이다.","발행 적음","발행 적음"),
("nissm","chcsho_12m","비슷","12개월 주식수 변화를 매월 갱신 (기간 동일). 우리는 변화 없는 기업 제외, JKP는 포함. 상관이 0 근처인 원인은 niss_check.csv 참고: 우리 주식수로 JKP 방식을 재현해도 JKP chcsho_12m과는 -0.20, JKP eqnpo_12m과는 0.76이다.","발행 적음","발행 적음"),
("noa","noa_at","비슷","순영업자산/1년 전 자산(둘 다 같음). 순영업자산은 우리는 (자본+차입금-현금)으로 근사, JKP는 영업자산-영업부채(장기투자자산 제외)","낮음","낮음"),
("price","prc","같음","주가 수준 (우리는 로그. 순위는 같음)","주가 높음","주가 낮음"),
("prof","gp_at","같음","매출총이익/총자산","높음","높음"),
("roa","niq_at","같음","분기 순이익/직전 분기 자산","높음","높음"),
("roaa","niq_at","비슷","우리는 연간 순이익/자산, JKP는 분기. JKP 153개에 연간 순이익/자산 팩터는 없음","높음","높음"),
("roe","niq_be","같음","분기 순이익/직전 분기 자본 (우리는 지배주주 기준)","높음","높음"),
("roea","ni_be","같음","연간 순이익/자본 (우리는 지배주주 기준)","높음","높음"),
("rome","ni_me","비슷","우리는 분기 순이익/4개월 전 시총, JKP ni_me는 연간 이익/시총","높음","높음"),
("season","seas_2_5an","비슷","같은 달 과거 평균 수익. 우리는 1~5년 전, JKP는 2~5년 전","과거 같은 달 수익 높음","과거 같은 달 수익 높음"),
("sgrowth","sale_gr1","같음","매출 증가율","증가율 낮음","증가율 낮음"),
("shvol","turnover_126d","비슷","거래량/주식수. 우리는 3개월, JKP는 126거래일(약 6개월)","회전율 낮음","회전율 낮음"),
("size","market_equity","비슷","시가총액. 우리는 6월 말 값을 1년 고정, JKP는 매월 값","작은 기업","작은 기업"),
("sp","sale_me","비슷","매출/시총. 우리는 전년 12월 시총, JKP는 현재 시총","비율 높음","비율 높음"),
("strev","ret_1_0","같음","직전 1개월 수익","과거수익 낮음","과거수익 낮음"),
("valmom",None,"없음","가치+모멘텀 결합은 JKP에 없음","",""),
("valmomprof",None,"없음","결합 팩터가 없음","",""),
("valprof",None,"없음","결합 팩터가 없음","",""),
("value","be_me","비슷","장부가/시총. 우리는 전년 12월 시총, JKP는 현재 시총","비율 높음","비율 높음"),
("valuem","be_me","같음","최근 장부가/직전 월말 시총","비율 높음","비율 높음"),
]
m = pd.DataFrame(M, columns=["factor","jkp_name","판정","근거","우리 사는 쪽","JKP 사는 쪽"])
m["방향"] = ["" if not j else ("같음" if a == b else "반대") for j, a, b in zip(m.jkp_name.fillna(""), m["우리 사는 쪽"], m["JKP 사는 쪽"])]
d = pd.read_csv("data_raw/[kor]_[all_factors]_[monthly]_[vw_cap].csv")
dirs = d.groupby("name").direction.first(); start = d.groupby("name").date.min()
m["jkp_direction"] = m.jkp_name.map(dirs); m["jkp_kor_start"] = m.jkp_name.map(start)
assert len(m) == 44 and m.factor.is_unique
ours = set(pd.read_csv("../C_2종목영향_재구축/작업2_문헌방향_목록.csv", encoding="utf-8-sig").factor)
assert set(m.factor) == ours, set(m.factor) ^ ours
assert m.jkp_name.dropna().isin(dirs.index).all()
annual = "value growth ep roaa roea sp prof gmargins aturnover lev sgrowth igrowth invcap cfp accruals fscore noa inv nissa size".split()
m["갱신 주기 차이"] = ["우리는 6월 말 연 1회, JKP는 매월(결산 4개월 뒤 반영)" if j and f in annual else "" for f, j in zip(m.factor, m.jkp_name.fillna(""))]
# 방향 검사: 손으로 적은 '사는 쪽'이 파일의 방향값과 맞는지 확인
lit = pd.read_csv("../C_2종목영향_재구축/작업2_문헌방향_목록.csv", encoding="utf-8-sig").set_index("factor")["문헌상 롱 쪽"]
low = lambda t: any(w in t for w in ("낮은", "낮음", "작은", "적음", "어린"))
for r in m[m.jkp_name.notna()].itertuples():
    jkp_low = low(r._6)
    if r.jkp_name != "eqnpo_12m":  # eqnpo는 '순지급'이라 발행과 부호가 반대
        assert jkp_low == (r.jkp_direction == -1), ("JKP", r.factor)
    assert low(r._5) == low(lit[r.factor]), ("ours", r.factor, r._5, lit[r.factor])
m.to_csv("mapping_table.csv", index=False, encoding="utf-8-sig")
print(m.판정.value_counts().to_dict(), m.방향.value_counts().to_dict())
print(m[m.jkp_name.notna()][["factor","jkp_name","jkp_direction","방향","jkp_kor_start"]].to_string(index=False))
