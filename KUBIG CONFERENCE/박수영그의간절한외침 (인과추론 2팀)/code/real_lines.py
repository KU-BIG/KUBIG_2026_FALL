"""B2 실험군의 실제 흐름과, 대조군만큼 움직였을 때의 흐름(실험군 − 차이). 14억대와 대조군이 15억을 넘은 비율."""
import sys
import numpy as np, pandas as pd, pretrend_map as M
D=M.D; x=D.b2_sample(M.P); QS=M.QS
b,V=M.price_fit(x); be=b.filter(like='T_')*100; be.index=be.index.str[2:]
z=x[(x.treat==1)]; X=np.column_stack([(z.quarter==q).values.astype(float) for q in QS if q!='2019Q4']+[(z.fb==f).values.astype(float) for f in ['f1','f2','f3','f45']])
A=D.wdemean(np.column_stack([z.log_price_per_m2.values,X]),D.codes(z.kbunit.values),np.ones(len(z))); c=np.linalg.lstsq(A[:,1:],A[:,0],rcond=None)[0]
t=pd.Series(c[:len(QS)-1]*100,[q for q in QS if q!='2019Q4']); t['2019Q4']=0; be['2019Q4']=0
o=pd.DataFrame({'실험군':t,'점선(실험군−차이)':t-be}).reindex(QS); print(o.round(2).T.to_string()); print('2020 상반기 평균(log)',o.loc[['2020Q1','2020Q2']].mean().round(2).to_dict())
# 가격대별, 대조군 전체에서 KB 시세가 15억을 넘은 비율
s=pd.read_csv('kb/series.csv')
P=M.P.drop_duplicates('kbunit')[['kbunit','kb1911']]; 
for ym in (202006,202012):
    k=P.kbunit.map(s[s.ym==ym].set_index('kbunit').sale); 
    for lo in range(9,15): m=(P.kb1911>lo)&(P.kb1911<=lo+1)&k.notna(); print(ym,f'{lo}억대',m.sum(),'15 초과 %.1f%%'%((k[m]>15).mean()*100),end=' | ')
    c=x[x.treat==0].drop_duplicates('kbunit'); kk=c.kbunit.map(s[s.ym==ym].set_index('kbunit').sale); print('\n대조',len(c),'넘음',(kk>15).sum(),round((kk>15).mean()*100,2),'결측',kk.isna().sum())
print('거래 2020H1까지',(x.quarter<='2020Q2').sum(),'전체 표본 9~20억 거래',len(M.population(M.P)))
