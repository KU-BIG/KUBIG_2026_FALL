"""선행 연구 방식 회귀에서 나누는 기준을 실험군과 대조군에 한쪽씩만 거래될 때 가격으로 바꾸기."""
import sys
import numpy as np, pandas as pd, statsmodels.api as sm
from load import load
d=load(); d=d[~d.cancel & d.sggCd.astype(str).isin(['11680','11650','11710'])].copy()
d['cx']=d.sggCd.astype(str)+d.umdNm+d.jibun.fillna('')+d.aptNm; d['unit']=d.cx+'_'+d.area.round(0).astype(int).astype(str); d['ym']=d.year*100+d.mon
g=d[d.ym.between(201901,201911)].groupby('unit').price; d=d.join(g.mean().rename('p0'),on='unit')
div=1.0 if d.price.median()<1000 else 1e4; d['P']=d.price/div; d['P0']=d.p0/div; d['lnp']=np.log(d.price*1e4/d.area); d=d[d.P0.notna()]
B=lambda v: np.where(v>15,'15초과',np.where(v>9,'9~15',np.where(v>6,'6~9','6이하')))
d['b0']=B(d.P0); d['b1']=B(d.P)
for per,m in [('2020Q4',d.q=='2020Q4'),('2021',d.q.str.startswith('2021')),('2021Q4',d.q=='2021Q4')]:
    z=d[m]; print('==',per,len(z)); print(pd.crosstab(z.b1,z.b0))
    t=z[z.b1=='15초과']; c=z[z.b1=='6~9']
    gr=lambda k: ((k.P/k.P0-1).mean()*100).round(1)
    print(' 거래가 15억 초과 가운데 원래 15억 이하 비율 %.1f%%'%((t.P0<=15).mean()*100),'| 상승률(대책 전 평균 대비): 원래 15억 초과',gr(t[t.P0>15]),'새로 넘어온 집',gr(t[t.P0<=15]),'합',gr(t))
    print(' 6~9 거래의 상승률',gr(c),' 원래 6~9였던 집 전체 상승률',gr(z[z.b0=='6~9']),'그중 9 넘어 나간 비율 %.1f%%'%((z[z.b0=='6~9'].P>9).mean()*100), '나간 집 상승률',gr(z[(z.b0=='6~9')&(z.P>9)]),'남은 집',gr(z[(z.b0=='6~9')&(z.P<=9)]))
    print(' 원래 15억 초과 집 전체 상승률',gr(z[z.b0=='15초과']))
def fit(z,t):
    z=z.copy(); z['t']=t*1.0; X=pd.DataFrame({'t':z.t,'a':z.area,'a2':z.area**2,'g':z.age.astype(float),'g2':z.age.astype(float)**2,'f1':(z.floor==1)*1.,'f2':(z.floor==2)*1.})
    X=X.join(pd.get_dummies(z.umdNm+z.sggCd.astype(str),prefix='d',drop_first=True).astype(float)).join(pd.get_dummies(z.q,prefix='Q',drop_first=True).astype(float))
    for q in sorted(z.q.unique()):
        if q!='2019Q4': X[f'T_{q}']=z.t*(z.q==q)
    r=sm.OLS(z.lnp,sm.add_constant(X)).fit().params.filter(like='T_')*100; return r.round(1)
O={}
T1,C1=d.P>15,(d.P>6)&(d.P<=9); T0,C0=d.P0>15,(d.P0>6)&(d.P0<=9)
for nm,T,C in [('둘 다 거래가격',T1,C1),('둘 다 고정',T0,C0),('실험만 거래가격',T1&~C0,C0),('대조만 거래가격',T0,C1&~T0)]:
    k=T|C; O[nm]=fit(d[k],T[k])
print(pd.DataFrame(O).to_string())
