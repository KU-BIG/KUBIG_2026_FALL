"""예측 모델 M4의 빈칸 시험을 R², RMSE, MSE로 채점 (통째로 가리기 대 흩어서 가리기)."""
import sys
import numpy as np, pandas as pd, cf_predict as C, blank_test as B
def met(te,p):
    d=te.copy(); d['p']=p; d=d.dropna(subset=['p']); y=d.log_price_per_m2.values; q=d.p.values; r=y-q
    P=d.price_eok.values; Q=P/np.exp(r); f=lambda a,b:1-((a-b)**2).sum()/((a-a.mean())**2).sum()
    m2=np.exp(y); m2p=np.exp(q)
    return dict(n=len(d),R2_로그=f(y,q),R2_억=f(P,Q),R2_평당=f(m2,m2p),RMSE_억=np.sqrt(((P-Q)**2).mean()),MSE_억=((P-Q)**2).mean(),MAE_억=abs(P-Q).mean(),MAPE=(abs(P-Q)/P).mean()*100,편향_억=(P-Q).mean(),RMSE_로그=np.sqrt((r**2).mean())*100,편향제거RMSE_억=(P-Q).std(),실제평균=P.mean(),예측평균=Q.mean(),SD=P.std())
def one(a):
    kind,seed=a; x=C.D.b2_sample(C.P); w=C.WIN['가짜 2']; d=x[x.quarter<=w['last']].reset_index(drop=True); m=((d.treat==1)&d.quarter.isin(w['target'])).values
    if kind=='block':
        h=(d.treat==1)&(d.quarter>=w['cut']); te=d[h]; return kind,met(te,B.fitpred(x,d[~h],te,w['cm'],w['cut']))
    f=np.random.default_rng(seed).integers(0,5,len(d)); p=np.full(len(d),np.nan)
    for k in range(5): p[f==k]=B.fitpred(x,d[f!=k],d[f==k],w['cm'])
    return ('scat_target',met(d[m],p[m])),('scat_all',met(d,p)),('scat_treat',met(d[d.treat==1],p[(d.treat==1).values]))
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(6) as ex: R=list(ex.map(one,[('block',0)]+[('s',k) for k in range(5)]))
    rows={'통째':R[0][1]}
    for j,nm in enumerate(['흩어짐(채점 같은 거래)','흩어짐(전체 거래)','흩어짐(실험군 전체 기간)']): rows[nm]=pd.DataFrame([r[j][1] for r in R[1:]]).mean().to_dict()
    print(pd.DataFrame(rows).round(3).to_string())
