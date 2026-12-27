"""대책 전후 두 달의 거래 건수를 다른 해 같은 때와 비교. 집단은 2019.11 KB 시세로 고정. 건수만 세고 효과는 추정하지 않는다."""
import pandas as pd, numpy as np, experiments as E
P=E.P.copy(); P['date']=pd.to_datetime(P.date); print('기간',P.date.min().date(),P.date.max().date(),'단지·평형',P.kbunit.nunique(),'거래',len(P)); print('kb1911 범위',P.kb1911.min(),P.kb1911.max())
P['b']=pd.cut(P.kb1911,[0,6,9,12,15,20,1e4],labels=['~6','6~9','9~12','12~15','15~20','20~'])
print(P.drop_duplicates('kbunit').b.value_counts().sort_index().to_dict())
def cnt(a,c): return P[(P.date>=a)&(P.date<=c)].groupby('b',observed=False).size()
R={}
for y in [2018,2019,2020]:
    pre=cnt(f'{y-1}-10-17',f'{y-1}-12-16'); post=cnt(f'{y-1}-12-17',f'{y}-02-17')
    if pre.sum()==0: continue
    R[f'{y-1}겨울 전']=pre; R[f'{y-1}겨울 후']=post; R[f'{y-1}겨울 변화%']=((post/pre-1)*100).round(0)
a=cnt('2020-10-17','2020-12-16'); b=cnt('2020-12-17','2021-02-17'); R['2020겨울 변화%']=((b/a-1)*100).round(0)
print(pd.DataFrame(R).to_string())
W=[('전 8.17~10.16','2019-08-17','2019-10-16'),('전 10.17~12.16','2019-10-17','2019-12-16'),('W1','2019-12-17','2020-02-17'),('W2','2020-02-18','2020-04-17'),('W3','2020-04-18','2020-06-17'),('6.18~8.17','2020-06-18','2020-08-17')]
T=pd.DataFrame({l:cnt(p,q) for l,p,q in W}); print(T.to_string()); print((T.div(T.iloc[:,1],axis=0)*100).round(0).to_string())
# 두 달 전후 비의 비: (15~20 후/전) / (9~15 후/전), 매달 1일을 기준일로
rows=[]
for d0 in pd.date_range('2018-03-01','2021-10-01',freq='MS').tolist()+[pd.Timestamp('2019-12-17')]:
    f=lambda lo,hi:P[(P.date>=lo)&(P.date<hi)]
    A=f(d0-pd.DateOffset(months=2),d0); B=f(d0,d0+pd.DateOffset(months=2)); t=lambda q:((q.kb1911>15)&(q.kb1911<=20)).sum(); c=lambda q:((q.kb1911>9)&(q.kb1911<=15)).sum()
    rows.append((str(d0.date()),t(A),t(B),c(A),c(B),round(((t(B)/t(A))/(c(B)/c(A))-1)*100)))
r=pd.DataFrame(rows,columns=['기준일','비싼전','비싼후','덜전','덜후','상대변화%']); print(r.sort_values('상대변화%').to_string(index=False))
