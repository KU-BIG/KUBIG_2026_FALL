"""코로나 전후의 거래 건수를 가격대별로 달마다, 주마다 센다(실거래 전체, 해제 거래 제외)."""
import glob, pandas as pd, numpy as np
from concurrent.futures import ThreadPoolExecutor
fs=[f for f in glob.glob('raw/*.csv') if f[-10:-6] in ('2018','2019','2020')]
cols=['sggCd','dealYear','dealMonth','dealDay','dealAmount','excluUseAr','cdealType']
def rd(f):
    try: return pd.read_csv(f,dtype=str,usecols=lambda c:c in cols)
    except pd.errors.EmptyDataError: return None
with ThreadPoolExecutor(8) as ex: d=pd.concat([r for r in ex.map(rd,fs) if r is not None],ignore_index=True)
d=d[d.cdealType.fillna('').str.strip().eq('')]
d['p']=d.dealAmount.str.replace(',','').astype(float)/1e4
d['date']=pd.to_datetime(dict(year=d.dealYear.astype(int),month=d.dealMonth.astype(int),day=d.dealDay.astype(int)))
print('구',d.sggCd.nunique(),'거래',len(d))
d['band']=pd.cut(d.p,[0,6,9,15,20,1e4],labels=['~6억','6~9억','9~15억','15~20억','20억~'])
m=d.groupby([d.date.dt.strftime('%Y-%m'),'band'],observed=True).size().unstack(); m['전체']=m.sum(axis=1)
print(m.loc['2018-01':'2020-12'].to_string())
w=d[(d.date>='2020-01-06')&(d.date<='2020-06-28')].copy(); w['wk']=w.date-pd.to_timedelta(w.date.dt.weekday,unit='D')
t=w.groupby(['wk','band'],observed=True).size().unstack(fill_value=0); t['전체']=t.sum(axis=1); print(t.to_string())
W=[('12.17~2.17','2019-12-17','2020-02-17'),('2.18~4.17','2020-02-18','2020-04-17'),('4.18~6.17','2020-04-18','2020-06-17')]
r=pd.DataFrame({l:d[(d.date>=a)&(d.date<=b)].groupby('band',observed=True).size() for l,a,b in W}); r['둘째/첫째']=r.iloc[:,1]/r.iloc[:,0]; r['셋째/첫째']=r.iloc[:,2]/r.iloc[:,0]; print(r.round(2).to_string())
