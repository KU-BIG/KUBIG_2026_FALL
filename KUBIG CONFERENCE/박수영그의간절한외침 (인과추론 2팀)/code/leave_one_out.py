"""구, 동, 칸을 하나씩 빼고 B2를 다시 계산(loo), 대조군 가격대 바꾸기(ctrl). 사용: python code/leave_one_out.py loo"""
import sys
import numpy as np, pandas as pd, pretrend_map as M
D=M.D; which=sys.argv[1]; w6=['T_2020Q1','T_2020Q2']; eff=lambda b: b[w6].mean()*100
x=D.b2_sample(M.P)
if which=='loo':
    b0=eff(D.price_coef_fast(x)); print('전체',round(b0,2))
    for col in ['gu','gudong','cell']:
        x['gudong']=x.gu+' '+x.dong; R=[]
        for k in x[col].unique(): R.append((round(eff(D.price_coef_fast(x[x[col]!=k])),2),k,x[(x[col]==k)&(x.treat==1)].kbunit.nunique()))
        R.sort(); print(col,len(R),'가장 큼',R[:3],'가장 작음',R[-3:])
    # 구별 부호, 칸별 부호
    x['gudong']=x.gu+' '+x.dong; g=[]
    for k,z in x.groupby('gudong'):
        try: g.append((k,z[z.treat==1].kbunit.nunique(),eff(D.price_coef_fast(z))))
        except Exception as e: g.append((k,0,np.nan))
    g=pd.DataFrame(g,columns=['동','실험집','효과']); ok=g.dropna(); print('동 수',len(g),'계산됨',len(ok),'음수',(ok.효과<0).sum(),'실험집 5곳 이상 동',len(ok[ok.실험집>=5]),'그중 음수',(ok[ok.실험집>=5].효과<0).sum()); print(ok[ok.실험집>=5].round(1).to_string())
if which=='ctrl':
    for lo,hi in [(9,15),(9,12),(12,15),(9,13),(13,15)]:
        z=x[(x.treat==1)|((x.kb1911>lo)&(x.kb1911<=hi))]; z=D.keep_both(z); b,V=M.price_fit(z); se=np.sqrt(V.loc[w6,w6].values.sum())/2*100; print(f'대조 {lo}~{hi}: {eff(b):.2f} ({eff(b)-1.96*se:.2f} ~ {eff(b)+1.96*se:.2f}) 칸 {z.cell.nunique()} 실험 {z[z.treat==1].kbunit.nunique()} 대조 {z[z.treat==0].kbunit.nunique()} 대책 전 {D.rms(b):.2f}')
    a=set(x[(x.treat==0)&(x.kb1911<=12)].cell)&set(x[(x.treat==0)&(x.kb1911>12)].cell); z=x[x.cell.isin(a)]
    for nm,m in [('둘 다 있는 칸, 9~12',z.kb1911<=12),('둘 다 있는 칸, 12~15',z.kb1911>12)]:
        q=z[(z.treat==1)|m]; b,V=M.price_fit(q); print(nm,round(eff(b),2),'칸',q.cell.nunique())
    c=x[x.treat==0].copy(); c['treat']=(c.kb1911>12).astype(int); c=D.keep_both(c); b,V=M.price_fit(c); se=np.sqrt(V.loc[w6,w6].values.sum())/2*100; print(f'대조군끼리 12~15 − 9~12: {eff(b):.2f} ± {1.96*se:.2f} 칸 {c.cell.nunique()}')
