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
# 그림: 실제와 '대조군만큼 움직였다면' (2019년 4분기 = 0)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Malgun Gothic','DejaVu Sans'],'axes.unicode_minus':False}); INK,INK2,SURF,BLUE='#0b0b0b','#52514e','#fcfcfb','#2a78d6'
q=[k for k in QS if '2019Q1'<=k<='2020Q2']; g=o.loc[q]; a,c=g['실험군'],g['점선(실험군−차이)']; i=np.arange(len(q)); f1=lambda v: f'{v:+.1f}%'.replace('-','−')
fig,ax=plt.subplots(figsize=(8.6,4.6),dpi=170); fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF); ax.axhline(0,color='#bdbcb6',lw=1); ax.axvline(3.5,color=INK2,lw=1,ls=(0,(4,3)))
ax.fill_between(i[3:],a[3:],c[3:],color='#eef3fb',zorder=0); ax.plot(i,c,color='#8a8984',lw=2,ls=(0,(5,3)),marker='o',ms=6); ax.plot(i,a,color=BLUE,lw=2.6,marker='o',ms=7)
for k in (4,5): ax.text(k,c.iloc[k]+1.1,f1(c.iloc[k]),ha='center',fontsize=9.5,color=INK2); ax.text(k,a.iloc[k]-2.3,f1(a.iloc[k]),ha='center',fontsize=9.5,color=INK,fontweight='bold')
ax.text(5.32,c.iloc[5],'대조군만큼\n움직였다면',va='center',fontsize=9.5,color=INK2); ax.text(5.32,a.iloc[5],'실제',va='center',fontsize=10.5,color=INK,fontweight='bold'); ax.text(3.45,-19.5,'12·16 대책',ha='right',fontsize=9.5,color=INK2)
ax.set_xticks(i,[f'{k[:4]}년\n{k[-1]}분기' for k in q],fontsize=9); ax.set_xlim(-.2,6.2); ax.set_ylim(-22,9); ax.yaxis.grid(True,color='#e6e5e0',lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0,colors=INK2)
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_yticks([-20,-15,-10,-5,0,5],['−20%','−15%','−10%','−5%','0','+5%']); ax.set_title('15억 넘는 집의 가격 (2019년 4분기 = 0)',loc='left',fontsize=12.5,fontweight='bold',color=INK)
fig.text(.01,.015,'같은 동, 같은 평형끼리 비교한 260곳. 점선 = 실제에서 두 집단의 차이를 뺀 값. 로그 차이 × 100.',fontsize=8,color=INK2); fig.tight_layout(rect=(0,.035,1,1)); fig.savefig('kb/실제두선.png',facecolor=SURF)
