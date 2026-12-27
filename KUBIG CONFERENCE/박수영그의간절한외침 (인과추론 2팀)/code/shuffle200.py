"""실험군과 대조군의 이름을 칸 안에서 섞어 B2를 200번 다시 계산. 사용: python code/shuffle200.py <묶음 번호> <저장할 파일>"""
import sys,time; t0=time.time()
import numpy as np, pandas as pd, post_map as Q
i=int(sys.argv[1]); D=Q.D; D.rng=np.random.default_rng(20261224+i); x=D.b2_sample(Q.P); w=D.wvec(Q.POST6,[])
s=[]
for k in range(200):
    s.append(Q.lc(D.price_coef_fast(D.shuffle(x)),w))
    if k==9: print('10번',round(time.time()-t0,1),'s',flush=True)
s=np.array(s); print(len(s),'폭 %.2f ~ %.2f'%tuple(np.quantile(s,[.025,.975])),'최소',s.min().round(2),'최대',s.max().round(2),'이만큼',int((abs(s)>=3.48).sum()),round(time.time()-t0),'s'); np.savetxt(sys.argv[2],s)
