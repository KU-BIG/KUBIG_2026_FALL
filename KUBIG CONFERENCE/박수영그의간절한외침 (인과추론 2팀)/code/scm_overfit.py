"""통제집단합성법 과적합 점검: 앞 2·3·4년으로만 비율을 정하고, 남은 대책 전 기간에서도 쌍둥이가 맞는지 본다.
- 맞춤 구간 끝(E)을 0으로 다시 맞춘 뒤 비율을 정함 → E 이후는 '대책이 없는데 대책이 있는 척'한 구간(가짜 대책)
- 가짜 대책 후 6개월 차이와 남은 대책 전 구간 오차 = 아무 일 없을 때 생기는 차이의 크기
- 같은 비율로 진짜 대책 효과(2019.11 기준, 2019.12~2020.06)를 다시 계산 → 비율을 어디서 정하든 효과가 비슷한가"""
import io, contextlib, runpy, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scm.py')
G, donors_all, weights = g['G'], g['donors_all'], g['weights']
months = list(G.columns)
treated = [t for t in G.index if t.endswith('15-20')]
P6 = [m for m in months if 201912 <= m <= 202006]
rm = lambda s: float(np.sqrt((s ** 2).mean()))


def nxt(m, k):
    i = months.index(m); return months[i + 1:i + 1 + k]


rows, wrows = [], []
for dname, D in [('도너 전체', donors_all), ('도너 9~12억만', [d for d in donors_all if d.endswith('9-12')])]:
    for E, lab in [(201612, '2년 (2015~2016)'), (201712, '3년 (2015~2017)'), (201812, '4년 (2015~2018)'), (201911, '5년 전체 (메인)')]:
        fit = [m for m in months if m <= E]
        Y = G.sub(G[E], axis=0)
        for t in treated:
            w = weights(Y.loc[t], Y.loc[D], fit)
            gap = Y.loc[t] - Y.loc[D].T @ w
            hold = [m for m in months if E < m <= 201911]
            real = (G.loc[t] - G.loc[D].T @ w)[P6].mean()       # 같은 비율, 2019.11 기준 진짜 효과
            rows.append({'도너': dname, '맞춤 구간': lab, '구': t.split('|')[0], '맞춤 오차': rm(gap[fit]),
                         '남은 대책 전 오차': rm(gap[hold]) if hold else np.nan,
                         '가짜 대책 6개월 차이': gap[nxt(E, 6)].mean() if E < 201911 else np.nan, '진짜 효과 6개월': real,
                         '쓴 도너 수(5%+)': int((w > 0.05).sum())})
            if dname == '도너 전체':
                top = w.sort_values(ascending=False).head(2)
                wrows.append({'맞춤 구간': lab, '구': t.split('|')[0], '주요 재료': ', '.join(f"{k.replace('|', ' ')} {v:.0%}" for k, v in top.items())})

R = pd.DataFrame(rows)
agg = R.groupby(['도너', '맞춤 구간'], sort=False).agg(
    **{'맞춤 오차': ('맞춤 오차', 'mean'), '남은 대책 전 오차': ('남은 대책 전 오차', 'mean'),
       '가짜 대책 6개월 차이(평균)': ('가짜 대책 6개월 차이', 'mean'),
       '가짜 대책 6개월 차이(구별 절댓값 평균)': ('가짜 대책 6개월 차이', lambda s: s.abs().mean()),
       '진짜 효과 6개월(평균)': ('진짜 효과 6개월', 'mean'), '쓴 도너 수': ('쓴 도너 수(5%+)', 'mean')}).round(2)
print(agg.to_string())
print()
print(R[R.도너 == '도너 전체'].pivot(index='구', columns='맞춤 구간', values='진짜 효과 6개월').round(2).to_string())
print()
W = pd.DataFrame(wrows).pivot(index='구', columns='맞춤 구간', values='주요 재료')
print(W.to_string())
md = ['# 통제집단합성법 과적합 점검', '', '맞춤 구간 끝을 0으로 다시 맞추고 그 구간으로만 비율을 정한 뒤, 남은 대책 전 기간(대책 없음)에서 쌍둥이가 맞는지 확인.', '',
      agg.to_markdown(), '', '## 구별 진짜 효과(6개월, 도너 전체)', '',
      R[R.도너 == '도너 전체'].pivot(index='구', columns='맞춤 구간', values='진짜 효과 6개월').round(2).to_markdown(), '',
      '## 주요 재료(도너 전체)', '', W.to_markdown()]
open('kb/scm_overfit.md', 'w', encoding='utf-8').write('\n'.join(md))
