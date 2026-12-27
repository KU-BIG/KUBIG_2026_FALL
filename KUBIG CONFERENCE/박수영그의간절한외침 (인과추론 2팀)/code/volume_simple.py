"""거래량 단순 비교: KB 2019.11 가격대별 월 거래 건수를 대책 전 수준 = 100으로 맞춰 비교.
수요가 15억 초과에서 12~15억으로 옮겨 갔다면 12~15억 거래가 9~12억보다 늘어야 한다."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

P = pd.read_csv('kb/panel.csv', usecols=['date', 'kbunit', 'kb1911'])
P['ym'] = pd.to_datetime(P.date).dt.to_period('M')
P['band'] = pd.cut(P.kb1911, [0, 9, 12, 15, 20, 99], labels=['9억 이하', '9~12억', '12~15억', '15~20억', '20억 초과'])
P = P.dropna(subset=['band'])
C = P.groupby(['ym', 'band']).size().unstack('band').fillna(0)
units = P.drop_duplicates('kbunit').band.value_counts()

per = lambda a, b: [m for m in C.index if pd.Period(a, 'M') <= m <= pd.Period(b, 'M')]
base19, base18 = per('2019-01', '2019-11'), per('2018-01', '2018-12')
periods = {'대책 전 (2019.01~11)': base19, '2019.12': per('2019-12', '2019-12'), '2020.01~03': per('2020-01', '2020-03'),
           '2020.04~06': per('2020-04', '2020-06'), '2020.07~12': per('2020-07', '2020-12')}
for bname, base in [('2019.01~11 = 100', base19), ('2018년 = 100 (점검용)', base18)]:
    T = pd.DataFrame({k: C.loc[v].mean() / C.loc[base].mean() * 100 for k, v in periods.items()}).T.round(0)
    print(f'== 월평균 거래 건수, {bname} =='); print(T.to_string())
    post6 = per('2019-12', '2020-06')
    r = C.loc[post6].mean() / C.loc[base].mean() * 100
    print('대책 후 6개월(2019.12~2020.06) 지수:', r.round(0).to_dict(),
          '| 9~12억 대비:', (r / r['9~12억'] * 100 - 100).round(0).to_dict(), '\n')
print('단위 수:', units.to_dict()); print('대책 전 월평균 거래:', C.loc[base19].mean().round(0).to_dict())

# 그림: 9~12, 12~15, 15~20 월별 지수 (2019.01~11 = 100), 2018.01~2020.12
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb'
col = {'15~20억': '#2a78d6', '12~15억': '#eb6834', '9~12억': '#1baf7a'}
idx = per('2018-01', '2020-12'); xs = np.arange(len(idx))
I = C.loc[idx] / C.loc[base19].mean() * 100
fig, ax = plt.subplots(figsize=(11, 4.6), dpi=200); fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
b = idx.index(pd.Period('2019-12', 'M')); e = idx.index(pd.Period('2020-06', 'M'))
ax.axvspan(b - 0.5, e + 0.5, color='#eef3fb', zorder=0); ax.axvline(b - 0.5, color=INK2, lw=1, ls=(0, (4, 3)))
ax.axhline(100, color=INK2, lw=1)
for k, c in col.items():
    ax.plot(xs, I[k].values, color=c, lw=2, zorder=3, label=k)
    ax.text(xs[-1] + 0.6, I[k].values[-1], k, color=INK2, fontsize=8.5, va='center')
ax.set_xticks([idx.index(pd.Period(f'{y}-{m:02d}', 'M')) for y in (2018, 2019, 2020) for m in (1, 7)])
ax.set_xticklabels([f'{y}.{m:02d}' for y in (2018, 2019, 2020) for m in (1, 7)], fontsize=8.5, color=INK2)
ax.tick_params(colors=INK2, length=0); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_xlim(-0.5, len(idx) + 3)
ax.set_ylabel('월 거래 건수 (2019.01~11 평균 = 100)', fontsize=9, color=INK2)
ax.text(b + 0.3, ax.get_ylim()[1] * 0.97, '대책 후 6개월', fontsize=8, color=INK2, va='top')
ax.legend(loc='upper left', frameon=False, fontsize=8.5, labelcolor=INK2, ncol=3)
ax.set_title('가격대별(KB 2019.11 시세) 월 거래 건수', fontsize=11, color=INK, loc='left')
fig.text(0.01, 0.01, 'KB와 연결된 서울 아파트 단지·평형의 실거래 건수(해제 거래 포함). 가격대는 2019.11 시세로 고정.', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig('kb/volume_bands.png', facecolor=SURF); print('그림: kb/volume_bands.png')
