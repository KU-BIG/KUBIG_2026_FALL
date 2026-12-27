"""국토부 아파트 매매 실거래 2006~2017 수집 (의심 5용). raw_old/에 저장해 기존 raw/와 섞이지 않게 한다.
이미 받은 파일은 건너뛰므로 끊겨도 다시 실행하면 이어진다. 초당 요청 제한(35회)에 걸리지 않도록 전체 속도를 초당 8회로 묶는다."""
import glob, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
import fetch_trades as F
OUT = os.environ.get('TRADES_OUT', 'raw_old'); os.makedirs(OUT, exist_ok=True)   # 2022~2023은 TRADES_OUT=raw_new
SGG = sorted({os.path.basename(f).split('_')[0] for f in glob.glob('raw/*.csv')})
stop = threading.Event(); lock = threading.Lock(); done = [0]; fails = []
hide = lambda e: str(e).replace(F.KEY, '***').split('serviceKey')[0][:200]

nextt = [0.0]
def slot(gap=0.125):
    with lock:
        now = time.time(); nextt[0] = max(now, nextt[0]) + gap; w = nextt[0] - gap - now
    if w > 0: time.sleep(w)

def job(a):
    sgg, ym = a; path = f'{OUT}/{sgg}_{ym}.csv'
    if stop.is_set(): return
    for k in range(6):
        slot()
        try:
            df, total = F.month(sgg, ym)
            if len(df) != total: raise RuntimeError(f'건수 불일치 {len(df)}/{total}')
            tmp = path + '.tmp'
            if total: df.to_csv(tmp, index=False, encoding='utf-8-sig')
            else: open(tmp, 'w', encoding='utf-8-sig').write('sggCd\n')
            os.replace(tmp, path)
            with lock:
                done[0] += 1
                if done[0] % 300 == 0: print('받음', done[0], flush=True)
            return
        except Exception as e:
            m = hide(e)
            if '429' in m:                                   # 속도 제한: 모두 잠깐 쉬었다가 다시
                with lock: nextt[0] = max(nextt[0], time.time() + 10 * (k + 1))
            else: time.sleep(2 * (k + 1))
    fails.append((sgg, ym, m))
    if len(fails) >= 5: stop.set()

if __name__ == '__main__':
    y0, y1 = int(sys.argv[1]), int(sys.argv[2]); sg = sys.argv[3:] or SGG
    todo = [(s, f'{y}{m:02d}') for y in range(y1, y0 - 1, -1) for m in range(1, 13) for s in sg if not os.path.exists(f'{OUT}/{s}_{y}{m:02d}.csv')]
    print('구', len(sg), '받을 파일', len(todo), flush=True); t = time.time()
    with ThreadPoolExecutor(3) as ex: list(ex.map(job, todo))
    print(f'끝: 받음 {done[0]}, 실패 {len(fails)}, {time.time() - t:.0f}초, 중단 {stop.is_set()}'); print(fails[:5])
