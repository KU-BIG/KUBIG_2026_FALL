"""국토부 아파트 매매 실거래 수집. 시군구 × 계약월 단위로 raw/에 저장. 키는 파일에서 읽음."""
import os, sys, time, requests, pandas as pd
import xml.etree.ElementTree as ET
KEY = open(os.path.expanduser('~/.data_go_kr_key')).read().strip()
URL = 'https://apis.data.go.kr/1613000/RTMSDataSvcAptTrade/getRTMSDataSvcAptTrade'

def month(sgg, ym):
    rows, page = [], 1
    while True:
        r = requests.get(URL, params={'serviceKey': KEY, 'LAWD_CD': sgg, 'DEAL_YMD': ym,
                                      'pageNo': page, 'numOfRows': 1000}, timeout=60)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        code = root.findtext('.//resultCode')
        if code not in ('000', '00'):
            raise RuntimeError(f'{sgg} {ym}: {code} {root.findtext(".//resultMsg")}')
        items = root.findall('.//item')
        rows += [{c.tag: (c.text or '').strip() for c in it} for it in items]
        total = int(root.findtext('.//totalCount') or 0)
        if len(rows) >= total or not items:
            return pd.DataFrame(rows), total
        page += 1

def main(sggs, start=(2018, 1), end=(2021, 12)):
    yms = [f'{y}{m:02d}' for y in range(start[0], end[0] + 1) for m in range(1, 13)
           if start <= (y, m) <= end]
    for sgg in sggs:
        for ym in yms:
            path = f'raw/{sgg}_{ym}.csv'
            if os.path.exists(path):
                continue
            df, total = month(sgg, ym)
            assert len(df) == total, (sgg, ym, len(df), total)
            df.to_csv(path, index=False, encoding='utf-8-sig')
            time.sleep(0.05)
        print(sgg, 'done', flush=True)

if __name__ == '__main__':
    main(sys.argv[1:] or ['11680', '11650', '11710'])
