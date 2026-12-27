"""강남 3구 실거래를 읽어 가격대(6~9억, 9~15억, 15억 초과)를 붙이는 공통 함수."""
import glob, pandas as pd
def load():
    d = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob('raw/*.csv'))], ignore_index=True)
    d['price'] = d.dealAmount.str.replace(',', '').astype(float) / 1e4   # 억
    d['area'] = d.excluUseAr.astype(float)
    d['year'] = d.dealYear.astype(int); d['mon'] = d.dealMonth.astype(int)
    d['q'] = d.year.astype(str) + 'Q' + ((d.mon - 1) // 3 + 1).astype(str)
    d['age'] = d.year - d.buildYear.astype(int)
    d['floor'] = d.floor.astype(int)
    d['cancel'] = d.cdealType.fillna('').str.strip().ne('')
    d['gu'] = d.sggCd.map({'11680': '강남구', '11650': '서초구', '11710': '송파구'})
    d['band'] = pd.cut(d.price, [6, 9, 15, 1e4], labels=['6-9', '9-15', '15+'])  # (6,9], (9,15], (15,inf)
    return d
