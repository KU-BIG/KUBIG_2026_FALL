"""OpenDART 원자료 수집. 응답 JSON을 가공 없이 data/raw/dart/ 에 저장 (이미 받은 파일은 건너뜀 → 중단 후 재실행 가능).

사용법:
  export DART_API_KEY=발급받은키
  python3 dart_collect.py corp    # 1) 회사코드 ↔ 종목코드 (1회 호출)
  python3 dart_collect.py multi   # 2) 주요계정 다중회사: 100개사/호출 → 전체 약 1,700회, 오늘 끝남
  python3 dart_collect.py full    # 3) 전체 재무제표(사업보고서, 연결): 회사×연도 1회씩, 한도 차면 멈춤 → 다음날 재실행
"""
import io, json, os, sys, time, zipfile, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
import pandas as pd

KEY = os.environ["DART_API_KEY"]  # export DART_API_KEY=... (키를 코드에 두지 않는다)
RAW = "data/raw/dart"
YEARS = range(2015, 2026)  # DART 재무 API는 2015 사업연도부터
REPORTS = {"11013": "Q1", "11012": "H1", "11014": "Q3", "11011": "FY"}


def get(endpoint, **params):
    url = f"https://opendart.fss.or.kr/api/{endpoint}?" + urllib.parse.urlencode({"crtfc_key": KEY, **params})
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read()


def save(path, payload):
    """JSON 응답 저장. 한도 초과(020)면 중단, 그 외 오류는 저장하지 않고 다음 실행에서 재시도."""
    d = json.loads(payload)
    if d["status"] == "020":
        sys.exit("일일 호출 한도 초과 → 내일 같은 명령으로 재실행하면 이어서 받음")
    if d["status"] not in ("000", "013"):  # 013 = 데이터 없음 (정상적인 빈 결과로 저장)
        print("skip", path, d["status"], d.get("message"))
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(d, f, ensure_ascii=False)


def corp():
    z = zipfile.ZipFile(io.BytesIO(get("corpCode.xml")))
    rows = [{c.tag: (c.text or "").strip() for c in e} for e in ET.fromstring(z.read("CORPCODE.xml"))]
    df = pd.DataFrame(rows)
    df = df[df.stock_code != ""]  # 상장(이력) 종목만
    os.makedirs(RAW, exist_ok=True)
    df.to_csv(f"{RAW}/corp_codes.csv", index=False)
    print(len(df), "개 상장사 →", f"{RAW}/corp_codes.csv")


def corp_codes():
    return pd.read_csv(f"{RAW}/corp_codes.csv", dtype=str).corp_code.tolist()


def multi():
    codes = corp_codes()
    for y in YEARS:
        for rc, name in REPORTS.items():
            for i in range(0, len(codes), 100):
                path = f"{RAW}/multi/{y}_{name}_{i // 100:03d}.json"
                if os.path.exists(path):
                    continue
                save(path, get("fnlttMultiAcnt.json", corp_code=",".join(codes[i:i + 100]), bsns_year=y, reprt_code=rc))
                time.sleep(0.1)
        print(y, "done")


def full():
    for y in YEARS:
        for c in corp_codes():
            path = f"{RAW}/full/{y}_FY/{c}.json"
            if os.path.exists(path):
                continue
            # shortcut: 연결(CFS)만 받음. 013(연결 없음) 회사는 나중에 OFS로 따로 받을 것
            save(path, get("fnlttSinglAcntAll.json", corp_code=c, bsns_year=y, reprt_code="11011", fs_div="CFS"))
            time.sleep(0.1)
        print(y, "done")


if __name__ == "__main__":
    {"corp": corp, "multi": multi, "full": full}[sys.argv[1]]()
