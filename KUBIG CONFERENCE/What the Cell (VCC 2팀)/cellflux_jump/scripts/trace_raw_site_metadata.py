import csv, gzip, hashlib, io, json, urllib.request
from pathlib import Path
base = Path("cellflux_jump")
out = base / "evaluation_design/raw_site_check"
repo = "carpenter-singh-lab/2024_Chandrasekaran_NatureMethods"
rel = "load_data_csv/2020_11_04_CPJUMP1/BR00117011/load_data.csv.gz"
u = "https://media.githubusercontent.com/media/" + repo + "/main/" + rel
b = urllib.request.urlopen(u, timeout=30).read()
expected = "715f646513655f52e2f479454bc5b9c5b2ed1095985c3d9bb9f4e680bd2b99c0"
assert len(b) == 143326 and hashlib.sha256(b).hexdigest() == expected
rows = list(csv.DictReader(io.StringIO(gzip.decompress(b).decode())))
site = [r for r in rows if r["Metadata_Plate"] == "BR00117011" and r["Metadata_Well"] == "I17" and int(r["Metadata_Site"]) == 1]
assert len(site) == 1
r = site[0]
files = {k:v for k,v in r.items() if k.startswith("FileName_")}
expected_channels = {"Mito":1,"AGP":2,"RNA":3,"ER":4,"DNA":5}
for label,ch in expected_channels.items():
    assert files["FileName_Orig"+label] == "r09c17f01p01-ch"+str(ch)+"sk1fk1fl1.tiff"
meta = list(csv.DictReader((base/"data/metadata/metadata_large_gene2vec_subset.csv").open()))
ids = [{"sample_key":x["SAMPLE_KEY"],"split":x["SPLIT"]} for x in meta if x["SAMPLE_KEY"].startswith("BR00117011_I17_1_")]
report = {"plate":"BR00117011","well":"I17","site":1,"source_url":u,"source_sha256":expected,"source_bytes":len(b),"source_rows":len(rows),"matched_site_rows":len(site),"site_metadata":r,"raw_channel_labels":expected_channels,"released_id_prefix_matches":ids,"released_metadata_fields":list(meta[0]),"cell_coordinates_available_in_checked_metadata":False,"raw_to_released_cell_mapping_verified":False,"npy_channel_order_verified":False,"sqlite_bytes":14693106688,"sqlite_downloaded":False,"note":"ID prefix is a candidate site link only; final integer has not been verified against CellProfiler ObjectNumber. Metadata_PositionX/Y describe image acquisition, not individual cell centers."}
(out/"coordinate_trace.json").write_text(json.dumps(report,indent=2)+chr(10))
text = """# 원본 site와 배포 이미지 ID 연결 조사

- ganetespib / BR00117011 / I17 / site 1에 대응하는 촬영 metadata 1행을 확인했다.
- 공식 load_data.csv.gz 143,326바이트의 SHA-256을 검증했다. 전체 3,456개 촬영 위치 중 해당 site를 선택했다.
- 원본 TIFF 채널명은 ch1=Mito, ch2=AGP, ch3=RNA, ch4=ER, ch5=DNA로 확인했다. 이는 배포 NPY의 채널 순서를 입증하지 않는다.
- 배포 metadata에서 BR00117011_I17_1_ 접두사에 대응하는 ID와 split은 coordinate_trace.json에 기록했다. 마지막 숫자와 CellProfiler ObjectNumber의 대응은 미확인이다.
- 촬영 metadata의 PositionX/Y는 촬영 위치이며 세포 중심 좌표가 아니다. 배포 metadata에도 세포 중심 좌표가 없다. 따라서 동일한 세포 crop을 재현했다는 결론을 내릴 수 없다.
- 공개 plate 단위 single-cell SQLite는 14,693,106,688바이트다. 이번 단계에서는 다운로드하지 않았다.

## 다음 단계

세포 중심 좌표를 확보하는 방법과 IMPA의 illumination correction / uint8 변환 / 256→96 resize 세부 구현을 확인해야 한다. 좌표를 얻더라도 전처리가 일치하지 않으면 기존 배포 NPY와 혼합 평가하지 않는다. 작은 좌표 export를 찾거나, 승인 후 SQLite에서 필요한 plate/well/site 좌표를 추출하는 경로를 검토한다.

이번 조사에서는 segmentation, crop 생성, GPU inference를 실행하지 않았다.
"""
(out/"COORDINATE_TRACE.md").write_text(text)
print(json.dumps({k:report[k] for k in ["matched_site_rows","raw_channel_labels","released_id_prefix_matches","raw_to_released_cell_mapping_verified"]},indent=2))
print("TRACE_SAVED")
