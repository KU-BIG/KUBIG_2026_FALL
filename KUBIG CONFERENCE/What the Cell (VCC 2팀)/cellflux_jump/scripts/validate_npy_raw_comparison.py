import csv,gzip,hashlib,io,json,urllib.request,ast
from pathlib import Path
P=Path("cellflux_jump/evaluation_design/npy_raw_comparison")
u="https://media.githubusercontent.com/media/carpenter-singh-lab/2024_Chandrasekaran_NatureMethods/main/load_data_csv/2020_11_04_CPJUMP1/BR00117011/load_data.csv.gz"
b=urllib.request.urlopen(u,timeout=30).read()
sha="715f646513655f52e2f479454bc5b9c5b2ed1095985c3d9bb9f4e680bd2b99c0"
assert len(b)==143326 and hashlib.sha256(b).hexdigest()==sha
rows=list(csv.DictReader(io.StringIO(gzip.decompress(b).decode())))
selected=[r for r in rows if r["Metadata_Plate"]=="BR00117011" and r["Metadata_Well"]=="I01" and int(r["Metadata_Site"])==5]
assert len(selected)==1
labels={"Mito":1,"AGP":2,"RNA":3,"ER":4,"DNA":5}
for label,ch in labels.items():assert selected[0]["FileName_Orig"+label]==f"r09c01f05p01-ch{ch}sk1fk1fl1.tiff"
m=json.loads((P/"source_manifest.json").read_text())
assert hashlib.sha256(Path(m["npy_path"]).read_bytes()).hexdigest()==m["npy_sha256"]
for r in m["raw_files"]:
    raw=(P/"raw"/Path(r["key"]).name).read_bytes()
    assert len(raw)==r["bytes"] and hashlib.sha256(raw).hexdigest()==r["sha256"]
s=json.loads((P/"spatial_match_summary.json").read_text())
c=json.loads((P/"spatial_match_candidates.json").read_text())
assert len(c)==s["candidate_count"] and s["best"]==c[0]
assert all(c[i]["mean_spearman"]>=c[i+1]["mean_spearman"] for i in range(len(c)-1))
for name in ["prepare_npy_raw_comparison.py","compare_npy_to_raw.py","plot_npy_raw_comparison.py","extract_site_coordinates.py"]:
    ast.parse((Path("cellflux_jump/scripts")/name).read_text())
report={"status":"passed","raw_channel_labels_verified_against_load_data":labels,"load_data_source":u,"load_data_sha256":sha,"site_row":selected[0],"hashes_unchanged":True,"ranking_consistent":True,"exact_preprocessing_verified":False,"generalization_beyond_one_image_verified":False}
(P/"validation.json").write_text(json.dumps(report,indent=2)+chr(10))
print("VALIDATED: channel labels, source hashes, ranking, script syntax")
