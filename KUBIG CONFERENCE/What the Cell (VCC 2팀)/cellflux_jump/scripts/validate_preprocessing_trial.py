import ast,hashlib,json,subprocess
from pathlib import Path
import numpy as np
P=Path("cellflux_jump/evaluation_design/preprocessing_feasibility")
a=json.loads((P/"illumination_assets.json").read_text());t=json.loads((P/"literal_transform_trial.json").read_text());z=json.loads((P/"archive_inventory.json").read_text());s=json.loads((P/"source_audit.json").read_text())
assert len(a)==10 and sum(x["bytes"] for x in a)==t["asset_bytes"]<50_000_000
for x in a:
 p=P/"assets"/Path(x["key"]).name;assert p.stat().st_size==x["bytes"] and hashlib.sha256(p.read_bytes()).hexdigest()==x["sha256"]
assert len(t["cases"])==2
for case in t["cases"]:
 output=np.load(P/"assets"/(case["sample_key"]+"_literal_trial.npy"),allow_pickle=False)
 assert output.shape==(96,96,5) and output.dtype==np.uint8 and (output==255).all()
 assert all(x["candidate_255_fraction"]==1 and x["spearman"] is None for x in case["metrics"])
for p in (P/"assets").iterdir():assert subprocess.run(["git","check-ignore","-q",str(p)]).returncode==0
assert z["metadata_bytes_read"]<2_000_000 and s["files_scanned"]==len(s["results"])
for f in ["audit_preprocessing_sources.py","inspect_impa_archive.py","trial_public_illumination.py"]:ast.parse((Path("cellflux_jump/scripts")/f).read_text())
assert (P/"README.md").stat().st_size>100
report={"artifact_validation":"passed","reproduction_trial":"failed_all_channels_saturated","production_approved":False,"target_fitting":False,"assets_ignored_by_git":True,"full_archive_downloaded":False,"gpu_used":False}
(P/"validation.json").write_text(json.dumps(report,indent=2)+chr(10));print("VALIDATED_NEGATIVE_RESULT",report)
