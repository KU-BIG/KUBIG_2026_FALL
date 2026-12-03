"""Reopen every extracted file and reconcile it with the frozen input manifest."""
import collections,csv,hashlib,json,subprocess
from pathlib import Path
import numpy as np
P=Path("cellflux_jump/evaluation_design/expanded_manifest")
manifest=list(csv.DictReader((P/"image_manifest.csv").open()));download=json.loads((P/"download_report.json").read_text());budget=json.loads((P/"download_budget.json").read_text())
assert download["status"]=="complete" and download["found_images"]==440 and not download["missing_paths"]
assert download.get("zip_member_crc_verified") is True
assert budget["reserved_bytes"]<=16_000_000_000
assert hashlib.sha256((P/"image_manifest.csv").read_bytes()).hexdigest()==download["manifest_sha256"]
records={r["sample_id"]:r for r in download["images"]};assert len(records)==len(download["images"])==440
hash_groups=collections.defaultdict(list);channels=[];resolved=[];total=0;constant=[]
for row in manifest:
 r=records[row["sample_id"]]
 assert all(r[k]==row[k] for k in ["role","condition","plate","well","released_split","archive_suffix"])
 p=Path(r["path"]);b=p.read_bytes();assert len(b)==r["bytes"] and hashlib.sha256(b).hexdigest()==r["sha256"]
 a=np.load(p,allow_pickle=False);assert a.shape==(96,96,5) and a.dtype==np.uint8 and np.isfinite(a).all()
 total+=len(b);hash_groups[r["sha256"]].append(row["sample_id"])
 for c in range(5):
  x=a[:,:,c];isconstant=int(x.min())==int(x.max())
  if isconstant:constant.append({"sample_id":row["sample_id"],"channel":c,"value":int(x.min())})
  channels.append({"sample_id":row["sample_id"],"role":row["role"],"condition":row["condition"],"plate":row["plate"],"channel":c,"min":int(x.min()),"max":int(x.max()),"mean":float(x.mean()),"std":float(x.std()),"zero_fraction":float((x==0).mean()),"saturated_fraction":float((x==255).mean()),"constant_flag":isconstant})
 resolved.append(dict(row,verified_path=str(p.resolve()),sha256=r["sha256"],bytes=len(b),file_integrity_status="passed",biological_image_qc_status="pending_review"))
assert len(list((P/"assets/images").rglob("*.npy")))==440
counts=collections.Counter((r["condition"],r["plate"]) for r in manifest if r["role"]=="real")
assert len(counts)==20 and set(counts.values())=={20}
assert sum(r["role"]=="control" for r in manifest)==40
for name,rows in [("acquired_image_manifest.csv",resolved),("image_channel_qc.csv",channels)]:
 with (P/name).open("w",newline="") as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator=chr(10));w.writeheader();w.writerows(rows)
ignored=subprocess.run(["git","check-ignore","-q",download["images"][0]["path"]]).returncode==0;assert ignored
report={"status":"passed","images":440,"real":400,"controls":40,"shape":[96,96,5],"dtype":"uint8","stored_bytes":total,"budget_reserved_bytes":budget["reserved_bytes"],"missing":0,"sha256_rechecks_passed":440,"constant_channel_flags":constant,"duplicate_content_groups":[v for v in hash_groups.values() if len(v)>1],"assets_ignored_by_git":ignored,"source_archive_crc_verified":False,"zip_member_crc_verified":True,"biological_qc_complete":False,"assay_annotations_complete":False,"segmentation_checked":False,"generation_ready":False,"gpu_used":False,"note":"Integrity pass is not biological image quality approval. Constant channels are flags, not automatic exclusions."}
(P/"acquisition_validation.json").write_text(json.dumps(report,indent=2)+chr(10));print("ACQUISITION_VERIFIED",{k:report[k] for k in ["images","stored_bytes","budget_reserved_bytes","missing","generation_ready"]});print("QC_FLAGS",len(constant),"constant channels",len(report["duplicate_content_groups"]),"duplicate groups")
