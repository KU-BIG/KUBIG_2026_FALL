"""Test a predeclared literal paper transform with public CP illumination assets.
No target fitting, no parameter search; diagnostic only, not production preprocessing.
"""
import hashlib,json,urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
from compare_npy_to_raw import ranknorm
ROOT=Path("cellflux_jump/evaluation_design");P=ROOT/"preprocessing_feasibility";assets=P/"assets";assets.mkdir(exist_ok=True)
audit=json.loads((ROOT/"npy_raw_comparison_plate12/brightness_audit.json").read_text())
labels={1:"Mito",2:"AGP",3:"RNA",4:"ER",5:"DNA"}
chosen=[]
for plate in audit["illumination_listing"]:
    for label in labels.values():
        found=[x for x in plate["objects"] if Path(x["key"]).name==plate["plate"]+"_Illum"+label+".npy"]
        assert len(found)==1;chosen.append(dict(found[0],plate=plate["plate"],label=label))
assert len(chosen)==10 and sum(x["bytes"] for x in chosen)<50_000_000
for x in chosen:
    p=assets/Path(x["key"]).name
    if not p.exists():
        with urllib.request.urlopen("https://cellpainting-gallery.s3.amazonaws.com/"+x["key"],timeout=30) as r:b=r.read(x["bytes"]+1)
        assert len(b)==x["bytes"];p.write_bytes(b)
    b=p.read_bytes();assert len(b)==x["bytes"];x["sha256"]=hashlib.sha256(b).hexdigest()
    a=np.load(p,allow_pickle=False);assert a.shape==(1080,1080) and np.isfinite(a).all() and (a>0).all()
    x.update(shape=list(a.shape),dtype=str(a.dtype),min=float(a.min()),median=float(np.median(a)),max=float(a.max()))
    print("ASSET",x["plate"],x["label"],x["min"],x["median"],x["max"],flush=True)
(P/"illumination_assets.json").write_text(json.dumps(chosen,indent=2)+chr(10))
results=[]
for folder in ["npy_raw_comparison","npy_raw_comparison_plate12"]:
    src=ROOT/folder;m=json.loads((src/"source_manifest.json").read_text());match=json.loads((src/"spatial_match_summary.json").read_text())["best"]
    target=np.load(m["npy_path"],allow_pickle=False);plate=m["sample_key"].split("_")[0]
    x,y=round(match["center_x"]),round(match["center_y"])
    output=[];metrics=[]
    for c,ch in enumerate(match["npy_to_raw_channels"]):
        rawkey=next(f["key"] for f in m["raw_files"] if f["key"].endswith(f"-ch{ch}sk1fk1fl1.tiff"))
        raw=np.asarray(Image.open(src/"raw"/Path(rawkey).name),dtype=np.float32)
        flat=np.load(assets/(plate+"_Illum"+labels[ch]+".npy"),allow_pickle=False)
        ratio=raw/flat
        log=np.minimum(np.log(np.maximum(ratio,1)),5)
        full=(log*(255/5)).astype(np.uint8)
        patch=full[y-128:y+128,x-128:x+128];assert patch.shape==(256,256)
        a=np.asarray(Image.fromarray(patch).resize((96,96),Image.Resampling.BILINEAR));output.append(a)
        ref=target[:,:,c].astype(np.float32);delta=a.astype(np.float32)-ref
        metrics.append({"npy_channel":c,"raw_channel":ch,"label":labels[ch],"raw_over_illum_p1_p50_p99":np.percentile(ratio,[1,50,99]).tolist(),"candidate_min":int(a.min()),"candidate_max":int(a.max()),"candidate_mean":float(a.mean()),"target_mean":float(ref.mean()),"mae_0_255":float(np.abs(delta).mean()),"exact_pixel_fraction":float((delta==0).mean()),"candidate_255_fraction":float((a==255).mean()),"spearman":float(ranknorm(a.ravel())@ranknorm(ref.ravel())) if a.std()>0 and ref.std()>0 else None})
    stack=np.stack(output,axis=-1);np.save(assets/(m["sample_key"]+"_literal_trial.npy"),stack)
    results.append({"sample_key":m["sample_key"],"source_folder":folder,"metrics":metrics})
report={"formula":"uint8(255/5 * min(log(max(raw / public_illum, 1)), 5)), then round(center), crop256 and PIL bilinear resize96","rescale_interpretation":"Fixed log interval [0,5]; no per-image minmax or learned gain","trial_predeclared":True,"target_fitting":False,"actual_IMPA_flatfield_equivalence_verified":False,"cases":results,"asset_bytes":sum(x["bytes"] for x in chosen)}
(P/"literal_transform_trial.json").write_text(json.dumps(report,indent=2)+chr(10))
for r in results:print("TRIAL",r["sample_key"],[(x["label"],round(x["mae_0_255"],2),round(x["candidate_255_fraction"],3)) for x in r["metrics"]])
