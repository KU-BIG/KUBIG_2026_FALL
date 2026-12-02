import json,urllib.request,urllib.parse,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from compare_npy_to_raw import ranknorm
ROOT=Path("cellflux_jump/evaluation_design")
result=[];listing=[]
for folder in ["npy_raw_comparison","npy_raw_comparison_plate12"]:
    p=ROOT/folder;m=json.loads((p/"source_manifest.json").read_text());s=json.loads((p/"spatial_match_summary.json").read_text());t=np.load(m["npy_path"],allow_pickle=False);r=np.load(p/"raw/best_diagnostic_crop_float32.npy",allow_pickle=False)
    metrics=[]
    for c,ch in enumerate(s["best"]["npy_to_raw_channels"]):
        y=t[:,:,c].ravel();x=r[:,:,ch-1].ravel();mask=(y>0)&(y<255)
        metrics.append({"npy_channel":c,"raw_channel":ch,"zero_fraction":float((y==0).mean()),"saturated_fraction":float((y==255).mean()),"npy_p1_p50_p99":np.percentile(y,[1,50,99]).tolist(),"all_pixel_spearman":float(ranknorm(x)@ranknorm(y)),"nonzero_nonsaturated_pixels":int(mask.sum()),"conditional_spearman":float(ranknorm(x[mask])@ranknorm(y[mask])) if mask.sum()>2 else None})
    result.append({"sample_key":m["sample_key"],"metrics":metrics})
    plate=m["sample_key"].split("_")[0]
    prefix=f"cpg0000-jump-pilot/source_4/images/2020_11_04_CPJUMP1/illum/{plate}/"
    u="https://cellpainting-gallery.s3.amazonaws.com/?"+urllib.parse.urlencode({"list-type":2,"prefix":prefix})
    root=ET.fromstring(urllib.request.urlopen(u,timeout=30).read());assert root.findtext("{*}IsTruncated")=="false"
    objects=[{"key":x.findtext("{*}Key"),"bytes":int(x.findtext("{*}Size"))} for x in root.findall("{*}Contents")]
    listing.append({"plate":plate,"listing_url":u,"objects":objects,"downloaded":False,"equivalence_to_IMPA_flatfield_verified":False})
report={"cases":result,"illumination_listing":listing,"note":"Conditional correlations select pixels using target intensity and are descriptive only; they do not establish the cause of differences or preprocessing equivalence."}
(ROOT/"npy_raw_comparison_plate12/brightness_audit.json").write_text(json.dumps(report,indent=2)+chr(10))
for case in result:print(case["sample_key"],[(x["npy_channel"],round(x["zero_fraction"],3),round(x["all_pixel_spearman"],3),round(x["conditional_spearman"],3)) for x in case["metrics"]])
for l in listing:print("ILLUM",l["plate"],[(Path(x["key"]).name,x["bytes"]) for x in l["objects"]])
