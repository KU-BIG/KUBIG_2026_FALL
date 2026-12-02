"""Exploratory spatial matching; not an exact preprocessing reproduction."""
import csv,itertools,json
from pathlib import Path
import numpy as np
from PIL import Image
P=Path("cellflux_jump/evaluation_design/npy_raw_comparison")
LABELS={1:"Mito",2:"AGP",3:"RNA",4:"ER",5:"DNA"}
def ranknorm(v):
    _,inv,counts=np.unique(v,return_inverse=True,return_counts=True)
    ranks=(np.cumsum(counts)-(counts+1)/2)[inv]
    ranks=ranks-ranks.mean();norm=np.linalg.norm(ranks)
    return ranks/norm if norm else ranks*0

def crop(raw,r,size):
    x,y=round(float(r["center_x"])),round(float(r["center_y"]))
    h=size//2
    if min(x-h,y-h)<0 or max(x+h,y+h)>1080:return None
    return np.stack([np.asarray(Image.fromarray(a[y-h:y+h,x-h:x+h].astype(np.float32)).resize((96,96),Image.Resampling.BILINEAR)) for a in raw],axis=-1)

def main(out=P,target_object=67):
    P=out
    manifest=json.loads((P/"source_manifest.json").read_text())
    target=np.load(manifest["npy_path"],allow_pickle=False)
    assert target.shape==(96,96,5) and target.dtype==np.uint8
    raw=[np.asarray(Image.open(P/"raw"/Path(next(x["key"] for x in manifest["raw_files"] if x["key"].endswith(f"-ch{c}sk1fk1fl1.tiff"))).name)) for c in range(1,6)]
    assert all(a.shape==(1080,1080) for a in raw)
    rows=list(csv.DictReader((P/"site_cell_centers.csv").open()))
    tn=np.stack([ranknorm(target[:,:,c].ravel()) for c in range(5)])
    perms=np.array(list(itertools.permutations(range(5))))
    results=[]
    for r in rows:
        for size in [96,256]:
            a=crop(raw,r,size)
            if a is None:continue
            rn=np.stack([ranknorm(a[:,:,c].ravel()) for c in range(5)])
            matrix=tn@rn.T
            vals=matrix[np.arange(5)[None,:],perms]
            best=int(np.argmax(vals.mean(axis=1)));perm=perms[best]
            results.append({"object_type":r["object_type"],"object_number":int(r["object_number"]),"center_x":float(r["center_x"]),"center_y":float(r["center_y"]),"crop_size":size,"mean_spearman":float(vals[best].mean()),"per_channel_spearman":vals[best].tolist(),"npy_to_raw_channels":(perm+1).tolist()})
    results.sort(key=lambda r:r["mean_spearman"],reverse=True)
    (P/"spatial_match_candidates.json").write_text(json.dumps(results,indent=2)+chr(10))
    best=results[0]
    selected=crop(raw,best,best["crop_size"])
    np.save(P/"raw/best_diagnostic_crop_float32.npy",selected)
    report={"sample_key":manifest["sample_key"],"candidate_count":len(results),"method":"Per-channel Spearman spatial correlation after round-to-nearest center and bilinear resize; maximize mean over 120 channel permutations; crop sizes 96 and 256; all available Cells/Nuclei centers with valid margins.","best":best,"best_other_object":next(r for r in results if r["object_number"]!=best["object_number"]),"best_96":next(r for r in results if r["crop_size"]==96),"best_256":next(r for r in results if r["crop_size"]==256),"target_object_best":next((r for r in results if r["object_number"]==target_object),None),"exact_preprocessing_verified":False,"global_channel_order_verified":False}
    (P/"spatial_match_summary.json").write_text(json.dumps(report,indent=2)+chr(10))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
