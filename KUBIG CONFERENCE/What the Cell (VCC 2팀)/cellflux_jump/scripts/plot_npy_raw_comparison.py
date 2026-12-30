import json,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P=Path(sys.argv[1]) if len(sys.argv)>1 else Path("cellflux_jump/evaluation_design/npy_raw_comparison")
m=json.loads((P/"source_manifest.json").read_text())
s=json.loads((P/"spatial_match_summary.json").read_text())
t=np.load(m["npy_path"],allow_pickle=False)
r=np.load(P/"raw/best_diagnostic_crop_float32.npy",allow_pickle=False)
b=s["best"];labels={1:"Mito",2:"AGP",3:"RNA",4:"ER",5:"DNA"}
fig,axes=plt.subplots(2,5,figsize=(13,6))
metrics=[]
for c,ch in enumerate(b["npy_to_raw_channels"]):
    raw=r[:,:,ch-1]
    axes[0,c].imshow(t[:,:,c],cmap="gray",vmin=0,vmax=255)
    axes[0,c].set_title(f"NPY ch{c}: {labels[ch]}")
    lo,hi=np.percentile(raw,[1,99])
    axes[1,c].imshow(raw,cmap="gray",vmin=lo,vmax=hi)
    score=b["per_channel_spearman"][c]
    axes[1,c].set_title(f"Raw ch{ch}; rank r={score:.3f}")
    for ax in axes[:,c]:ax.set_xticks([]);ax.set_yticks([])
    metrics.append({"npy_channel":c,"raw_channel":ch,"label_inferred":labels[ch],"npy_range":[int(t[:,:,c].min()),int(t[:,:,c].max())],"raw_crop_range":[float(raw.min()),float(raw.max())],"spearman":b["per_channel_spearman"][c]})
axes[0,0].set_ylabel("Released uint8 NPY")
axes[1,0].set_ylabel("Raw crop, display only")
fig.suptitle(m["sample_key"]+" | "+b["object_type"]+" "+str(b["object_number"])+" | "+str(b["crop_size"])+" to 96 pixels"+chr(10)+"Top: fixed 0-255 display. Bottom: per-channel p1-p99 display; NOT model preprocessing.")
fig.tight_layout();fig.savefig(P/"npy_raw_channel_comparison.png",dpi=150);plt.close(fig)
(P/"channel_comparison.json").write_text(json.dumps(metrics,indent=2)+chr(10))
print("COMPARISON_PLOT_SAVED")
