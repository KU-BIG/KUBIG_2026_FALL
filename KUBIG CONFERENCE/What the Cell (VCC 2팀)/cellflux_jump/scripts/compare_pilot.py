"""Descriptive image QC for an unpaired, small CellFlux pilot; no efficacy claims."""
from pathlib import Path
import argparse, csv, hashlib, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run",type=Path,default=ROOT/"pilot_runtime/outputs/pilot12_first")
    ap.add_argument("--out",type=Path,default=ROOT/"pilot_runtime/comparison")
    args=ap.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
    run=json.loads((args.run/"run.json").read_text())
    assert run["status"]=="complete" and len(run["results"])==10
    rows=[]; diagnostics=[]; images=[]
    kinds=[("control","control_uint8.npy"),("generated","generated_uint8.npy"),("treated","real_uint8.npy")]
    for rec in run["results"]:
        key=rec["treated_SAMPLE_KEY"]; folder=args.run/key
        arrays={}
        for name,expected in rec["output_sha256"].items():
            f=folder/name
            assert hashlib.sha256(f.read_bytes()).hexdigest()==expected,str(f)
        for kind,name in kinds:
            a=np.load(folder/name,allow_pickle=False)
            assert a.shape==(96,96,5) and a.dtype==np.uint8
            arrays[kind]=a
            for c in range(5):
                x=a[:,:,c].astype(float)
                rows.append(dict(sample_key=key,drug=rec["CPD_NAME"],plate=rec["PLATE"],kind=kind,channel=c,mean=float(x.mean()),std=float(x.std()),p01=float(np.percentile(x,1)),p99=float(np.percentile(x,99)),zero_fraction=float((x==0).mean()),max_fraction=float((x==255).mean())))
        raw=np.load(folder/"generated_raw_float32.npy",allow_pickle=False)
        assert raw.shape==(96,96,5) and np.isfinite(raw).all()
        assert np.array_equal((np.clip(raw*.5+.5,0,1)*255).astype(np.uint8),arrays["generated"])
        diagnostics.append(dict(sample_key=key,drug=rec["CPD_NAME"],plate=rec["PLATE"],raw_below_minus1=float((raw < -1).mean()),raw_above_plus1=float((raw > 1).mean()),raw_min=float(raw.min()),raw_max=float(raw.max()),exact_copy_of_control=bool(np.array_equal(arrays["generated"],arrays["control"])),constant_channels=[c for c in range(5) if arrays["generated"][:,:,c].std()==0],generated_sha256=rec["output_sha256"]["generated_uint8.npy"]))
        images.append((rec,arrays))
        fig,axes=plt.subplots(3,5,figsize=(10,6.6))
        for i,(kind,_) in enumerate(kinds):
            for c in range(5):
                ax=axes[i,c]; ax.imshow(arrays[kind][:,:,c],cmap="gray",vmin=0,vmax=255,interpolation="nearest")
                ax.set_xticks([]); ax.set_yticks([])
                if i==0: ax.set_title(f"Channel {c}")
                if c==0: ax.set_ylabel(kind)
        fig.suptitle(f"{rec['CPD_NAME']} | {key}\nFixed grayscale 0-255; independent cells; channel identities unresolved",fontsize=11)
        fig.tight_layout(); fig.savefig(out/(key+".png"),dpi=150); plt.close(fig)
    with (out/"channel_statistics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    summary=[]
    for kind,_ in kinds:
        for c in range(5):
            rs=[r for r in rows if r["kind"]==kind and r["channel"]==c]
            summary.append(dict(kind=kind,channel=c,median_mean=float(np.median([r["mean"] for r in rs])),median_std=float(np.median([r["std"] for r in rs])),median_zero_fraction=float(np.median([r["zero_fraction"] for r in rs])),median_max_fraction=float(np.median([r["max_fraction"] for r in rs]))))
    fig,axes=plt.subplots(10,3,figsize=(7,20))
    for i,(rec,arrays) in enumerate(images):
        for j,(kind,_) in enumerate(kinds):
            ax=axes[i,j]; ax.imshow(arrays[kind][:,:,0],cmap="gray",vmin=0,vmax=255,interpolation="nearest");ax.set_xticks([]);ax.set_yticks([])
            if i==0: ax.set_title(kind)
            if j==0: ax.set_ylabel(rec["CPD_NAME"]+"\n"+rec["PLATE"],fontsize=8)
    fig.suptitle("Pilot: channel 0, fixed 0-255 (not paired cells)",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.98));fig.savefig(out/"overview_channel0.png",dpi=120);plt.close(fig)
    report=dict(n_generated=10,n_unique_generated=len({d["generated_sha256"] for d in diagnostics}),n_unique_controls=len({r["control_SAMPLE_KEY"] for r in run["results"]}),constant_channel_count=sum(len(d["constant_channels"]) for d in diagnostics),exact_control_copies=sum(d["exact_copy_of_control"] for d in diagnostics),max_raw_clipped_fraction=max(d["raw_below_minus1"]+d["raw_above_plus1"] for d in diagnostics),channel_summary=summary,per_image=diagnostics,limitations=["10 generated samples, 5 drugs, 2 plates; 2 controls reused across conditions", "Control and treated are different cells; no paired reconstruction ground truth", "NPY channel identities unresolved; original index order preserved", "Descriptive QC only; no FID/KID, biological efficacy, or generalization conclusion"],versions=dict(python=sys.version.split()[0],numpy=np.__version__,matplotlib=matplotlib.__version__))
    (out/"comparison_summary.json").write_text(json.dumps(report,indent=2)+"\n")
    (out/"README.md").write_text("# Pilot image comparison\n\nFixed grayscale 0-255: each sample PNG has control/generated/treated rows and channels 0-4. overview_channel0.png shows all 10 cases for channel 0 only. channel_statistics.csv contains 150 channel-level rows. The control rows repeat two unique controls; do not treat them as ten independent controls. Raw clipping and exact-copy checks are in comparison_summary.json. No quality pass threshold or biological performance claim is made.\n\nReproduce: use the model environment with matplotlib==3.10.8 and run scripts/compare_pilot.py from any directory. This uses CPU only.\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ["channel_summary","per_image"]},indent=2))
    print("CHANNEL_SUMMARY",json.dumps(summary))
if __name__=="__main__": main()
