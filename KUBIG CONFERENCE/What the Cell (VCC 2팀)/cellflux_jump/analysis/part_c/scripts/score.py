"""Evaluate the CellFlux B/C handoff ZIP or an extracted directory."""
import argparse
import hashlib
import io
import json
import os
import zipfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

SEED = 42
WEIGHTS_SHA = "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2"
KEYS = ["condition", "plate"]


def checked_path(name):
    p = PurePosixPath(str(name).replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts:
        raise ValueError(f"Unexpected relative image path: {name}")
    return str(p)


def read_handoff(source):
    with ExitStack() as stack:
        if source.is_dir():
            paths = list(source.rglob("analysis_image_manifest.csv"))
            if len(paths) != 1:
                raise ValueError(f"Expected one manifest, found {len(paths)}")
            manifest = paths[0]
            read_bytes = lambda path: (manifest.parent / checked_path(path)).read_bytes()
            table = pd.read_csv(manifest, dtype=str, keep_default_na=False)
        else:
            archive = stack.enter_context(zipfile.ZipFile(source))
            paths = [p for p in archive.namelist()
                     if PurePosixPath(p).name == "analysis_image_manifest.csv" and "__MACOSX" not in p]
            if len(paths) != 1 or len(set(archive.namelist())) != len(archive.namelist()):
                raise ValueError("Need one manifest and unambiguous archive members")
            base = PurePosixPath(paths[0]).parent
            read_bytes = lambda path: archive.read(str(base / checked_path(path)))
            table = pd.read_csv(io.BytesIO(archive.read(paths[0])), dtype=str, keep_default_na=False)
        required = {"role", "image_id", "image_path", "sha256", "condition", "condition_group",
                    "plate", "well", "control_sample_id", "released_split", "low_generated_signal"}
        if not required.issubset(table):
            raise ValueError(f"Missing columns: {sorted(required-set(table))}")
        table["role"] = table.role.str.lower().str.strip()
        if table.role.value_counts().to_dict() != {"real": 400, "generated": 400, "control": 40}:
            raise ValueError(f"Unexpected handoff counts: {table.role.value_counts().to_dict()}")
        if table.image_id.duplicated().any() or table.image_path.duplicated().any():
            raise ValueError("Duplicate image ID or path")
        if (table[["plate","well","image_id"]]=="").any().any():
            raise ValueError("Missing plate, well or image ID")
        treated = table[table.role != "control"]
        counts = treated.groupby(["condition","plate","role"]).size()
        if len(counts) != 40 or not (counts == 20).all() or treated.condition.nunique()!=10 or treated.plate.nunique()!=2:
            raise ValueError("Expected a complete 10-condition x 2-plate design")
        if treated.groupby("condition").condition_group.nunique().max()!=1:
            raise ValueError("Inconsistent strength label")
        control = table[table.role=="control"].set_index("image_id")
        for (_,plate), group in table[table.role=="generated"].groupby(KEYS):
            refs=group.control_sample_id
            if set(refs) != set(control.index[control.plate==plate]) or refs.duplicated().any():
                raise ValueError(f"Shared DMSO mapping does not match on {plate}")
            if list(control.loc[refs,"well"]) != list(group.well):
                raise ValueError("Input well assignment differs from DMSO metadata")
        images, means = [], []
        for row in table.itertuples():
            data = read_bytes(row.image_path)
            if hashlib.sha256(data).hexdigest() != row.sha256.lower():
                raise ValueError(f"SHA256 mismatch: {row.image_id}")
            a = np.load(io.BytesIO(data), allow_pickle=False)
            if a.dtype != np.uint8 or a.shape != (96, 96, 5):
                raise ValueError(f"Bad input array: {row.image_id}")
            images.append(np.ascontiguousarray(a[:, :, :3].transpose(2, 0, 1)))
            means.append(float(a.mean()))
    table["pixel_mean_5ch"] = means
    table["low_empirical"] = (table.role == "generated") & (table.pixel_mean_5ch < 5)
    return table, np.stack(images)


def embed(images, weights, device, batch):
    import torch
    from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3
    if weights and hashlib.sha256(weights.read_bytes()).hexdigest() != WEIGHTS_SHA:
        raise ValueError("Unexpected Inception weight checksum")
    torch.set_num_threads(min(os.cpu_count() or 1, 4))
    net = FeatureExtractorInceptionV3("inception-v3-compat", ["2048"],
             feature_extractor_weights_path=str(weights) if weights else None).eval().to(device)
    output = []
    with torch.inference_mode():
        for i in range(0, len(images), batch):
            chunk = torch.from_numpy(images[i:i+batch]).to(device)
            output.append(net(chunk)[0].flatten(1).cpu().numpy())
    return np.vstack(output)


class Scores:
    """FID with the exact low-rank Bures identity and unbiased cubic KID."""
    def __init__(self, features):
        f=np.asarray(features, dtype=np.float64)
        self.gram=f @ f.T
        self.kernel=(1+self.gram/f.shape[1])**3

    def __call__(self, a, b):
        if min(len(a),len(b))<2:
            raise ValueError("Each distribution needs at least two images")
        aa=np.ix_(a,a)
        bb=np.ix_(b,b)
        ab=np.ix_(a,b)
        x,y,z=self.gram[aa],self.gram[bb],self.gram[ab]
        n,m=len(a),len(b)
        mean_sq=x.mean()+y.mean()-2*z.mean()
        tx=(np.trace(x)-n*x.mean())/(n-1)
        ty=(np.trace(y)-m*y.mean())/(m-1)
        cross=z-z.mean(0,keepdims=True)-z.mean(1,keepdims=True)+z.mean()
        trace_root=np.linalg.svd(cross,compute_uv=False).sum()/np.sqrt((n-1)*(m-1))
        k,l,h=self.kernel[aa],self.kernel[bb],self.kernel[ab]
        kid=(k.sum()-np.trace(k))/(n*(n-1))+(l.sum()-np.trace(l))/(m*(m-1))-2*h.mean()
        return max(0.,float(mean_sq+tx+ty-2*trace_root)),float(kid)


def centered_order(frame, key):
    return frame.sort_values(key, kind="stable").index.to_numpy()


def resample_wells(rows, role, rng):
    # Weight the sampled wells by their observed crop counts. For generated
    # images the groups are input-control wells, not biological replicates.
    clusters=[group.index.to_numpy() for _,group in rows[rows.role==role].groupby("well",sort=True)]
    pick=rng.integers(len(clusters),size=len(clusters))
    return np.concatenate([clusters[i] for i in pick])


def estimate(table, features, out, repeats, boot, seed):
    score=Scores(features)
    treated=table[table.role!="control"]
    plate_rows, compound_rows, sensitivity, intervals=[],[],[],[]
    shared=np.random.default_rng(seed)
    plate_order=sorted(treated.plate.unique())
    ctl_orders={(plate,k):[shared.permutation(20)[:k] for _ in range(repeats)]
                for plate in plate_order for k in (5,10,15)}
    for ci,(condition,group) in enumerate(treated.groupby("condition",sort=True)):
        buckets=[]
        label=group.condition_group.iloc[0]
        for pi,(plate,chunk) in enumerate(group.groupby("plate",sort=True)):
            real=chunk[chunk.role=="real"]
            gen=chunk[chunk.role=="generated"]
            a=centered_order(real,"image_id")
            b=centered_order(gen,"control_sample_id")
            fid,kid=score(a,b)
            plate_rows.append(dict(condition=condition,plate=plate,condition_group=label,
                n_real=len(a),n_generated=len(b),real_wells=real.well.nunique(),
                input_wells=gen.well.nunique(),low_generated_count=int(gen.low_empirical.sum()),
                real_train=int((real.released_split.str.lower()=="train").sum()),
                real_test=int((real.released_split.str.lower()=="test").sum()),excluded=0,fid=fid,kid=kid))
            buckets.append((plate,chunk,a,b))
        pooled_a=np.concatenate([a for _,_,a,_ in buckets])
        pooled_b=np.concatenate([b for _,_,_,b in buckets])
        fid,kid=score(pooled_a,pooled_b)
        compound_rows.append(dict(condition=condition,condition_group=label,n_real=len(pooled_a),
            n_generated=len(pooled_b),n_plates=len(buckets),low_generated_count=int(group.low_empirical.sum()),fid=fid,kid=kid))
        rng=np.random.default_rng(np.random.SeedSequence([seed,ci,1]))
        for k in (5,10,15):
            values=[]
            for rep in range(repeats):
                a=np.concatenate([rng.choice(a,k,replace=False) for _,_,a,_ in buckets])
                b=np.concatenate([b[ctl_orders[plate,k][rep]] for plate,_,_,b in buckets])
                values.append(score(a,b))
            v=np.array(values)
            for stat,arr in zip(("fid","kid"),v.T):
                lo,med,hi=np.quantile(arr,[.025,.5,.975])
                sensitivity.append(dict(condition=condition,metric=stat,n_per_role=2*k,
                    n_per_plate=k,repeats=repeats,p025=lo,median=med,p975=hi))
        # Fixed two plates, outer cluster = actual/source well within each plate.
        # Identical generator-side control-well draws are used across compounds.
        rng=np.random.default_rng(np.random.SeedSequence([seed,ci,2]))
        g_rng=np.random.default_rng(np.random.SeedSequence([seed,3]))
        nr=min(c[c.role=="real"].well.nunique() for _,c,_,_ in buckets)
        if nr>=2:
            reps=[]
            for rep in range(boot):
                a=np.concatenate([resample_wells(c,"real",rng) for _,c,_,_ in buckets])
                b=np.concatenate([resample_wells(c,"generated",g_rng) for _,c,_,_ in buckets])
                reps.append(score(a,b))
            q=np.quantile(reps,[.025,.975],axis=0)
        else:
            q=np.full((2,2),np.nan)
        intervals.append(dict(condition=condition,smallest_real_well_count=nr,
            usable=nr>=2,draws=boot if nr>=2 else 0,fid_lo=q[0,0],fid_hi=q[1,0],kid_lo=q[0,1],kid_hi=q[1,1]))
    perplate=pd.DataFrame(plate_rows)
    for name,rows in [("condition_plate_scores",perplate),("condition_scores",compound_rows),
                      ("subsample_variability",sensitivity),("conditional_well_bootstrap",intervals)]:
        pd.DataFrame(rows).to_csv(out/f"{name}.csv",index=False)
    keys=perplate[["condition","plate","condition_group"]].copy()
    for col in ["direction_cosine","magnitude_error","feature_agreement","moa_consistency"]:
        keys[col]=np.nan
    keys.to_csv(out/"B_input_template.csv",index=False)
    return perplate


def plot_plate(table,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plates=sorted(table.plate.unique())
    fig,axs=plt.subplots(1,2,figsize=(10,5),sharey=True,layout="constrained")
    order=table.groupby("condition").fid.mean().sort_values().index
    for ax,metric in zip(axs,["fid","kid"]):
        pivot=table.pivot(index="condition",columns="plate",values=metric).loc[order]
        for y,vals in enumerate(pivot.to_numpy()):
            ax.plot(vals,[y,y],color="0.65",lw=2,zorder=0)
        for plate,marker in zip(plates,["o","s"]):
            ax.scatter(pivot[plate],range(len(order)),label=plate,marker=marker,facecolor="white" if marker=="s" else "black",edgecolor="black",s=32)
        ax.set_yticks(range(len(order)),order)
        ax.set_xlabel(metric.upper()+" (lower = closer)")
        ax.spines[["top","right"]].set_visible(False)
    axs[1].legend(frameon=False)
    fig.savefig(out/"scores_by_plate.png",dpi=180)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("handoff",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--device",default="cpu")
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--repeats",type=int,default=200)
    p.add_argument("--bootstrap",type=int,default=500)
    p.add_argument("--seed",type=int,default=SEED)
    args=p.parse_args()
    if min(args.batch,args.repeats,args.bootstrap)<1: p.error("Counts must be positive")
    table,images=read_handoff(args.handoff)
    args.out.mkdir(parents=True,exist_ok=True)
    features=embed(images,args.weights,args.device,args.batch)
    if features.shape!=(len(table),2048) or not np.isfinite(features).all():
        raise ValueError("Unexpected Inception features")
    np.savez_compressed(args.out/"inception_features.npz", features=features, image_id=table.image_id.to_numpy(dtype=str))
    table.to_csv(args.out/"image_audit.csv",index=False)
    with threadpool_limits(limits=1):
        plate=estimate(table,features,args.out,args.repeats,args.bootstrap,args.seed)
    plot_plate(plate,args.out)
    import importlib.metadata as md
    info=dict(seed=args.seed,subsamples=args.repeats,bootstrap=args.bootstrap,channels=[0,1,2],
              included=len(table),feature_dimensions=2048,low_generated=int(table.low_empirical.sum()),
              counts=table.role.value_counts().to_dict(),exclusions=0,device=args.device,
              packages={k:md.version(k) for k in ("numpy","pandas","torch","torchvision","torch-fidelity")})
    (args.out/"run.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps(info,indent=2))

if __name__=="__main__":
    main()
