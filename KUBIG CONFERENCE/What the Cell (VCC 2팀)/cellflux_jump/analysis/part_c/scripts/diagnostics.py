"""Summarise the C-part scores and test unchanged-DMSO and low-signal sensitivity."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from score import Scores

def run(root, repeats=200, seed=42):
    tab=pd.read_csv(root/"image_audit.csv",dtype={"image_id":str,"control_sample_id":str})
    with np.load(root/"inception_features.npz",allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["image_id"],tab.image_id.to_numpy(dtype=str))
        score=Scores(archive["features"])
    reported=tab.loc[tab.role=="generated","low_generated_signal"].astype(str).str.strip().str.lower().eq("true")
    observed=tab.loc[reported.index,"low_empirical"].astype(str).str.lower().eq("true")
    assert (reported==observed).all()
    controls=tab[tab.role=="control"]
    t=tab[tab.role!="control"]
    groupcols=["role","condition","plate"]
    bright=tab.groupby(groupcols,dropna=False).pixel_mean_5ch.agg(["min","median","mean","max",lambda x:(x<5).sum()]).reset_index()
    bright.columns=groupcols+["minimum","median","mean","maximum","n_lt5"]
    bright.to_csv(root/"brightness_qc.csv",index=False)
    main=pd.read_csv(root/"condition_scores.csv")
    cp=pd.read_csv(root/"condition_plate_scores.csv")
    bline,checks,rhos=[],[],[]
    pooled=score(t[t.role=="real"].index,t[t.role=="generated"].index)
    pd.DataFrame([dict(n_real=400,n_generated=400,pooled_fid=pooled[0],pooled_kid=pooled[1])]).to_csv(root/"pooled_scores.csv",index=False)
    for ci,(cond,group) in enumerate(t.groupby("condition")):
        buckets=[]
        for plate,g in group.groupby("plate"):
            real=g[g.role=="real"].sort_values("image_id")
            gen=g[g.role=="generated"].sort_values("control_sample_id")
            ctrl=controls[controls.plate==plate].sort_values("image_id")
            np.testing.assert_array_equal(gen.control_sample_id.to_numpy(),ctrl.image_id.to_numpy())
            buckets.append((real.index.to_numpy(),gen.index.to_numpy(),gen.index[~gen.low_empirical].to_numpy(),ctrl.index.to_numpy()))
            base=score(real.index,ctrl.index)
            model=score(real.index,gen.index)
            bline.append(dict(condition=cond,scope=plate,n_real=len(real),n_generated=len(gen),n_control=len(ctrl),
                fid=model[0],dmso_fid=base[0],fid_gain=base[0]-model[0],kid=model[1],dmso_kid=base[1],kid_gain=base[1]-model[1]))
        r,all_gen,high,ctrl=map(np.concatenate,zip(*buckets))
        base=score(r,ctrl)
        model=score(r,all_gen)
        bline.append(dict(condition=cond,scope="pooled",n_real=len(r),n_generated=len(all_gen),n_control=len(ctrl),
                fid=model[0],dmso_fid=base[0],fid_gain=base[0]-model[0],kid=model[1],dmso_kid=base[1],kid_gain=base[1]-model[1]))
        if len(high)==len(all_gen):
            continue
        # Compare at identical real n and real indices. Per-plate n equals
        # the number of retained generated crops on that plate.
        rng=np.random.default_rng(np.random.SeedSequence([seed,ci,4]))
        samples=[]
        for i in range(repeats):
            keep_real=np.concatenate([rng.choice(a,len(h),replace=False) for a,b,h,c in buckets])
            any_gen=np.concatenate([rng.choice(b,len(h),replace=False) for a,b,h,c in buckets])
            any_scores=score(keep_real,any_gen)
            kept_scores=score(keep_real,high)
            samples.append([*any_scores,*kept_scores])
        s=np.array(samples)
        for j,m in enumerate(["fid","kid"]):
            d=s[:,j]-s[:,j+2]
            lo,median,hi=np.quantile(d,[.025,.5,.975])
            checks.append(dict(condition=cond,metric=m,n_per_role=len(high),
                retained_per_plate="|".join(str(len(h)) for _,_,h,_ in buckets),
                main_full=model[j],matched_random_median=np.median(s[:,j]),matched_nonlow_median=np.median(s[:,j+2]),
                random_minus_nonlow_median=median,random_minus_nonlow_p025=lo,random_minus_nonlow_p975=hi,repeats=repeats))
    pd.DataFrame(bline).to_csv(root/"dmso_baseline.csv",index=False)
    pd.DataFrame(checks).to_csv(root/"low_signal_sensitivity.csv",index=False)
    for label,pcl in [("all",cp),*cp.groupby("condition_group")]:
        for metric in ["fid","kid"]:
            w=pcl.pivot(index="condition",columns="plate",values=metric)
            rhos.append(dict(group=label,association=metric+"_between_plates",n=len(w),rho=spearmanr(w.iloc[:,0],w.iloc[:,1]).statistic))
    for label,data in [("all",main),*main.groupby("condition_group")]:
        rhos.append(dict(group=label,association="fid_vs_kid",n=len(data),rho=spearmanr(data.fid,data.kid).statistic))
    pd.DataFrame(rhos).to_csv(root/"rank_correlations.csv",index=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",type=Path)
    o=p.parse_args()
    with threadpool_limits(1):
        run(o.results)
