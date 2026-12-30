"""Combine C and B on condition and plate without counting plates as compounds."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

KEYS=["condition","plate"]
BIO={"direction_cosine":1,"magnitude_error":-1,"feature_agreement":1,"moa_consistency":1}


def rankcorr(x,y):
    if len(x)<3 or np.unique(x).size<2 or np.unique(y).size<2:
        return np.nan
    return float(spearmanr(x,y).statistic)


def compare(score_file,b_file,out):
    c=pd.read_csv(score_file,dtype={k:str for k in KEYS})
    b=pd.read_csv(b_file,dtype={k:str for k in KEYS})
    if set(BIO)-{"moa_consistency"}-set(b):
        raise ValueError("B file must contain direction_cosine, magnitude_error, feature_agreement")
    if "moa_consistency" not in b:
        b["moa_consistency"]=np.nan
    for col in BIO:
        b[col]=pd.to_numeric(b[col],errors="raise")
    if b.duplicated(KEYS).any() or c.duplicated(KEYS).any():
        raise ValueError("Expected unique condition/plate keys")
    if set(zip(b.condition,b.plate))-set(zip(c.condition,c.plate)):
        raise ValueError("B contains keys outside the C handoff")
    df=c.merge(b[KEYS+list(BIO)],on=KEYS,how="left",validate="one_to_one")
    out.mkdir(parents=True,exist_ok=True)
    df.to_csv(out/"B_C_merged.csv",index=False)
    records,discord=[],[]
    for image_metric in ["fid","kid"]:
        for bio,direction in BIO.items():
            paired=df.dropna(subset=[bio,image_metric]).copy()
            nplates=df.plate.nunique()
            complete=paired.groupby("condition").filter(lambda x: len(x)==nplates)
            avg=complete.groupby(["condition","condition_group"])[[image_metric,bio]].mean().reset_index()
            # Each condition has equal weight. The image metric here is
            # mean within-plate distance, not FID on pooled images.
            for section,part in [("plate_mean",avg)]+[(f"plate={p}",x) for p,x in paired.groupby("plate")]:
                for subgroup,data in [("all",part)]+list(part.groupby("condition_group")):
                    rho=rankcorr(data[image_metric], data[bio])
                    records.append(dict(scope=section,group=subgroup,image_metric=image_metric,bio_metric=bio,
                         n_compounds=len(data),raw_spearman=rho,quality_aligned_spearman=-direction*rho))
            if len(avg)<3:
                continue
            iq=(-avg[image_metric]).rank(pct=True)
            bq=(direction*avg[bio]).rank(pct=True)
            temp=pd.DataFrame(dict(condition=avg.condition,condition_group=avg.condition_group,
                   image_metric=image_metric,bio_metric=bio,image_quality_rank=iq,
                   bio_quality_rank=bq,signed_rank_gap=iq-bq))
            temp["absolute_rank_gap"]=abs(temp.signed_rank_gap)
            discord.append(temp)
            fig,ax=plt.subplots(figsize=(7.6,4.7),layout="constrained")
            for group,sub in avg.groupby("condition_group"):
                strong = group == "above_both"
                ax.scatter(sub[image_metric], sub[bio], label=str(group),
                           marker="o" if strong else "s", edgecolor="black",
                           facecolor="black" if strong else "white")
            for row in avg.to_dict("records"):
                ax.annotate(str(row["condition"]),(row[image_metric],row[bio]),xytext=(3,3),
                        textcoords="offset points",fontsize=7)
            ax.set(xlabel=image_metric.upper()+" (plate mean)",ylabel=bio)
            ax.legend(frameon=False)
            fig.savefig(out/f"scatter_{image_metric}_{bio}.png",dpi=160)
            plt.close(fig)
    pd.DataFrame(records).to_csv(out/"spearman.csv",index=False)
    if discord:
        pd.concat(discord).sort_values("absolute_rank_gap",ascending=False).to_csv(out/"rank_disagreements.csv",index=False)
    print(f"Joined {len(c)} rows. Direction similarity available for {df.direction_cosine.notna().sum()}.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("score_csv",type=Path)
    p.add_argument("b_csv",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    compare(a.score_csv,a.b_csv,a.out)
