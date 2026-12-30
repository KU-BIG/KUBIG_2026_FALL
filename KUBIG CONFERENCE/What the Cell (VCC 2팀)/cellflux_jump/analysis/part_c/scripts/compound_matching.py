"""Exploratory label check within each five-compound response group."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from score import Scores

def run(root):
    a=pd.read_csv(root/"image_audit.csv", dtype={"image_id":str})
    with np.load(root/"inception_features.npz",allow_pickle=False) as z:
        np.testing.assert_array_equal(z["image_id"],a.image_id.astype(str))
        score=Scores(z["features"])
    rows=[]
    for group,data in a[a.role!="control"].groupby("condition_group"):
        for scope,part in [("pooled",data),*data.groupby("plate")]:
            compounds=sorted(part.condition.unique())
            for source,sg in part[part.role=="real"].groupby("condition"):
                for target,tg in part[part.role=="generated"].groupby("condition"):
                    fid,kid=score(sg.index,tg.index)
                    rows.append(dict(condition_group=group,scope=scope,real_condition=source,generated_condition=target,
                        fid=fid,kid=kid,same=source==target))
    pairs=pd.DataFrame(rows)
    pairs.to_csv(root/"compound_matching_distances.csv",index=False)
    results=[]
    for (group,scope),d in pairs.groupby(["condition_group","scope"]):
        for metric in ("fid","kid"):
            t=d.pivot(index="real_condition",columns="generated_condition",values=metric).sort_index()
            m=t.loc[:,t.index].to_numpy()
            n=len(m)
            identity=np.diag(m)
            alternatives=np.array([np.mean(m[np.arange(n),ix]) for ix in itertools.permutations(range(n))])
            correct=np.count_nonzero(np.argmin(m,axis=1)==np.arange(n))
            results.append(dict(group=group,scope=scope,metric=metric,n=n,correct_nearest=correct,
                 diagonal_mean=identity.mean(),offdiagonal_mean=m[~np.eye(n,dtype=bool)].mean(),
                 assignments=len(alternatives),assignments_at_least_as_close=int((alternatives<=identity.mean()+1e-12).sum())))
    pd.DataFrame(results).to_csv(root/"compound_matching_summary.csv",index=False)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("results",type=Path)
    with threadpool_limits(1):
        run(p.parse_args().results)
