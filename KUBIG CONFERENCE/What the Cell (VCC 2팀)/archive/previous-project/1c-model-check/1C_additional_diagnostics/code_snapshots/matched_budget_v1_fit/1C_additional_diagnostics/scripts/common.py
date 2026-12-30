import os,sys,json,hashlib,copy,time,signal
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parent
sys.dont_write_bytecode=True
os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(ROOT/'cache/mpl'),XDG_CACHE_HOME=str(ROOT/'cache'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(REPO/'1A_bayesdag_extension/scripts'))
import bayesdag_extension as b
from inspect_initial import restore_predictor
import numpy as np
import pandas as pd
import torch
GENES=list('ABCD');CONDITIONS=list('ABCD')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=lambda v:v.item() if hasattr(v,'item') else str(v)))
def direction(x,t):return np.where(abs(x)<=t,'near_zero',np.where(x>0,'up','down'))
class CountedModel(b.ConditionalInterventionBayesDAG):
    def _posterior_p_sample(self,*args,**kw):
        self.p_calls=getattr(self,'p_calls',0)+1
        return super()._posterior_p_sample(*args,**kw)
    def _train_helper_network(self,*args,**kw):
        self.helper_calls=getattr(self,'helper_calls',0)+1
        return super()._train_helper_network(*args,**kw)
    def _posterior_weights_sample(self,*args,**kw):
        self.weight_calls=getattr(self,'weight_calls',0)+1
        result=super()._posterior_weights_sample(*args,**kw)
        if self.weight_calls==512:self.prefix512_digest=b.model_digest(self)
        return result
b.ConditionalInterventionBayesDAG=CountedModel

def data_for(seed,c):
    lab=b.load_scm();base=lab(n_cells=128,seed=seed).values
    val=lab(n_cells=c['validation_rows'],seed=seed+10000).values
    extra=lab(n_cells=96,seed=seed+11000).values
    interventions=[];masks=[]
    for target in c['intervention_targets']:
        j=GENES.index(target);x=lab(n_cells=32,seed=seed+12000+j,target=target,alpha=.5).values
        mask=np.zeros_like(x);mask[:,j]=1;assert (x[:,j]>0).all()
        interventions.append(x);masks.append(mask)
    zero=np.zeros_like(base)
    return base,val,{'A':(base,zero),'B':(base,zero),'C':(np.concatenate([base,extra]),np.zeros((224,4))),'D':(np.concatenate([base,*interventions]),np.concatenate([zero,*masks]))}

def posterior(model,seed,c):
    original=b.model_digest(model);candidate=copy.deepcopy(model)
    torch.manual_seed(seed+30000);np.random.seed(seed+30000)
    p0,w0,h0=candidate.p_steps,candidate.weights_steps,candidate.helper_calls
    weighted,params,buffers=candidate.get_weighted_adj_matrix(samples=c['graphs'])
    dist=candidate.likelihoods['continuous'];mean=dist.mean_base.detach();scale=dist.logscale_base.detach().exp()
    eps=torch.tensor(np.random.default_rng(seed+31000).normal(size=(c['graphs']*c['cells_per_graph'],4)),dtype=torch.float32)
    # Match native GaussianBase.sample's sample-major, then chain-major flattening.
    expanded_mean=mean.repeat((len(eps)//len(mean),1)) if mean.ndim==2 else mean
    expanded_scale=scale.repeat((len(eps)//len(scale),1)) if scale.ndim==2 else scale
    noise=(eps*expanded_scale+expanded_mean).reshape(c['graphs'],c['cells_per_graph'],4)
    state={'weighted':weighted.detach().clone(),'params':tuple(p.detach().clone() for p in params),'buffers':tuple(p.detach().clone() for p in buffers),'noise':noise,'seed':seed+30000,'standard_noise':eps,'base_mean':mean,'base_scale':scale}
    assert original==b.model_digest(model)
    counts={'posterior_p_updates':candidate.p_steps-p0,'posterior_weight_updates':candidate.weights_steps-w0,'posterior_helper_updates':candidate.helper_calls-h0,'posterior_rows_per_update':min(500,len(model.train_data))}
    assert counts['posterior_p_updates']==counts['posterior_weight_updates']==2 and counts['posterior_helper_updates']==0
    return state,counts

def summarize(frame,c):
    rows=[]
    for (seed,condition),g in frame[frame.included].groupby(['seed','condition'],sort=False):
        rmse=float(np.sqrt(np.mean((g.predicted_change-g.true_change)**2)));z=float(np.sqrt(np.mean(g.true_change**2)))
        active=g.true_direction!='near_zero';near=~active
        rows.append(dict(seed=seed,condition=condition,rmse=rmse,zero_rmse=z,ratio_to_zero=rmse/z if z>1e-8 else np.nan,active_correct=int((g.loc[active,'true_direction']==g.loc[active,'predicted_direction']).sum()),active_count=int(active.sum()),false_effects=int((g.loc[near,'predicted_direction']!='near_zero').sum()),near_count=int(near.sum())))
    return pd.DataFrame(rows)

def decision(m,c):
    pivot=m.pivot(index='seed',columns='condition',values='rmse');comparisons={}
    for old,new in [('A','B'),('B','C'),('C','D')]:
        ratio=float(pivot[new].mean()/pivot[old].mean()) if pivot[old].mean()>1e-8 else None
        wins=int((pivot[new]<pivot[old]).sum());losses=int((pivot[new]>pivot[old]).sum())
        verdict='일관된 개선 근거' if ratio is not None and ratio<=1-c['comparison_min_relative_improvement'] and wins==3 else ('일관된 악화 근거' if ratio is not None and ratio>=1+c['comparison_min_relative_improvement'] and losses==3 else '혼합/판단 유보')
        comparisons[old+'→'+new]=dict(ratio=ratio,seed_wins=wins,verdict=verdict)
    d=m[m.condition=='D'];ratio=float(d.rmse.mean()/d.zero_rmse.mean());wins=int((d.rmse<d.zero_rmse).sum());fp=float(d.false_effects.sum()/d.near_count.sum())
    verdict='채택 후보' if ratio<=c['candidate_max_ratio_to_zero'] and wins==3 and d.active_correct.sum()==3 and fp<=c['candidate_max_false_effect_rate'] else ('보류' if ratio>=1 or wins<=1 else '추가 확인 필요')
    return dict(comparisons=comparisons,predeclared_D_verdict=verdict,D_ratio_to_zero=ratio,D_seed_wins=wins,D_active_direction_correct=int(d.active_correct.sum()),D_false_effect_rate=fp)
