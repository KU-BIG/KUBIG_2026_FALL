import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parent
os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/mpl'))
os.environ.setdefault('XDG_CACHE_HOME',str(ROOT/'cache'))
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.path.insert(0,str(REPO/'1A_bayesdag_extension/scripts'))
import bayesdag_extension as b
from inspect_initial import restore_predictor
sys.path.insert(0,str(REPO/'1A_round1'))
import scm_candidate_experiment as reg
import numpy as np
import pandas as pd
import torch
from dataclasses import asdict

MODELS=['bayesdag','rbf_ridge_dag','zero_change'];GENES=list('ABCD')

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_reg(candidate,path):
    dump(path,{'parents':candidate['parents'],'row':candidate['row'],'models':[asdict(m) for m in candidate['models']]})

def restore_reg(path):
    obj=json.loads(path.read_text());models=[]
    for values in obj['models']:
        for k in ['input_location','input_scale','feature_location','feature_scale','coefficients','centers']:values[k]=np.array(values[k])
        values['parents']=tuple(values['parents']);models.append(reg.LocalModel(**values))
    return {'parents':tuple(tuple(x) for x in obj['parents']),'row':obj['row'],'models':tuple(models)}

def reg_config(c):
    r=c['regression']
    return reg.Config(n_observational=c['n_train']+c['n_validation'],n_train=c['n_train'],n_validation=c['n_validation'],
        n_evaluation=c['evaluation_cells'],max_parents=r['max_parents'],top_k=r['top_k'],ridge=r['ridge'],
        sigma_floor=r['sigma_floor'],rbf_centers=tuple(r['rbf_centers']),close_score_threshold=r['close_validation_nll'])

def classify(delta,threshold):
    return np.where(np.abs(delta)<=threshold,'near_zero',np.where(delta>0,'up','down'))

def aggregate(predictions,c):
    df=predictions[predictions.included].copy();rows=[]
    for (seed,target,model),g in df.groupby(['seed','target','model'],sort=False):
        err=float(np.sqrt(np.mean((g.predicted_change-g.true_change)**2)))
        zero=float(np.sqrt(np.mean(g.true_change**2)))
        active=g.true_direction!='near_zero';near=~active
        rows.append({'seed':seed,'target':target,'model':model,'rmse':err,'zero_rmse':zero,
            'ratio_to_zero':err/zero if zero>c['zero_denominator_epsilon'] else np.nan,
            'true_active_coordinates':int(active.sum()),'near_zero_coordinates':int(near.sum()),
            'active_direction_correct':int((g.loc[active,'predicted_direction']==g.loc[active,'true_direction']).sum()),
            'near_zero_false_effects':int((g.loc[near,'predicted_direction']!='near_zero').sum())})
    return pd.DataFrame(rows)

def decide(metrics,c):
    macro=metrics.groupby('model').rmse.mean();byseed=metrics.groupby(['seed','model']).rmse.mean().unstack()
    bm=metrics[metrics.model=='bayesdag'];n=int(bm.true_active_coordinates.sum());z=int(bm.near_zero_coordinates.sum())
    accuracy=float(bm.active_direction_correct.sum()/n) if n else None
    fp=float(bm.near_zero_false_effects.sum()/z) if z else None
    eps=c['zero_denominator_epsilon'];d=c['decision']
    ratio_zero=float(macro.bayesdag/macro.zero_change) if macro.zero_change>eps else None
    ratio_reg=float(macro.bayesdag/macro.rbf_ridge_dag) if macro.rbf_ridge_dag>eps else None
    wins=int((byseed.bayesdag<byseed.zero_change).sum())
    target=bm.groupby('target')[['rmse','zero_rmse']].mean()
    ratios={t:float(row.rmse/row.zero_rmse) for t,row in target.iterrows() if row.zero_rmse>eps}
    defined=ratio_zero is not None and ratio_reg is not None and accuracy is not None and fp is not None
    checks={'macro_vs_zero':defined and ratio_zero<=d['candidate_max_macro_ratio_to_zero'],
        'macro_vs_regression':defined and ratio_reg<=d['candidate_max_macro_ratio_to_regression'],
        'all_seed_wins':wins==d['candidate_required_seed_wins_over_zero'],
        'active_direction':accuracy is not None and accuracy>=d['candidate_min_active_direction_accuracy'],
        'near_zero_control':fp is not None and fp<=d['candidate_max_near_zero_false_positive_rate'],
        'active_targets':bool(ratios) and max(ratios.values())<=d['candidate_max_active_target_ratio_to_zero']}
    hold={'macro_not_better_than_zero':ratio_zero is not None and ratio_zero>=d['hold_macro_ratio_to_zero_at_least'],
          'seed_failures':len(byseed)-wins>=d['hold_seed_failures_over_zero_at_least'],
          'worse_than_regression':ratio_reg is not None and ratio_reg>d['hold_macro_ratio_to_regression_above'],
          'direction_below_half':accuracy is not None and accuracy<d['hold_active_direction_accuracy_below']}
    verdict='채택 후보' if all(checks.values()) else ('보류' if defined and any(hold.values()) else '추가 확인 필요')
    return {'verdict':verdict,'macro_rmse':macro.to_dict(),'ratio_to_zero':ratio_zero,'ratio_to_regression':ratio_reg,
        'seed_wins_over_zero':wins,'active_direction_accuracy':accuracy,'near_zero_false_positive_rate':fp,
        'active_target_ratios':ratios,'candidate_checks':checks,'hold_conditions':hold}
