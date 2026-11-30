from common import *
p=ROOT/'results_v2';assert json.loads((p/'verification.json').read_text())['passed'];lock=json.loads((ROOT/'prepared/grid_lock.json').read_text())
s=pd.read_csv(p/'curve_summary.csv');m=pd.read_csv(p/'path_metadata.csv');j=pd.read_csv(p/'joint_parent_proxy.csv');a=pd.read_csv(p/'training_row_mechanisms.csv');l=pd.read_csv(p/'local_curves.csv');f=pd.read_csv(p/'full_aggregate_curves.csv')
s[s.sample_id>=0].groupby(['seed','curve_kind','path_category']).agg(n=('sample_id','size'),mean_in_range_ratio=('in_range_contrast_ratio','mean'),mean_low_interval_ratio=('low_interval_contrast_ratio','mean'),mean_near_zero_mae=('near_zero_grid_mae','mean')).to_csv(p/'curve_group_summary.csv')
proxy=[];fit=[];sens=[];wrong=[]
for seed in lock['seed_info']:
 seed=int(seed);info=lock['seed_info'][str(seed)];jj=j[j.seed==seed].merge(m[['seed','sample_id','direct_B_D']],on=['seed','sample_id'])
 for label,part in [('q25_q75_direct',jj[jj.direct_B_D&(jj.b>=info['B_q25'])&(jj.b<=info['B_q75'])]),('q05_q95_direct',jj[jj.direct_B_D&(jj.b>=info['B_q05'])&(jj.b<=info['B_q95'])]),('near_zero_direct',jj[jj.direct_B_D&(jj.b<=lock['near_zero_max'])])]:
  proxy.append(dict(seed=seed,query_group=label,n=len(part),fraction_parent_marginal_outside=part.any_parent_outside_D_active_marginal_range.mean(),fraction_exceeds_LOO95=part.exceeds_training_LOO95.mean()))
 aa=a[(a.seed==seed)&~a.D_masked];agg=aa.groupby('row_id').agg(pred=('predicted_D_mechanism_mean','mean'),truth=('true_D_structural_mean','first'),observed=('observed_D','first'))
 fit.append(dict(seed=seed,training_condition='D',n=len(agg),ensemble_structural_mean_rmse=np.sqrt(np.mean((agg.pred-agg.truth)**2)),ensemble_observed_value_rmse=np.sqrt(np.mean((agg.pred-agg.observed)**2)),ensemble_structural_bias=np.mean(agg.pred-agg.truth)))
 for label,value in [('zero',0.),('train_min',info['B_min']),('train_median',info['B_q50'])]:
  # Match CSV float round trip rather than requiring a binary-decimal identity.
  ll=l[(l.seed==seed)&np.isclose(l.b,value,rtol=0,atol=1e-12)]
  sens.append(dict(seed=seed,point=label,b=value,mean_local_sensitivity=ll.sensitivity.mean(),true_sensitivity=ll.truth_sensitivity.iloc[0],h=lock['finite_difference_h']))
 for gene in ['A','C']:
  ff=f[(f.seed==seed)&(f.response_gene==gene)];wrong.append(dict(seed=seed,response_gene=gene,max_abs_delta_from_natural=abs(ff.delta_from_natural_control_legacy).max(),false_effect_grid_points=int(ff.false_effect.sum()),grid_points=len(ff)))
for name,rows in [('support_proxy_summary',proxy),('training_fit_aggregate',fit),('sensitivity_summary',sens),('AC_curve_summary',wrong)]:pd.DataFrame(rows).to_csv(p/f'{name}.csv',index=False)
print('SUPPORT');print(pd.DataFrame(proxy).to_string(index=False));print('ACTUAL INPUTS');print(pd.DataFrame(fit).to_string(index=False));print('SENSITIVITY');print(pd.DataFrame(sens).to_string(index=False));print('A/C');print(pd.DataFrame(wrong).to_string(index=False))
