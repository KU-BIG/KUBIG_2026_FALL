from common import *

def curve_stats(seed,k,kind,values,truth,grid,info,near,path_category):
 def at(v):return int(np.flatnonzero(grid==v)[0])
 i0=at(0.);imin=at(info['B_min']);lo=at(info['B_q25']);hi=at(info['B_q75']);inside=(grid>=info['B_q05'])&(grid<=info['B_q95']);zero=grid<=near
 tc=truth[hi]-truth[lo];mc=values[hi]-values[lo];tl=truth[imin]-truth[i0];ml=values[imin]-values[i0]
 return dict(seed=seed,training_condition='D',sample_id=k,curve_kind=kind,path_category=path_category,in_range_contrast=mc,true_in_range_contrast=tc,in_range_contrast_ratio=mc/tc,low_interval_contrast=ml,true_low_interval_contrast=tl,low_interval_contrast_ratio=ml/tl,absolute_error_at_zero=abs(values[0]-truth[0]),absolute_error_at_train_min=abs(values[imin]-truth[imin]),low_interval_signed_error=(values[0]-values[imin])-(truth[0]-truth[imin]),in_range_grid_mae=np.mean(abs(values[inside]-truth[inside])),near_zero_grid_mae=np.mean(abs(values[zero]-truth[zero])))

def main():
 c=json.loads((ROOT/'config.json').read_text());lock=json.loads((ROOT/'prepared/grid_lock.json').read_text());assert lock['config_sha256']==sha(ROOT/'config.json')
 for p,h in lock['training_input_sha256'].items():assert sha(REPO/p)==h
 out=ROOT/'results_v2';out.mkdir(exist_ok=False);src=REPO/c['source_run'];grid=np.array(lock['grid']);h=lock['finite_difference_h'];near=lock['near_zero_max'];torch.set_num_threads(1)
 paths_rows=[];fullrows=[];aggregates=[];localrows=[];actualrows=[];supportrows=[];summary=[];initial_checks=[]
 for seed in c['seeds']:
  p=src/f'seed_{seed}';model,state=restore_predictor(p/'D');assert (state['base_mean']==0).all();state_hash=sha(p/'D/predictive_snapshot.pt')
  train=pd.read_csv(p/'D/training.csv').values;mask=pd.read_csv(p/'D/intervention_mask.csv').values;info=lock['seed_info'][str(seed)];anchor=np.array(info['anchor_values']);adj=state['weighted'].numpy()!=0
  control=b.predict_samples(model,state);old=b.predict_samples(model,state,'B',1.);saved=np.load(p/'D/predictions.npz');np.testing.assert_array_equal(control,saved['control']);np.testing.assert_array_equal(old,saved['intervention'])
  zero=fixed_generate(model,state,0.);np.testing.assert_array_equal(zero,old)
  truth_archive=np.load(p/'evaluation_truth.npz');z=truth_archive['standard_noise'];true_control=scm_fixed(z);true_zero=scm_fixed(z,0.)
  np.testing.assert_array_equal(true_control,truth_archive['control']);np.testing.assert_array_equal(true_zero,truth_archive['intervention'])
  original_csv=pd.read_csv(src/'predictions.csv');r=original_csv[(original_csv.seed==seed)&(original_csv.condition=='D')].set_index('gene').loc[GENES]
  legacy_delta=zero.mean((0,1)).astype(float)-control.mean((0,1)).astype(float);np.testing.assert_allclose(legacy_delta,r.predicted_change,rtol=0,atol=1e-14)
  # Extract fixed sample metadata. Direct and indirect path presence are distinct flags.
  metadata=[]
  for k in range(8):
   routes=paths(adj[k],1,3);direct=bool(adj[k,1,3]);indirect=any(len(x)>2 for x in routes);category='direct_and_indirect' if direct and indirect else ('direct_only' if direct else ('indirect_only' if routes else 'no_path'))
   parents=np.flatnonzero(adj[k,:,3]);wrongA=bool(paths(adj[k],1,0));wrongC=bool(paths(adj[k],1,2));metadata.append((category,parents,wrongA,wrongC))
   paths_rows.append(dict(seed=seed,training_condition='D',sample_id=k,sample_weight=.125,D_parents=';'.join(GENES[j] for j in parents),direct_B_D=direct,indirect_B_D=indirect,path_category=category,wrong_B_A_path=wrongA,wrong_B_C_path=wrongC,paths=';'.join('→'.join(GENES[j] for j in route) for route in routes),missing_true_parent_B=1 not in parents,missing_true_parent_C=2 not in parents,extra_parent_A=0 in parents))
  # Mechanism prediction on actual training rows; no observation noise is averaged into truth mean.
  actual=conditional(model,state,train)[:,:,3];structural_truth=truth_mechanism(train);observed_mean=(1-.5*mask[:,3])*structural_truth
  for k in range(8):
   for i in range(len(train)):
    actualrows.append(dict(seed=seed,training_condition='D',sample_id=k,row_id=i,row_group='observational' if not mask[i].any() else 'do_'+GENES[int(np.argmax(mask[i]))]+'50',D_masked=bool(mask[i,3]),D_parents=';'.join(GENES[j] for j in metadata[k][1]),predicted_D_mechanism_mean=actual[k,i],true_D_structural_mean=structural_truth[i],true_D_mean_under_row_intervention=observed_mean[i],observed_D=train[i,3],structural_mean_error=actual[k,i]-structural_truth[i],residual_to_observed=actual[k,i]-train[i,3],observation_noise_residual=train[i,3]-observed_mean[i]))
  # Local curves: one real-row anchor, same non-B inputs for every saved sample.
  local_x=np.repeat(anchor[None,:],len(grid),axis=0);local_x[:,1]=grid;local=conditional(model,state,local_x)[:,:,3];local_truth=truth_mechanism(local_x)
  plus=local_x.copy();minus=local_x.copy();plus[:,1]=grid+h;minus[:,1]=np.maximum(0,grid-h)
  sensitivity=(conditional(model,state,plus)[:,:,3]-conditional(model,state,minus)[:,:,3])/(plus[:,1]-minus[:,1])[None,:]
  truth_sensitivity=(truth_mechanism(plus)-truth_mechanism(minus))/(plus[:,1]-minus[:,1])
  full=[];truefull=[];max_reaggregate=0.;max_B_reduction=0.;threshold=np.load(p/'direction_thresholds.npy')
  control64=control.astype(float).mean(1);true_control_mean=true_control.mean(0)
  for q,value in enumerate(grid):
   generated=fixed_generate(model,state,float(value));truth=scm_fixed(z,float(value));full.append(generated);truefull.append(truth)
   means=generated.astype(float).mean(1);legacy=generated.mean((0,1)).astype(float);truthmean=truth.mean(0)
   max_reaggregate=max(max_reaggregate,float(abs(means.mean(0)[[0,2,3]]-legacy[[0,2,3]]).max()));max_B_reduction=max(max_B_reduction,float(abs(means[:,1].mean()-legacy[1])));np.testing.assert_allclose(means.mean(0)[[0,2,3]],legacy[[0,2,3]],atol=c['reaggregation_atol'],rtol=c['reaggregation_rtol'])
   assert (generated[:,:,1]==np.float32(value)).all();np.testing.assert_allclose(truth[:,1],value,atol=0,rtol=0)
   for j in [0,2,3]:
    for k in range(8):
     delta=means[k,j]-control64[k,j]
     fullrows.append(dict(seed=seed,training_condition='D',sample_id=k,sample_weight=.125,b=value,response_gene=GENES[j],D_path_category=metadata[k][0],predicted_mean=means[k,j],natural_control_mean=control64[k,j],delta_from_natural_control=delta,weighted_mean_contribution=means[k,j]/8,weighted_delta_contribution=delta/8,true_mean=truthmean[j],true_natural_control_mean=true_control_mean[j],true_delta_from_natural_control=truthmean[j]-true_control_mean[j]))
    aggregates.append(dict(seed=seed,training_condition='D',b=value,response_gene=GENES[j],predicted_mean_legacy=legacy[j],predicted_mean_reaggregated=means[:,j].mean(),true_mean=truthmean[j],delta_from_natural_control_legacy=legacy[j]-control.mean((0,1)).astype(float)[j],delta_from_natural_control_reaggregated=(means[:,j]-control64[:,j]).mean(),true_delta_from_natural_control=truthmean[j]-true_control_mean[j],direction_threshold=threshold[j],false_effect=(j in [0,2] and abs(legacy[j]-control.mean((0,1))[j])>threshold[j])))
   for k in range(8):localrows.append(dict(seed=seed,training_condition='D',sample_id=k,sample_weight=.125,b=value,path_category=metadata[k][0],anchor_row=info['anchor_row'],anchor_A=anchor[0],anchor_C=anchor[2],predicted_D_mean=float(local[k,q]),true_D_structural_mean=local_truth[q],signed_error=local[k,q]-local_truth[q],sensitivity=float(sensitivity[k,q]),truth_sensitivity=truth_sensitivity[q],difference_step=h))
  full=np.stack(full);truefull=np.stack(truefull);fmeans=full.astype(float).mean(2);tmeans=truefull.mean(1)
  np.savez_compressed(out/f'seed_{seed}_curve_samples.npz',grid=grid,model_samples=full,truth_samples=truefull,natural_model=control,natural_truth=true_control,local_predictions=local,local_truth=local_truth,actual_training_predictions=actual,actual_structural_truth=structural_truth)
  for k,(category,parents,wrongA,wrongC) in enumerate(metadata):
   if category=='no_path':np.testing.assert_allclose(full[:,k,:,3],np.broadcast_to(control[k,:,3],full[:,k,:,3].shape),rtol=0,atol=c['no_path_atol'])
   if not adj[k,1,3]:np.testing.assert_allclose(local[k],np.repeat(local[k,0],len(grid)),rtol=0,atol=c['no_path_atol'])
   summary.append(curve_stats(seed,k,'full_do_mean',fmeans[:,k,3],tmeans[:,3],grid,info,near,category));summary.append(curve_stats(seed,k,'local_anchor_mean',local[k].astype(float),local_truth,grid,info,near,category))
   eligible=train[mask[:,3]==0][:,parents];queries=local_x[:,parents]
   if len(parents):
    scales=np.maximum(np.quantile(eligible,.75,axis=0)-np.quantile(eligible,.25,axis=0),1e-8)
    distances=np.sqrt(np.mean(((queries[:,None,:]-eligible[None,:,:])/scales)**2,axis=2));nearest=distances.min(1)
    loo=np.sqrt(np.mean(((eligible[:,None,:]-eligible[None,:,:])/scales)**2,axis=2));np.fill_diagonal(loo,np.inf);cut=float(np.quantile(loo.min(1),.95));outside=np.any((queries<eligible.min(0))|(queries>eligible.max(0)),axis=1)
   else:nearest=np.zeros(len(grid));cut=0.;outside=np.zeros(len(grid),bool)
   for q,value in enumerate(grid):supportrows.append(dict(seed=seed,training_condition='D',sample_id=k,b=value,D_parents=';'.join(GENES[j] for j in parents),inside_B_marginal_range=bool(info['B_min']<=value<=info['B_max']),any_parent_outside_D_active_marginal_range=bool(outside[q]),nearest_parent_distance=float(nearest[q]),training_LOO95=cut,exceeds_training_LOO95=bool(nearest[q]>cut)))
  summary.append(curve_stats(seed,-1,'full_do_mean',fmeans[:,:,3].mean(1),tmeans[:,3],grid,info,near,'original_equal_weight_aggregate'));summary.append(curve_stats(seed,-1,'local_anchor_mean',local.astype(float).mean(0),local_truth,grid,info,near,'original_equal_weight_aggregate'))
  assert state_hash==sha(p/'D/predictive_snapshot.pt')
  initial_checks.append(dict(seed=seed,saved_model_samples_exact=True,model_b0_equals_previous_full_inhibition=True,SCM_natural_exact=True,SCM_b0_exact=True,model_noise_mean_zero=True,max_float64_reaggregate_difference=max_reaggregate,max_fixed_B_float32_reduction_error=max_B_reduction,fixed_B_all_cells_exact=True,graph_count=8))
  print('CURVES_COMPLETE',seed,'points',len(grid),flush=True)
 for name,rows in [('path_metadata',paths_rows),('full_sample_curves',fullrows),('full_aggregate_curves',aggregates),('local_curves',localrows),('training_row_mechanisms',actualrows),('joint_parent_proxy',supportrows),('curve_summary',summary)]:pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
 ar=pd.DataFrame(actualrows);summaries=[]
 for (seed,k),group in ar.groupby(['seed','sample_id']):
  for label,part in [('D_likelihood_active',group[~group.D_masked]),('D_masked',group[group.D_masked])]:summaries.append(dict(seed=seed,sample_id=k,training_condition='D',row_subset=label,n=len(part),structural_mean_rmse=np.sqrt(np.mean(part.structural_mean_error**2)),structural_mean_bias=part.structural_mean_error.mean(),observed_value_rmse=np.sqrt(np.mean(part.residual_to_observed**2)),observation_noise_rmse=np.sqrt(np.mean(part.observation_noise_residual**2))))
 pd.DataFrame(summaries).to_csv(out/'training_mechanism_summary.csv',index=False)
 dump(out/'analysis_checks.json',{'passed':True,'training_calls':0,'posterior_sampling_calls':0,'checks':initial_checks,'grid_sha256':sha(ROOT/'prepared/grid_lock.json')})
if __name__=='__main__':main()
