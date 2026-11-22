from common import *
import matplotlib.pyplot as plt

def main():
 c=json.loads((ROOT/'config.json').read_text());lock=json.loads((ROOT/'prepared/grid_lock.json').read_text());src=REPO/c['source_run'];out=ROOT/'results_v2';assert not (out/'verification.json').exists();torch.set_num_threads(1)
 for p,digest in lock['training_input_sha256'].items():assert sha(REPO/p)==digest
 grid=np.array(lock['grid']);full=pd.read_csv(out/'full_sample_curves.csv');aggregate=pd.read_csv(out/'full_aggregate_curves.csv');local=pd.read_csv(out/'local_curves.csv');metadata=pd.read_csv(out/'path_metadata.csv');actual=pd.read_csv(out/'training_row_mechanisms.csv');summ=pd.read_csv(out/'curve_summary.csv');checks=[]
 for seed in c['seeds']:
  p=src/f'seed_{seed}';train=pd.read_csv(p/'D/training.csv').values;mask=pd.read_csv(p/'D/intervention_mask.csv').values;model,state=restore_predictor(p/'D');info=lock['seed_info'][str(seed)];archive=np.load(out/f'seed_{seed}_curve_samples.npz');truth_saved=np.load(p/'evaluation_truth.npz');original=np.load(p/'D/predictions.npz')
  np.testing.assert_array_equal(archive['grid'],grid);np.testing.assert_array_equal(archive['model_samples'][0],original['intervention']);np.testing.assert_array_equal(archive['natural_model'],original['control']);np.testing.assert_array_equal(archive['truth_samples'][0],truth_saved['intervention']);np.testing.assert_array_equal(archive['natural_truth'],truth_saved['control'])
  noise=truth_saved['standard_noise'];uD=np.exp(.2*noise[:,3]-.2**2/2)
  analytic_true_D_increase=1.3*hill(grid,.8)*uD.mean()
  np.testing.assert_allclose(archive['truth_samples'][:,:,3].mean(1)-archive['truth_samples'][0,:,3].mean(),analytic_true_D_increase,atol=1e-12,rtol=1e-12)
  for gene in [0,2]:np.testing.assert_array_equal(archive['truth_samples'][:,:,gene],np.broadcast_to(archive['natural_truth'][:,gene],archive['truth_samples'][:,:,gene].shape))
  # Re-run selected fixed interventions including interior and extreme points.
  ids=sorted(set([0,len(grid)-1,int(np.flatnonzero(grid==info['B_min'])[0]),int(np.flatnonzero(grid==info['B_q50'])[0])]))
  for q in ids:
   np.testing.assert_array_equal(fixed_generate(model,state,float(grid[q])),archive['model_samples'][q]);np.testing.assert_array_equal(scm_fixed(noise,float(grid[q])),archive['truth_samples'][q])
  mean=archive['model_samples'].astype(float).mean(2);tmean=archive['truth_samples'].mean(1);legacy=archive['model_samples'].mean((1,2)).astype(float);control=archive['natural_model'].astype(float).mean(1)
  for j,gene in enumerate(GENES):
   if gene=='B':continue
   rows=full[(full.seed==seed)&(full.response_gene==gene)].sort_values(['b','sample_id'])
   np.testing.assert_allclose(rows.predicted_mean,mean[:,:,j].reshape(-1),atol=1e-14,rtol=1e-14)
   np.testing.assert_allclose(rows.weighted_mean_contribution,rows.predicted_mean/8,atol=1e-14,rtol=1e-14)
   np.testing.assert_allclose(rows.delta_from_natural_control,(mean[:,:,j]-control[None,:,j]).reshape(-1),atol=1e-14,rtol=1e-14)
   agg=aggregate[(aggregate.seed==seed)&(aggregate.response_gene==gene)].sort_values('b');rebuild=rows.groupby('b').weighted_mean_contribution.sum().values
   np.testing.assert_allclose(rebuild,agg.predicted_mean_reaggregated,atol=1e-12,rtol=1e-12);np.testing.assert_allclose(agg.predicted_mean_legacy,legacy[:,j],atol=1e-14,rtol=1e-14);np.testing.assert_allclose(rebuild,legacy[:,j],atol=c['reaggregation_atol'],rtol=c['reaggregation_rtol']);np.testing.assert_allclose(agg.true_mean,tmean[:,j],atol=1e-12,rtol=1e-12)
  anchor=train[info['anchor_row']];np.testing.assert_array_equal(anchor,np.array(info['anchor_values']));x=np.repeat(anchor[None,:],len(grid),0);x[:,1]=grid;mu=conditional(model,state,x)[:,:,3];np.testing.assert_array_equal(mu,archive['local_predictions'])
  assert mask[info['anchor_row'],3]==0
  for k in range(8):
   lr=local[(local.seed==seed)&(local.sample_id==k)].sort_values('b');np.testing.assert_allclose(lr.predicted_D_mean,mu[k],atol=1e-14,rtol=1e-14);np.testing.assert_allclose(lr.true_D_structural_mean,truth_mechanism(x),atol=1e-14,rtol=1e-14)
   ar=actual[(actual.seed==seed)&(actual.sample_id==k)].sort_values('row_id');np.testing.assert_array_equal(ar.predicted_D_mechanism_mean.to_numpy(dtype=np.float32),archive['actual_training_predictions'][k]);np.testing.assert_allclose(ar.true_D_structural_mean,truth_mechanism(train),atol=1e-14,rtol=1e-14)
   np.testing.assert_allclose(ar.true_D_mean_under_row_intervention,(1-.5*mask[:,3])*truth_mechanism(train),atol=1e-14,rtol=1e-14)
   qlo=int(np.flatnonzero(grid==info['B_q25'])[0]);qhi=int(np.flatnonzero(grid==info['B_q75'])[0]);ss=summ[(summ.seed==seed)&(summ.sample_id==k)&(summ.curve_kind=='local_anchor_mean')].iloc[0]
   np.testing.assert_allclose(ss.in_range_contrast,float(mu[k,qhi])-float(mu[k,qlo]),atol=1e-7,rtol=1e-6)
  checks.append(dict(seed=seed,grid_points=len(grid),model_b0_exact=True,SCM_b0_exact=True,natural_controls_exact=True,SCM_curve_analytic_increment_matches=True,selected_fixed_b_replay_exact=True,local_prediction_replay_exact=True,original_weighting_preserved=True,training_rows=224,D_likelihood_active_rows=int((mask[:,3]==0).sum()),max_mean_regroup_difference=float(abs(mean.mean(1)[:,[0,2,3]]-legacy[:,[0,2,3]]).max()),max_B_float32_reduction_error=float(abs(mean.mean(1)[:,1]-legacy[:,1]).max())))
 # Figures use the locked intervals; all sample curves retained.
 fig,axes=plt.subplots(1,3,figsize=(13,3.8))
 for ax,seed in zip(axes,c['seeds']):
  p=src/f'seed_{seed}/D';x=pd.read_csv(p/'training.csv').values;m=pd.read_csv(p/'intervention_mask.csv').values
  bins=np.linspace(0,max(grid),23)
  ax.hist(x[~m.any(1),1],bins=bins,alpha=.55,label='Observational rows (128)');ax.hist(x[m.any(1),1],bins=bins,alpha=.55,label='Intervened rows (96)');ax.axvline(0,color='black',ls='--');ax.set(title=f'Training condition D: {seed}',xlabel='Observed gene B',ylabel='Rows')
 axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'B_training_distribution.png',dpi=170);plt.close(fig)
 fig,axes=plt.subplots(3,3,figsize=(13,10))
 for i,seed in enumerate(c['seeds']):
  info=lock['seed_info'][str(seed)]
  for j,gene in enumerate(['A','C','D']):
   ax=axes[i,j];g=full[(full.seed==seed)&(full.response_gene==gene)]
   for k,part in g.groupby('sample_id'):
    part=part.sort_values('b');ax.plot(part.b,part.predicted_mean,lw=.8,alpha=.55,color='#3677aa')
   agg=aggregate[(aggregate.seed==seed)&(aggregate.response_gene==gene)].sort_values('b');ax.plot(agg.b,agg.predicted_mean_legacy,color='black',lw=2,label='Original 1/8 aggregate');ax.plot(agg.b,agg.true_mean,color='#c34536',ls='--',lw=2,label='SCM fixed-noise mean')
   ax.axvspan(info['B_q05'],info['B_q95'],color='green',alpha=.08);ax.axvline(info['B_min'],color='gray',ls=':',lw=1);ax.axvline(info['B_max'],color='gray',ls=':',lw=1)
   ax.set(title=f'{seed}: responding gene {gene}',xlabel='Fixed do(B=b)',ylabel='Mean expression')
 axes[0,0].legend(fontsize=7);fig.suptitle('Training condition D | total intervention response; all 8 samples',fontsize=13);fig.tight_layout(rect=(0,0,1,.97));fig.savefig(out/'full_response_curves.png',dpi=170);plt.close(fig)
 fig,axes=plt.subplots(1,3,figsize=(13,4))
 for ax,seed in zip(axes,c['seeds']):
  info=lock['seed_info'][str(seed)];g=local[local.seed==seed]
  for k,part in g.groupby('sample_id'):
   part=part.sort_values('b');category=part.path_category.iloc[0];ax.plot(part.b,part.predicted_D_mean,color='#aaaaaa' if category=='no_path' else ('#e09125' if category=='direct_and_indirect' else '#3677aa'),alpha=.7,lw=1)
  avg=g.groupby('b').predicted_D_mean.mean();truth=g.groupby('b').true_D_structural_mean.first();ax.plot(avg.index,avg.values,color='black',lw=2,label='Original 1/8 aggregate');ax.plot(truth.index,truth.values,color='#c34536',ls='--',lw=2,label='SCM structural mean')
  ax.axvspan(info['B_q05'],info['B_q95'],color='green',alpha=.08);ax.axvline(info['B_min'],color='gray',ls=':');ax.axvline(info['B_max'],color='gray',ls=':');ax.set(title=f'{seed}: anchor row {info["anchor_row"]}',xlabel='B input; other inputs fixed',ylabel='Gene D mechanism mean')
 axes[0].legend(fontsize=7);fig.suptitle('Training condition D | local gene D function; blue=direct only, orange=direct+indirect, gray=no path',fontsize=10);fig.tight_layout(rect=(0,0,1,.94));fig.savefig(out/'local_mechanism_curves.png',dpi=170);plt.close(fig)
 dump(out/'verification.json',{'passed':True,'training_calls':0,'posterior_sampling_calls':0,'curve_points_per_seed':len(grid),'graph_samples':24,'direct_samples':int(metadata.direct_B_D.sum()),'indirect_only_samples':int((metadata.path_category=='indirect_only').sum()),'no_path_samples':int((metadata.path_category=='no_path').sum()),'checks':checks})
 print((out/'verification.json').read_text())
if __name__=='__main__':main()
