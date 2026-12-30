"""Replay saved predictors and independently recompute intervention errors."""
import argparse
from common import *
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args();out=ROOT/'results'/a.name
assert not (out/'verification.json').exists()
c=json.loads((out/'config.json').read_text());lock=json.loads((out/'fit_lock.json').read_text())
for rel,h in lock['files'].items():assert sha(out/rel)==h,rel
frame=pd.read_csv(out/'predictions.csv');metrics=pd.read_csv(out/'metrics.csv');lab=b.load_scm();torch.set_num_threads(1)
recomputed=[];losses=[];checks=[]
for seed in c['seeds']:
    f=out/f'seed_{seed}';data=np.load(f/'observational_splits.npz');train=data['train'];val=data['validation']
    raw=lab(n_cells=c['n_train']+c['n_validation'],seed=seed).values
    ids=np.random.default_rng(seed+c['split_seed_offset']).permutation(len(raw))
    assert np.array_equal(data['raw'],raw) and np.array_equal(data['train_ids'],ids[:c['n_train']])
    assert np.array_equal(train,raw[ids[:c['n_train']]]) and np.array_equal(val,raw[ids[c['n_train']:]])
    assert set(data['train_ids']).isdisjoint(data['validation_ids'])
    assert not pd.read_csv(f/'bayesdag/intervention_mask.csv').values.any()
    np.testing.assert_allclose(pd.read_csv(f/'bayesdag/training.csv').values,train,atol=1e-7)
    candidates,scores,_=reg.select_candidates(train,val,reg_config(c));candidate=restore_reg(f/'regression_model.json')
    assert candidate['parents']==candidates[0]['parents']
    for m,n in zip(candidate['models'],candidates[0]['models']):np.testing.assert_array_equal(m.coefficients,n.coefficients)
    saved_scores=pd.read_csv(f/'all_graph_scores.csv')
    np.testing.assert_allclose(scores.validation_nll,saved_scores.validation_nll,atol=1e-12)
    model,state=restore_predictor(f/'bayesdag');noise=np.load(f/'regression_prediction_noise.npy');archive=np.load(f/'evaluation_samples.npz')
    expected_noise=np.random.default_rng(seed+c['evaluation_seed_offset']).normal(size=(c['evaluation_cells'],4))
    np.testing.assert_array_equal(expected_noise,archive['evaluation_noise']);assert not np.array_equal(noise,expected_noise)
    controls={'bayesdag':b.predict_samples(model,state),'rbf_ridge_dag':reg.simulate_candidate(candidate,noise)}
    np.testing.assert_array_equal(controls['bayesdag'],archive['bayes_control']);np.testing.assert_array_equal(controls['rbf_ridge_dag'],archive['regression_control'])
    truthcontrol=lab(n_cells=c['evaluation_cells'],exogenous_noise=expected_noise).values
    np.testing.assert_array_equal(truthcontrol,archive['truth_control'])
    threshold=np.maximum(.01,.05*np.abs(train.mean(0)));np.testing.assert_array_equal(threshold,np.load(f/'direction_thresholds.npy'))
    for target in GENES:
        j=GENES.index(target);keep=np.arange(4)!=j
        truth=lab(n_cells=c['evaluation_cells'],exogenous_noise=expected_noise,target=target,alpha=1.).values
        np.testing.assert_array_equal(truth,archive['truth_'+target]);td=truth.mean(0)-truthcontrol.mean(0)
        pred={'bayesdag':b.predict_samples(model,state,target,1.),'rbf_ridge_dag':reg.simulate_candidate(candidate,noise,target,1.)}
        for label in MODELS:
            if label=='zero_change':delta=np.zeros(4)
            else:
                x=pred[label];assert (x[...,j]==0).all();np.testing.assert_array_equal(x,archive[('bayes_' if label=='bayesdag' else 'regression_')+target])
                axes=(0,1) if label=='bayesdag' else 0
                delta=x.mean(axes).astype(float)-controls[label].mean(axes).astype(float)
            rows=frame[(frame.seed==seed)&(frame.target==target)&(frame.model==label)].set_index('gene').loc[GENES]
            np.testing.assert_allclose(rows.true_change,td,atol=1e-12);np.testing.assert_allclose(rows.predicted_change,delta,atol=1e-12)
            assert np.array_equal(rows.included,keep)
            assert np.array_equal(rows.true_direction,classify(td,threshold)) and np.array_equal(rows.predicted_direction,classify(delta,threshold))
            rmse=float(np.sqrt(sum((delta[keep]-td[keep])**2)/3));recomputed.append(dict(seed=seed,target=target,model=label,rmse=rmse))
    events=EventAccumulator(str(f/'bayesdag/model/train_output/summary')).Reload()
    for tag in ['loss','p_loss','W_loss','weights_loss']:
        if tag in events.Tags()['scalars']:
            ev=events.Scalars(tag);assert len(ev)==c['epochs'] and np.isfinite([e.value for e in ev]).all()
            losses.extend(dict(seed=seed,tag=tag,epoch=e.step,value=e.value) for e in ev)
    checks.append({'seed':seed,'observational_only':True,'disjoint_splits':True,'regression_selection_replayed':True,'predictive_state_replayed_exactly':True,'truth_replayed_exactly':True})
replay=pd.DataFrame(recomputed);merged=metrics.merge(replay,on=['seed','target','model'],suffixes=('','_recomputed'),validate='one_to_one')
assert len(merged)==36 and len(frame)==144
np.testing.assert_allclose(merged.rmse,merged.rmse_recomputed,atol=1e-12)
for _,r in metrics.iterrows():
    if r.zero_rmse<=c['zero_denominator_epsilon']:assert pd.isna(r.ratio_to_zero)
assert decide(aggregate(frame,c),c)==json.loads((out/'decision.json').read_text())
replay.to_csv(out/'recomputed_metrics.csv',index=False);pd.DataFrame(losses).to_csv(out/'epoch_losses.csv',index=False)
# Publication-independent descriptive plots; all three seeds shown.
colors=['#3268b2','#d98030','#777777']
fig,ax=plt.subplots(figsize=(8,4))
for k,label in enumerate(MODELS):
    g=metrics[metrics.model==label];means=g.groupby('target').rmse.mean().reindex(GENES);std=g.groupby('target').rmse.std().reindex(GENES)
    pos=np.arange(4)+(k-1)*.24;ax.bar(pos,means,.23,yerr=std,label=label,color=colors[k],capsize=3,alpha=.8)
    for i,t in enumerate(GENES):ax.scatter(np.full(3,pos[i]),g[g.target==t].rmse,s=13,color='black',zorder=3)
ax.set(xticks=np.arange(4),xticklabels=GENES,xlabel='Fully inhibited target',ylabel='Non-target mean-change RMSE',title='Observational-only training: 3 seeds (bars mean; whiskers SD)');ax.legend();fig.tight_layout();fig.savefig(out/'rmse_comparison.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,4,figsize=(13,3.4),sharey=True)
sub=frame[frame.included];scale=max(abs(sub.true_change).max(),abs(sub.predicted_change).max())
for ax,label in zip(axes,['truth']+MODELS):
    g=sub[sub.model==('bayesdag' if label=='truth' else label)]
    matrix=g.pivot_table(index='target',columns='gene',values='true_change' if label=='truth' else 'predicted_change').reindex(index=GENES,columns=GENES)
    im=ax.imshow(matrix,cmap='RdBu_r',vmin=-scale,vmax=scale)
    ax.set(title=label,xticks=range(4),xticklabels=GENES,yticks=range(4),yticklabels=GENES,xlabel='Responding gene')
    for i in range(4):
        for j in range(4):
            if i!=j:ax.text(j,i,f'{matrix.iloc[i,j]:.3f}',ha='center',va='center',fontsize=8)
axes[0].set_ylabel('Inhibited target');fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.75,label='Mean expression change');fig.savefig(out/'response_changes.png',dpi=180,bbox_inches='tight');plt.close(fig)
sub.groupby(['target','gene','model'])[['true_change','predicted_change','error','direction_threshold']].agg(['mean','std']).to_csv(out/'direction_magnitude_summary.csv')
dump(out/'verification.json',{'passed':True,'conditions':36,'coordinate_rows':144,'max_rmse_difference':float(abs(merged.rmse-merged.rmse_recomputed).max()),'fit_lock_preserved':True,'checks':checks,'finite_training_scalar_rows':len(losses)})
print((out/'verification.json').read_text())
