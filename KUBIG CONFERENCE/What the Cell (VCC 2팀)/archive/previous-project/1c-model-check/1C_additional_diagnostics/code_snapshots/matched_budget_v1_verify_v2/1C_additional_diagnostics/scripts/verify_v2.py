import argparse
from common import *
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args();out=ROOT/'results'/a.name
assert not (out/'verification.json').exists();c=json.loads((out/'config.json').read_text());lock=json.loads((out/'fit_lock.json').read_text())
for rel,h in lock['files'].items():assert sha(out/rel)==h,rel
frame=pd.read_csv(out/'predictions.csv');saved=pd.read_csv(out/'metrics.csv');updates=pd.read_csv(out/'updates.csv');lab=b.load_scm();torch.set_num_threads(1)
recalculated=[];losses=[]
for seed in c['seeds']:
    folder=out/f'seed_{seed}';base,val,datasets=data_for(seed,c);shared=np.load(folder/'shared_data.npz')
    np.testing.assert_array_equal(base,shared['initial']);np.testing.assert_array_equal(val,shared['validation'])
    assert not set(map(tuple,base)).intersection(map(tuple,val))
    truth=np.load(folder/'evaluation_truth.npz');en=np.random.default_rng(seed+20000).normal(size=(c['evaluation_cells'],4));np.testing.assert_array_equal(truth['standard_noise'],en)
    tc=lab(n_cells=len(en),exogenous_noise=en).values;ti=lab(n_cells=len(en),exogenous_noise=en,target='B',alpha=1.).values
    np.testing.assert_array_equal(tc,truth['control']);np.testing.assert_array_equal(ti,truth['intervention']);td=ti.mean(0)-tc.mean(0)
    threshold=np.maximum(c['direction_absolute'],c['direction_fraction']*abs(base.mean(0)));np.testing.assert_array_equal(threshold,np.load(folder/'direction_thresholds.npy'))
    initial=[];prefix=[];shared_eps=None
    for condition in CONDITIONS+['zero_change']:
        if condition=='zero_change':delta=np.zeros(4)
        else:
            path=folder/condition;data,mask=datasets[condition]
            np.testing.assert_allclose(pd.read_csv(path/'training.csv').values,data,rtol=1e-14,atol=1e-14)
            np.testing.assert_array_equal(pd.read_csv(path/'intervention_mask.csv').values,mask)
            assert not mask[:,1].any() and not mask[:128].any() and np.array_equal(data[:128],base)
            assert not set(map(tuple,data)).intersection(map(tuple,val))
            if condition=='D':assert mask.sum()==96 and np.array_equal(mask.sum(0),[32,0,32,32]) and (data[mask.astype(bool)]>0).all()
            rec=json.loads((path/'updates.json').read_text());n=c['conditions'][condition]['epochs']*(len(data)//32)
            assert rec['minibatches']==rec['helper_updates']==n and rec['p_updates']==rec['weight_updates']==n+1
            assert rec['posterior_p_updates']==rec['posterior_weight_updates']==2 and rec['posterior_helper_updates']==0
            assert rec['posterior_rows_per_update']==len(data)
            initial.append(rec['initial_digest'])
            if condition in ['A','B']:prefix.append(rec['prefix512_digest'])
            model,state=restore_predictor(path)
            eps=torch.tensor(np.random.default_rng(seed+31000).normal(size=(c['graphs']*c['cells_per_graph'],4)),dtype=torch.float32)
            torch.testing.assert_close(eps,state['standard_noise'],rtol=0,atol=0);assert not np.array_equal(eps.numpy(),en)
            if shared_eps is None:shared_eps=eps
            else:assert torch.equal(shared_eps,state['standard_noise'])
            mean,scale=state['base_mean'],state['base_scale'];mu=mean.repeat((len(eps)//len(mean),1)) if mean.ndim==2 else mean;sd=scale.repeat((len(eps)//len(scale),1)) if scale.ndim==2 else scale
            assert torch.equal(state['noise'],(eps*sd+mu).reshape(c['graphs'],c['cells_per_graph'],4))
            samples=np.load(path/'predictions.npz');control=b.predict_samples(model,state);intervention=b.predict_samples(model,state,'B',1.)
            np.testing.assert_array_equal(control,samples['control']);np.testing.assert_array_equal(intervention,samples['intervention']);assert (intervention[:,:,1]==0).all()
            delta=intervention.mean((0,1)).astype(float)-control.mean((0,1)).astype(float)
            events=EventAccumulator(str(path/'model/train_output/summary')).Reload();assert 'loss' in events.Tags()['scalars']
            for tag in ['loss','p_loss','weights_loss','W_loss']:
                ev=events.Scalars(tag);assert len(ev)==c['conditions'][condition]['epochs'] and np.isfinite([e.value for e in ev]).all()
                losses.extend(dict(seed=seed,condition=condition,tag=tag,epoch=e.step,value=e.value) for e in ev)
        g=frame[(frame.seed==seed)&(frame.condition==condition)].set_index('gene').loc[GENES]
        np.testing.assert_allclose(g.true_change,td,atol=1e-12);np.testing.assert_allclose(g.predicted_change,delta,atol=1e-12)
        assert np.array_equal(g.included,[True,False,True,True]);assert np.array_equal(g.true_direction,direction(td,threshold));assert np.array_equal(g.predicted_direction,direction(delta,threshold))
        keep=[0,2,3];rmse=float(np.sqrt(sum((delta[keep]-td[keep])**2)/3));recalculated.append(dict(seed=seed,condition=condition,rmse=rmse))
    assert len(set(initial))==len(set(prefix))==1
replay=pd.DataFrame(recalculated);joined=saved.merge(replay,on=['seed','condition'],suffixes=('','_recomputed'),validate='one_to_one');assert len(joined)==15
np.testing.assert_allclose(joined.rmse,joined.rmse_recomputed,atol=1e-12)
def compare_decisions(actual,expected):
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for key in expected:compare_decisions(actual[key],expected[key])
    elif isinstance(expected,float):np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-12)
    else:assert actual==expected
compare_decisions(decision(summarize(frame,c),c),json.loads((out/'decision.json').read_text()))
replay.to_csv(out/'recomputed_metrics.csv',index=False);pd.DataFrame(losses).to_csv(out/'epoch_losses.csv',index=False)
fig,ax=plt.subplots(figsize=(8,4.5))
for seed,g in saved.groupby('seed'):
    g=g.set_index('condition').loc[CONDITIONS+['zero_change']];ax.plot(range(5),g.rmse,marker='o',label=str(seed))
ax.set(xticks=range(5),xticklabels=['A: baseline','B: more epochs','C: more obs','D: interventions','Zero change'],ylabel='B full inhibition: non-target RMSE',title='Paired seed results (lower is better)');ax.legend(title='Seed');ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/'rmse_comparison.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(12,3.5))
for ax,gene in zip(axes,['A','C','D']):
    for seed,g in frame[(frame.gene==gene)&(frame.condition!='zero_change')].groupby('seed'):
        g=g.set_index('condition').loc[CONDITIONS];ax.plot(range(4),g.predicted_change,marker='o',label=str(seed))
    actual=frame[frame.gene==gene].true_change.mean();ax.axhline(actual,color='black',ls='--',label='Truth (seed mean)')
    ax.set(title=f'Responding gene {gene}',xticks=range(4),xticklabels=CONDITIONS,ylabel='Mean expression change');ax.grid(alpha=.2)
axes[-1].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'response_changes.png',dpi=180);plt.close(fig)
frame[frame.included].groupby(['condition','gene'])[['true_change','predicted_change','direction_threshold']].agg(['mean','std']).to_csv(out/'direction_magnitude_summary.csv')
dump(out/'verification.json',dict(passed=True,conditions=15,prediction_rows=len(frame),max_rmse_difference=float(abs(joined.rmse-joined.rmse_recomputed).max()),initial_models_equal=True,A_B_prefix512_equal=True,all_BCD_updates_matched=True,no_B_in_training_masks=True,actual_partial_targets_retained=True,common_standard_noise_verified=True,fit_lock_preserved=True,finite_loss_rows=len(losses)))
print((out/'verification.json').read_text())
