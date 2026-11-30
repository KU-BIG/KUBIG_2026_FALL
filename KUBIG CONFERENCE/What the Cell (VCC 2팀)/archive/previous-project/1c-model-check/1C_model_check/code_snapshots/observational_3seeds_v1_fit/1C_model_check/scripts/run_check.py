"""Fit all observational models first; evaluate only locked saved predictors."""
import argparse,json,signal,time,copy
from pathlib import Path
from common import *

def fit_one(folder,seed,c):
    folder.mkdir(parents=True,exist_ok=False);start=time.monotonic();signal.alarm(c['per_seed_fit_timeout_seconds'])
    try:
        lab=b.load_scm();n=c['n_train']+c['n_validation'];raw=lab(n_cells=n,seed=seed).values
        ids=np.random.default_rng(seed+c['split_seed_offset']).permutation(n)
        tr,va=ids[:c['n_train']],ids[c['n_train']:]
        assert set(tr).isdisjoint(va)
        train,validation=raw[tr],raw[va]
        np.savez(folder/'observational_splits.npz',raw=raw,train=train,validation=validation,train_ids=tr,validation_ids=va)
        pd.DataFrame(validation,columns=GENES).to_csv(folder/'validation.csv',index=False)
        candidates,scores,cache=reg.select_candidates(train,validation,reg_config(c));candidate=candidates[0]
        scores.to_csv(folder/'all_graph_scores.csv',index=False);save_reg(candidate,folder/'regression_model.json')
        model=b.fit_model(train,np.zeros_like(train),folder/'bayesdag',seed,epochs=c['epochs'],chains=c['chains'])
        assert model.train_data.shape==(len(train),8) and not model.train_data[:,4:].any()
        assert np.array_equal(model.train_data[:,:4].numpy(),train.astype(np.float32))
        state=b.freeze_posterior(model,seed+c['posterior_and_prediction_seed_offset'],graphs=c['posterior_graphs'],samples_per_graph=c['prediction_cells_per_graph'])
        torch.save(state,folder/'bayesdag/predictive_snapshot.pt')
        adj=(state['weighted'].numpy()!=0).astype(int);np.save(folder/'bayesdag/adjacency.npy',adj)
        noise=np.random.default_rng(seed+c['regression_prediction_seed_offset']).normal(size=(c['posterior_graphs']*c['prediction_cells_per_graph'],4))
        np.save(folder/'regression_prediction_noise.npy',noise)
        # Diagnostics use observational data only; no intervention outcome exists yet.
        diagnostics=[]
        for split,x in [('train',train),('validation',validation)]:
            with torch.no_grad():
                mu=b.vmap(model.ICGNN.predict,in_dims=(0,0,None,0))(state['params'],state['buffers'],torch.tensor(x,dtype=torch.float32),state['weighted']).numpy().reshape(c['posterior_graphs'],len(x),4).mean(0)
            rp=np.column_stack([np.exp(m.location(x)+.5*m.sigma**2) for m in candidate['models']])
            for label,means in [('bayesdag',mu),('rbf_ridge_dag',rp)]:
                for j,g in enumerate(GENES):diagnostics.append({'split':split,'model':label,'gene':g,'conditional_mean_rmse':float(np.sqrt(np.mean((means[:,j]-x[:,j])**2)))})
        pd.DataFrame(diagnostics).to_csv(folder/'observational_diagnostics.csv',index=False)
        threshold=np.maximum(c['direction_threshold']['minimum_absolute'],c['direction_threshold']['fraction_of_abs_training_mean']*np.abs(train.mean(0)))
        np.save(folder/'direction_thresholds.npy',threshold)
        dump(folder/'fit_complete.json',{'seed':seed,'seconds':time.monotonic()-start,'train_rows':len(train),'validation_rows':len(validation),
            'selected_graph_id':candidate['row']['graph_id'],'selected_edges':candidate['row']['edges'],
            'graph_count':len(scores),'near_optimal_graph_count':int((scores.delta_validation_nll<=c['regression']['close_validation_nll']).sum()),
            'bayesdag_unique_graphs':len(np.unique(adj.reshape(len(adj),-1),axis=0)),
            'selection_uses_observations_only':True,'all_intervention_masks_zero':True,
            'training_p_updates':model.p_steps,'training_weight_updates':model.weights_steps})
        return model,state,candidate,noise
    finally:signal.alarm(0)

def fit(out,c,smoke=False):
    out.mkdir(parents=True,exist_ok=False);dump(out/'config.json',c)
    for seed in c['seeds']:
        model,state,candidate,noise=fit_one(out/f'seed_{seed}',seed,c)
        if smoke:
            # Functional boundaries only: no SCM intervention outcomes or RMSE.
            control=b.predict_samples(model,state)
            for target in GENES:
                j=GENES.index(target);p=b.predict_samples(model,state,target,1.)
                assert (p[:,:,j]==0).all() and np.array_equal(control,b.predict_samples(model,state,target,0.))
                mask=torch.zeros(4,dtype=torch.bool);mask[j]=True
                native=b.vmap(model.ICGNN.simulate_SEM,in_dims=(0,0,0,0,None,None))(
                    state['params'],state['buffers'],state['noise'],state['weighted'],mask,torch.zeros(1)).detach().numpy()
                assert np.array_equal(p,native)
                r=reg.simulate_candidate(candidate,noise,target,1.);assert (r[:,j]==0).all()
            dump(out/'smoke_verification.json',{'passed':True,'native_full_intervention_matches':True,'no_intervention_ground_truth_generated':True})
        print('FIT_COMPLETE',seed,flush=True)
    # This immutable predictor manifest is created before any intervention truth.
    files={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and 'model' not in p.relative_to(out).parts}
    dump(out/'fit_lock.json',{'all_models_fixed_before_evaluation':True,'files':files})

def evaluate(out):
    assert not (out/'predictions.csv').exists(),'Evaluation outputs already exist'
    c=json.loads((out/'config.json').read_text());lock=json.loads((out/'fit_lock.json').read_text())
    for rel,h in lock['files'].items():assert sha(out/rel)==h
    torch.set_num_threads(1);rows=[];support=[]
    lab=b.load_scm()
    for seed in c['seeds']:
        folder=out/f'seed_{seed}';train=np.load(folder/'observational_splits.npz')['train'];threshold=np.load(folder/'direction_thresholds.npy')
        model,state=restore_predictor(folder/'bayesdag');candidate=restore_reg(folder/'regression_model.json');noise=np.load(folder/'regression_prediction_noise.npy')
        # Evaluation noise is not the prediction noise and is never used in fit/selection.
        eval_noise=np.random.default_rng(seed+c['evaluation_seed_offset']).normal(size=(c['evaluation_cells'],4))
        true_control=lab(n_cells=c['evaluation_cells'],exogenous_noise=eval_noise).values
        bc=b.predict_samples(model,state);rc=reg.simulate_candidate(candidate,noise)
        archive={'evaluation_noise':eval_noise,'truth_control':true_control,'bayes_control':bc,'regression_control':rc}
        for target in GENES:
            truth=lab(n_cells=c['evaluation_cells'],target=target,alpha=1.,exogenous_noise=eval_noise).values
            bp=b.predict_samples(model,state,target,1.);rp=reg.simulate_candidate(candidate,noise,target,1.)
            archive['truth_'+target]=truth;archive['bayes_'+target]=bp;archive['regression_'+target]=rp
            true_delta=truth.mean(0)-true_control.mean(0)
            changes={'bayesdag':bp.mean((0,1)).astype(float)-bc.mean((0,1)).astype(float),
                     'rbf_ridge_dag':rp.mean(0)-rc.mean(0),'zero_change':np.zeros(4)}
            for label,delta in changes.items():
                for j,g in enumerate(GENES):
                    rows.append({'seed':seed,'target':target,'alpha':1.,'model':label,'gene':g,'included':g!=target,
                        'true_change':float(true_delta[j]),'predicted_change':float(delta[j]),'error':float(delta[j]-true_delta[j]),
                        'direction_threshold':float(threshold[j]),'true_direction':str(classify(true_delta,threshold)[j]),
                        'predicted_direction':str(classify(delta,threshold)[j]),
                        'true_change_pct_training_mean':float(100*true_delta[j]/train.mean(0)[j]),
                        'predicted_change_pct_training_mean':float(100*delta[j]/train.mean(0)[j])})
            for label,samples in [('bayesdag',bp),('rbf_ridge_dag',rp[None,:,:])]:
                for j,g in enumerate(GENES):
                    fracs=[]
                    for k,x in enumerate(samples):
                        parents=np.flatnonzero(state['weighted'][k,:,j].numpy()!=0) if label=='bayesdag' else np.array(candidate['parents'][j],dtype=int)
                        fracs.append(float(np.any((x[:,parents]<train[:,parents].min(0))|(x[:,parents]>train[:,parents].max(0)),axis=1).mean()) if len(parents) else 0.)
                    support.append({'seed':seed,'target':target,'model':label,'gene':g,'included':g!=target,
                        'parent_outside_train_range_fraction':float(np.mean(fracs)),
                        'do_zero_outside_target_training_range':bool(train[:,GENES.index(target)].min()>0)})
        np.savez_compressed(folder/'evaluation_samples.npz',**archive)
        pd.DataFrame([r for r in rows if r['seed']==seed]).to_csv(folder/'predictions.csv',index=False)
        print('EVALUATION_COMPLETE',seed,flush=True)
    frame=pd.DataFrame(rows);frame.to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(support).to_csv(out/'support_diagnostics.csv',index=False)
    metrics=aggregate(frame,c);metrics.to_csv(out/'metrics.csv',index=False)
    metrics.groupby(['target','model']).rmse.agg(['mean','std','min','max']).to_csv(out/'target_summary.csv')
    metrics.groupby(['seed','model']).rmse.mean().to_csv(out/'seed_summary.csv')
    dump(out/'decision.json',decide(metrics,c))
    dump(out/'evaluation_complete.json',{'completed':True,'conditions':len(metrics),'coordinate_rows':len(frame),'configuration_unchanged':sha(out/'config.json')==lock['files']['config.json']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['smoke','fit','evaluate']);p.add_argument('--name',required=True);a=p.parse_args()
    assert Path(a.name).name==a.name
    c=json.loads((ROOT/'config.json').read_text());out=ROOT/'results'/a.name
    if a.phase=='evaluate':evaluate(out)
    else:
        if a.phase=='smoke':c.update(seeds=[9001],n_train=32,n_validation=16,epochs=2)
        fit(out,c,smoke=a.phase=='smoke')
