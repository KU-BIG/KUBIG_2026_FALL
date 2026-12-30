import argparse
from common import *

def fit(out,c,smoke=False):
    out.mkdir(parents=True,exist_ok=False);dump(out/'config.json',c);torch.set_num_threads(1)
    # Actual loader coverage, not just arithmetic.
    loader_checks={}
    for n in [128,224]:
        x=torch.arange(n).reshape(-1,1);loader=b.FastTensorDataLoader(x,batch_size=32,shuffle=True)
        batches=list(loader);assert len(batches)==n//32 and torch.equal(torch.cat([t[0] for t in batches]).flatten().sort().values,torch.arange(n))
        loader_checks[n]=[len(t[0]) for t in batches]
    dump(out/'loader_checks.json',loader_checks)
    all_counts=[]
    for seed in c['seeds']:
        folder=out/f'seed_{seed}';folder.mkdir();base,val,datasets=data_for(seed,c)
        np.savez(folder/'shared_data.npz',initial=base,validation=val)
        threshold=np.maximum(c['direction_absolute'],c['direction_fraction']*abs(base.mean(0)));np.save(folder/'direction_thresholds.npy',threshold)
        initials=[];prefixes=[];eps=None
        for condition in CONDITIONS:
            signal.alarm(c['fit_timeout_seconds']);start=time.monotonic()
            try:
                path=folder/condition;data,mask=datasets[condition];epochs=2 if smoke else c['conditions'][condition]['epochs']
                model=b.fit_model(data,mask,path,seed,epochs=epochs,chains=c['chains'],likelihood_mode='masked')
                assert torch.equal(model.train_data,torch.tensor(np.concatenate([data,mask],axis=1),dtype=torch.float32))
                calls=epochs*(len(data)//32)
                assert model.helper_calls==model.p_calls==model.weight_calls==calls
                assert model.p_steps==model.weights_steps==calls+1
                state,extra=posterior(model,seed,c);torch.save(state,path/'predictive_snapshot.pt')
                if eps is None:eps=state['standard_noise']
                else:assert torch.equal(eps,state['standard_noise'])
                info=json.loads((path/'fit.json').read_text());initials.append(info['before_sha256'])
                if not smoke and condition in ['A','B']:prefixes.append(model.prefix512_digest)
                rec=dict(seed=seed,condition=condition,rows=len(data),epochs=epochs,minibatches=calls,p_updates=model.p_steps,weight_updates=model.weights_steps,helper_updates=model.helper_calls,initial_digest=info['before_sha256'],prefix512_digest=getattr(model,'prefix512_digest',None),seconds=time.monotonic()-start,**extra)
                dump(path/'updates.json',rec);all_counts.append(rec)
                # Observational validation diagnostic only, never selects settings.
                with torch.no_grad():
                    mu=b.vmap(model.ICGNN.predict,in_dims=(0,0,None,0))(state['params'],state['buffers'],torch.tensor(val,dtype=torch.float32),state['weighted']).numpy().reshape(c['graphs'],len(val),4).mean(0)
                pd.DataFrame({'gene':GENES,'conditional_validation_rmse':np.sqrt(np.mean((mu-val)**2,axis=0))}).to_csv(path/'validation_diagnostics.csv',index=False)
                if smoke:
                    control=b.predict_samples(model,state);pred=b.predict_samples(model,state,'B',1.)
                    assert (pred[:,:,1]==0).all() and np.array_equal(control,b.predict_samples(model,state,'B',0.))
                    # Explicitly verify native masked log likelihood on actual D inputs.
                    xx=torch.tensor(np.concatenate([data,mask],1),dtype=torch.float32);raw=xx[:,:4];predicted=torch.zeros((4,len(xx),1,4))
                    model._current_intervention_mask=xx[:,4:];model._current_remaining=None
                    expected=(model.likelihoods['continuous'].log_prob(raw.unsqueeze(1)-predicted)*(1-xx[:,4:].unsqueeze(0).unsqueeze(-2))).sum(-1)
                    torch.testing.assert_close(model._log_prob(raw,predicted),expected);model._current_intervention_mask=None
                print('FIT_COMPLETE',seed,condition,rec,flush=True)
            finally:signal.alarm(0)
        assert len(set(initials))==1
        if not smoke:assert len(set(prefixes))==1,'A/B initial training trajectories differ'
    pd.DataFrame(all_counts).to_csv(out/'updates.csv',index=False)
    dump(out/'fit_lock.json',{'files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and 'model' not in p.relative_to(out).parts},'all_fits_before_B_evaluation':True,'smoke':smoke})
    if smoke:dump(out/'smoke_verification.json',{'passed':True,'loader_4_and_7':True,'masked_likelihood_matches':True,'actual_nonzero_target_retained':True,'B_evaluation_truth_not_generated':True})

def evaluate(out):
    assert not (out/'predictions.csv').exists();c=json.loads((out/'config.json').read_text());lock=json.loads((out/'fit_lock.json').read_text())
    for rel,h in lock['files'].items():assert sha(out/rel)==h
    rows=[];torch.set_num_threads(1);lab=b.load_scm()
    for seed in c['seeds']:
        folder=out/f'seed_{seed}';epsilon=np.random.default_rng(seed+20000).normal(size=(c['evaluation_cells'],4))
        tc=lab(n_cells=len(epsilon),exogenous_noise=epsilon).values;ti=lab(n_cells=len(epsilon),exogenous_noise=epsilon,target='B',alpha=1.).values
        np.savez_compressed(folder/'evaluation_truth.npz',standard_noise=epsilon,control=tc,intervention=ti)
        threshold=np.load(folder/'direction_thresholds.npy');td=ti.mean(0)-tc.mean(0)
        for condition in CONDITIONS+['zero_change']:
            if condition=='zero_change':pc=np.full(4,np.nan);pi=pc.copy();delta=np.zeros(4)
            else:
                model,state=restore_predictor(folder/condition);control=b.predict_samples(model,state);intervention=b.predict_samples(model,state,'B',1.)
                np.savez_compressed(folder/condition/'predictions.npz',control=control,intervention=intervention)
                pc=control.mean((0,1)).astype(float);pi=intervention.mean((0,1)).astype(float);delta=pi-pc
            for j,g in enumerate(GENES):rows.append(dict(seed=seed,condition=condition,gene=g,included=g!='B',true_control=tc.mean(0)[j],true_intervention=ti.mean(0)[j],predicted_control=pc[j],predicted_intervention=pi[j],true_change=td[j],predicted_change=delta[j],error=delta[j]-td[j],direction_threshold=threshold[j],true_direction=direction(td,threshold)[j],predicted_direction=direction(delta,threshold)[j]))
        pd.DataFrame([r for r in rows if r['seed']==seed]).to_csv(folder/'response.csv',index=False)
    frame=pd.DataFrame(rows);frame.to_csv(out/'predictions.csv',index=False);metrics=summarize(frame,c);metrics.to_csv(out/'metrics.csv',index=False)
    metrics.groupby('condition').rmse.agg(['mean','std','min','max']).to_csv(out/'summary.csv');dump(out/'decision.json',decision(metrics,c))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['smoke','fit','evaluate']);p.add_argument('--name',required=True);args=p.parse_args();assert Path(args.name).name==args.name
    out=ROOT/'results'/args.name;c=json.loads((ROOT/'config.json').read_text())
    if args.phase=='evaluate':evaluate(out)
    else:
        if args.phase=='smoke':c['seeds']=[9011]
        fit(out,c,args.phase=='smoke')
