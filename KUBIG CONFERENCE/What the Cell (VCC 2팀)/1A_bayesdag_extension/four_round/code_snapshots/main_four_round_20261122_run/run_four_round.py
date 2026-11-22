"""Four-round project-response acquisition, replacement, held-out full B KO.
Existing BayesDAG neural net and masked training are reused without edits.
"""
import argparse, copy, hashlib, json, signal, time
from pathlib import Path
from bayesdag_extension import (ROOT, GENES, np, pd, torch, vmap, fit_model,
    load_scm, model_digest, predict_samples, rank_candidates)

TARGETS = ['A','C','D']
BASE = ROOT/'four_round'

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2))

def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def snapshot_sha(s):
    h=hashlib.sha256()
    for key in ['weighted','params','buffers','noise']:
        items=s[key] if isinstance(s[key],tuple) else (s[key],)
        for x in items:h.update(x.detach().numpy().tobytes())
    return h.hexdigest()

def experiment_seed(seed, target, occurrence):
    assert target in TARGETS and occurrence>=1
    return int(np.random.SeedSequence([seed,3000,GENES.index(target),occurrence]).generate_state(1)[0])

def observe(lab, seed, target, occurrence):
    return lab(n_cells=32,seed=experiment_seed(seed,target,occurrence),target=target,alpha=.5).values

def choose(scores, strategy, rng):
    if strategy=='random':return str(rng.choice(TARGETS))
    return sorted(scores.to_dict('records'),key=lambda d:(-d['project_response_disagreement'],GENES.index(d['target'])))[0]['target']

def freeze_fixed(model, seed):
    """Native posterior extraction on a copy; reset noise RNG separately.
    Normal base noise uses the exact same standard innovations at every stage.
    Learned means/scales may change; this is common random numbers, not fixed variance.
    """
    before=model_digest(model);candidate=copy.deepcopy(model)
    torch.manual_seed(seed+100);np.random.seed(seed+100)
    p0,w0=candidate.p_steps,candidate.weights_steps
    weighted,params,buffers=candidate.get_weighted_adj_matrix(samples=8)
    base=candidate.likelihoods['continuous']
    torch.manual_seed(seed+110)
    noise=candidate._sample_base(8*128).reshape(8,128,4)
    torch.manual_seed(seed+110)
    eps=torch.distributions.Normal(torch.zeros_like(base.mean_base),torch.ones_like(base.logscale_base)).sample((256,))
    expected=(base.mean_base+base.logscale_base.exp()*eps).reshape(8,128,4)
    assert torch.allclose(noise,expected,atol=1e-6,rtol=1e-6)
    result={'weighted':weighted.detach().clone(),'params':tuple(p.detach().clone() for p in params),
            'buffers':tuple(b.detach().clone() for b in buffers),'noise':noise.detach().clone(),
            'standard_noise':eps.detach().clone(),'base_mean':base.mean_base.detach().clone(),
            'base_logscale':base.logscale_base.detach().clone(),'seed':seed+100,'noise_seed':seed+110}
    assert before==model_digest(model)
    return result,{'posterior_p_updates':candidate.p_steps-p0,'posterior_weight_updates':candidate.weights_steps-w0}

def train(data,mask,path,seed,epochs):
    signal.alarm(180);start=time.monotonic()
    try:
        model=fit_model(data,mask,path,seed,epochs=epochs,chains=4,likelihood_mode='masked')
        assert model.train_data.shape==(len(data),8)
        assert np.array_equal(model.train_data[:,:4].numpy(),data.astype(np.float32))
        assert np.array_equal(model.train_data[:,4:].numpy(),mask.astype(np.float32))
        assert not mask[:,1].any()
        state,extra=freeze_fixed(model,seed)
        torch.save(state,path/'predictive_snapshot.pt')
        np.save(path/'adjacency.npy',(state['weighted'].numpy()!=0).astype(int))
        info=json.loads((path/'fit.json').read_text())
        info.update(extra,training_p_updates=model.p_steps,training_weight_updates=model.weights_steps,
                    snapshot_sha256=snapshot_sha(state),total_fit_and_freeze_seconds=time.monotonic()-start,
                    all_training_values_and_masks_verified=True)
        write_json(path/'fit.json',info)
    finally:signal.alarm(0)
    return model,state,info

def evaluate(model,state,truth):
    control=predict_samples(model,state).mean((0,1))
    full_samples=predict_samples(model,state,'B',1.)
    assert (full_samples[:,:,1]==0).all()
    full=full_samples.mean((0,1));delta=full-control
    true_delta=truth['full'].mean(0)-truth['control'].mean(0)
    table=pd.DataFrame({'evaluation_target':'B','evaluation_alpha':1.,'gene':GENES,
        'predicted_control_mean':control,'predicted_intervention_mean':full,
        'predicted_change':delta,'true_control_mean':truth['control'].mean(0),
        'true_intervention_mean':truth['full'].mean(0),'true_change':true_delta,
        'included_in_rmse':[True,False,True,True]})
    # Preserve the exact float32 prediction values in CSV via float64 formatting.
    # This changes serialization only, not model arithmetic or the metric.
    for col in table.select_dtypes(include=['float32']).columns:table[col]=table[col].astype('float64')
    ix=[0,2,3]
    return table,float(np.sqrt(np.mean((delta[ix]-true_delta[ix])**2))),float(np.sqrt(np.mean(true_delta[ix]**2)))

def functional_checks(model,state,lab,seed):
    control=predict_samples(model,state)
    native=vmap(model.ICGNN.simulate_SEM,in_dims=(0,0,0,0,None,None))(
        state['params'],state['buffers'],state['noise'],state['weighted'],None,None).detach().numpy()
    assert np.array_equal(control,native)
    mask=torch.tensor([False,True,False,False])
    native_full=vmap(model.ICGNN.simulate_SEM,in_dims=(0,0,0,0,None,None))(
        state['params'],state['buffers'],state['noise'],state['weighted'],mask,torch.zeros(1)).detach().numpy()
    assert np.array_equal(predict_samples(model,state,'B',1.),native_full)
    a1=observe(lab,seed,'A',1);a2=observe(lab,seed,'A',2)
    assert not np.array_equal(a1,a2) and np.array_equal(a1,observe(lab,seed,'A',1))
    assert np.array_equal(control,predict_samples(model,state,'B',0.))
    before=model_digest(model);rank_candidates(model,state,TARGETS,1.);assert before==model_digest(model)
    return {'native_control_and_full_B_match':True,'alpha_zero_control_match':True,
            'repeated_target_fresh_samples':True,'same_target_occurrence_same_samples':True,
            'selection_does_not_mutate_model':True}

def execute(out,seed,epochs,rounds):
    out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    config={'seed':seed,'epochs':epochs,'rounds':rounds,'chains':4,'graphs':8,'samples_per_graph':128,
        'initial_rows':128,'rows_per_round':32,'candidates':TARGETS,'replacement':True,
        'assumed_alpha':1.,'actual_alpha':.5,'likelihood_mode':'masked','alpha_in_learning':False,
        'evaluation_target':'B','evaluation_alpha':1.,'evaluation_genes':['A','C','D'],
        'evaluation_scm_cells':4096,'evaluation_scm_seed':seed+9000,'noise_seed':seed+110,
        'posterior_seed':seed+100,'random_selection_seed':seed+2000,
        'experiment_seed_rule':'SeedSequence([seed,3000,GENES.index(target),one_based_occurrence]).generate_state(1)[0]',
        'selection':'project_response_disagreement (project criterion, not paper edge-entropy or EIG)',
        'retraining':'restart from same seed on accumulated data','batch_size':32,'sinkhorn_n_iter':100,
        'lambda_sparse':1.,'sparse_init':True,'standardize_mean':False,'standardize_std':False,
        'per_fit_timeout_seconds':180,'budget_chosen_before_evaluation':True,'torch':torch.__version__}
    write_json(out/'config.json',config)
    lab=load_scm();data=lab(n_cells=128,seed=seed).values;mask=np.zeros_like(data)
    # Evaluation-only arrays never enter train() or rank_candidates().
    truth={'control':lab(n_cells=4096,seed=seed+9000).values,
           'full':lab(n_cells=4096,seed=seed+9000,target='B',alpha=1.).values}
    np.savez(out/'evaluation_only.npz',**truth)
    first,state,initial_info=train(data,mask,out/'initial',seed,epochs)
    checks=functional_checks(first,state,lab,seed)
    repeat,repeated,repeat_info=train(data,mask,out/'initial_recreated',seed,epochs)
    assert model_digest(first)==model_digest(repeat) and snapshot_sha(state)==snapshot_sha(repeated)
    checks['initial_training_and_prediction_recreated_exactly']=True
    del repeat,repeated
    frame,error,zero=evaluate(first,state,truth);frame.to_csv(out/'initial/evaluation.csv',index=False)
    first_hash=model_digest(first);state_hash=snapshot_sha(state)
    metrics=[];history=[];tables=[];starts=[]
    def persist():
        pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
        if tables:pd.concat(tables).to_csv(out/'candidate_scores.csv',index=False)
        write_json(out/'selection_history.json',history)
    for strategy in ['project_response_disagreement','random']:
        x=data.copy();m=mask.copy();model=first;current=copy.deepcopy(state)
        counts={g:0 for g in TARGETS};rng=np.random.default_rng(seed+2000)
        starts.append({'strategy':strategy,'data_sha256':array_sha(x),'mask_sha256':array_sha(m),
                       'model_sha256':model_digest(model),'snapshot_sha256':snapshot_sha(current)})
        metrics.append({'strategy':strategy,'round':0,'selected':'','occurrence':0,'n_rows':128,
                        'B_full_non_target_response_rmse':error,'zero_change_rmse':zero})
        persist()
        for r in range(1,rounds+1):
            scores=rank_candidates(model,current,TARGETS,1.)
            selected=choose(scores,strategy,rng);counts[selected]+=1;occ=counts[selected]
            scores['strategy']=strategy;scores['round']=r;scores['selected']=scores.target==selected
            scores['uniform_probability']=1/3;tables.append(scores)
            added=observe(lab,seed,selected,occ);added_mask=np.zeros_like(added);added_mask[:,GENES.index(selected)]=1
            previous=x.copy();x=np.concatenate([x,added]);m=np.concatenate([m,added_mask])
            assert np.array_equal(x[:len(previous)],previous) and not m[:,1].any()
            folder=out/strategy/f'round_{r:02d}'
            model,current,info=train(x,m,folder,seed,epochs)
            assert info['before_sha256']==initial_info['before_sha256']
            assert torch.equal(state['standard_noise'],current['standard_noise'])
            pd.DataFrame(added,columns=GENES).to_csv(folder/'added_data.csv',index=False)
            pd.DataFrame(added_mask,columns=GENES).to_csv(folder/'added_intervention_mask.csv',index=False)
            frame,err,z=evaluate(model,current,truth);frame.to_csv(folder/'evaluation.csv',index=False)
            history.append({'strategy':strategy,'round':r,'selected':selected,'occurrence':occ,
                'experiment_seed':experiment_seed(seed,selected,occ),'actual_alpha':.5,'assumed_alpha':1.,
                'rows_added':32,'rows_after':len(x),'added_data_sha256':array_sha(added),
                'training_seconds':info['total_fit_and_freeze_seconds']})
            metrics.append({'strategy':strategy,'round':r,'selected':selected,'occurrence':occ,'n_rows':len(x),
                'B_full_non_target_response_rmse':err,'zero_change_rmse':z})
            persist();print(json.dumps(metrics[-1]),flush=True)
    assert model_digest(first)==first_hash and snapshot_sha(state)==state_hash
    for key in ['data_sha256','mask_sha256','model_sha256','snapshot_sha256']:assert starts[0][key]==starts[1][key]
    write_json(out/'branch_initial_states.json',starts)
    checks.update(initial_state_equal_and_preserved=True,training_values_and_masks_verified=True,
                  fixed_standard_prediction_noise=True,evaluation_B_not_intervened_in_training=True)
    write_json(out/'functional_verification.json',checks)
    write_json(out/'completion.json',{'completed':True,'seconds':time.monotonic()-start,'rounds_per_method':rounds,
        'metric_rows':len(metrics),'selections':len(history),'paper_performance_reproduction':False})
    print('COMPLETE',time.monotonic()-start,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--seed',type=int,default=20261119)
    p.add_argument('--epochs',type=int,default=128);p.add_argument('--rounds',type=int,default=4)
    a=p.parse_args();assert Path(a.name).name==a.name and 1<=a.rounds<=4 and a.epochs>0
    execute(BASE/a.name,a.seed,a.epochs,a.rounds)
