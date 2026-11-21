"""Author GFlow/edge-entropy wiring; truth confined to simulator/evaluator.

Restart training is intentional: upstream repeated fit ignores new X.
This is not intervention-aware inference or a paper-performance reproduction.
"""
import argparse
import copy
import hashlib
import json
import pickle
import signal
import time
from pathlib import Path
_import_started=time.monotonic()
print('Loading author dependencies (CPU)',flush=True)
import author_adapter as a
import numpy as np
import pandas as pd
import networkx as nx
from utils import directed_shd, undirected_shd, directed_edge_f1_score
print(f'Author dependencies ready in {time.monotonic()-_import_started:.2f}s',flush=True)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def digest(x):
    return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()


class Laboratory:
    """Only this object owns ground truth and unseen intervention outcomes."""
    def __init__(self, seed, n, out):
        self.seed, self.out = seed, out
        args = a.Namespace(prior='uniform', graph='erdos_renyi_lingauss',
                           prior_kwargs={}, scorer_kwargs={}, num_variables=n,
                           num_edges=n, num_samples=128)
        _, self.initial, self.graph = a.get_scorer(args, rng=np.random.default_rng(seed))
        self.truth = nx.to_numpy_array(self.graph, nodelist=self.initial.columns, weight=None)
        pd.DataFrame(self.truth, index=self.initial.columns, columns=self.initial.columns).to_csv(out/'truth_evaluation_only.csv')
        dump(out/'simulator_cpds.json', {str(c.variable): {'evidence':list(c.evidence), 'mean':np.asarray(c.mean).tolist(), 'variance':float(c.variance)} for c in self.graph.get_cpds()})

    def observe(self, target, count=32, evaluation=False):
        name = self.initial.columns[target]
        graph = copy.deepcopy(self.graph)
        graph.remove_edges_from(list(graph.in_edges(name)))
        graph.remove_cpds(name)
        graph.add_cpds(a.LinearGaussianCPD(name, [0.], 0., []))
        # Shared candidate-specific random numbers; independent evaluation stream.
        seed = self.seed + 1000 + target + (10000 if evaluation else 0)
        return a.sample_from_linear_gaussian(graph, count, rng=np.random.default_rng(seed)).loc[:,self.initial.columns]

    def evaluate(self, posterior):
        truth = list(zip(*np.where(self.truth)))
        edges = [list(zip(*np.where(g))) for g in posterior]
        return {'directed_shd':float(np.mean([directed_shd(truth,e) for e in edges])),
                'undirected_shd':float(np.mean([undirected_shd(truth,e) for e in edges])),
                'directed_f1':float(np.mean([directed_edge_f1_score(truth,e) for e in edges])),
                'adjacency_disagreements':float(np.abs(posterior-self.truth).sum(axis=(1,2)).mean()),
                'expected_edges':float(posterior.sum(axis=(1,2)).mean())}


def fit(cls, data, out):
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out/'training.csv', index=False)
    model, losses = a.new_model(cls, data.columns)
    started = time.monotonic()
    signal.alarm(600)
    try:
        model.fit(data, max_epochs=a.CONFIG['updates_per_fit'])
        posterior = model.sample_models(n_samples=a.CONFIG['posterior_samples'])
    finally:
        signal.alarm(0)
    initial = model.gflownet.model.init(model.subkey, model.replay.dummy['adjacency'], model.replay.dummy['mask'])
    assert model.scorer.num_samples == len(data)
    assert model.graph is None  # supplied-data adapter never gives learner truth
    assert np.array_equal(np.asarray(model.scorer.data), data.values)
    assert int(model.state.steps) == a.CONFIG['updates_per_fit']
    assert len(losses) == a.CONFIG['updates_per_fit'] and np.isfinite(losses).all()
    assert all(nx.is_directed_acyclic_graph(nx.from_numpy_array(g,create_using=nx.DiGraph)) for g in posterior)
    assert a.parameter_sha(initial) != a.parameter_sha(model.params.online)
    np.save(out/'posterior.npy',posterior)
    np.save(out/'scorer_R.npy',model.scorer.R)
    pd.DataFrame({'update':range(1,len(losses)+1),'loss':losses}).to_csv(out/'loss.csv',index=False)
    # Trusted local checkpoint only. Includes target weights, optimizer and JAX RNG.
    with (out/'checkpoint.pkl').open('wb') as f:
        pickle.dump({'params':model.params,'state':model.state,'key':model.key,'subkey':model.subkey},f)
    info={'n_rows':len(data),'score_rows':model.scorer.num_samples,'updates':int(model.state.steps),
          'initial_parameter_sha':a.parameter_sha(initial),'parameter_sha':a.parameter_sha(model.params.online),
          'data_sha':digest(data.values),'scorer_R_sha':digest(model.scorer.R),
          'seconds':time.monotonic()-started,'loss_first':losses[0],'loss_last':losses[-1]}
    dump(out/'fit.json',info)
    return model,posterior,info


def rank(acquisition, columns, posterior):
    """Log the exact intermediate passed by author's entropy function."""
    captured={}
    original=acquisition.choose_based_on_edge_matrix
    def logged(cert,probs):
        captured['scores']=((1-cert)*probs*cert.sum(axis=0)).sum(axis=1)
        ranking=original(cert,probs)
        assert np.array_equal(ranking,np.argsort(captured['scores']))
        return ranking
    acquisition.choose_based_on_edge_matrix=logged
    try:
        with np.errstate(divide='ignore',invalid='ignore'):
            ranking=acquisition.edge_entropy(list(columns),posterior,n_query=len(columns))
    finally:
        acquisition.choose_based_on_edge_matrix=original
    assert np.isfinite(captured['scores']).all()
    return ranking,captured['scores']


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    parser.add_argument('--rounds',type=int,default=4)
    parser.add_argument('--updates',type=int,default=128)
    parser.add_argument('--variables',type=int,default=4)
    parser.add_argument('--seed',type=int,default=20261119)
    args=parser.parse_args()
    assert 1 <= args.rounds <= min(4,args.variables)
    out=Path(args.output).resolve(); out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    a.SEED=args.seed
    a.CONFIG.update(seed=args.seed, n_variables=args.variables, rounds=args.rounds,
                    updates_per_fit=args.updates, posterior_samples=64)
    dump(out/'config.json',a.CONFIG)
    lab=Laboratory(args.seed,args.variables,out)
    data=lab.initial.copy()
    data.to_csv(out/'initial_observations.csv',index=False)
    cls=a.load_author_estimator(); acquisition=a.load_acquisition()
    first,posterior,info=fit(cls,data,out/'initial')
    # Independent recreation actually trains again, rather than comparing a seed field.
    repeated,p2,i2=fit(cls,data.copy(),out/'initial_recreated')
    assert info['parameter_sha']==i2['parameter_sha']
    assert np.array_equal(posterior,p2)
    restored,_=a.new_model(cls,data.columns); restored.init_env(data)
    with (out/'initial/checkpoint.pkl').open('rb') as f: checkpoint=pickle.load(f)
    for key,value in checkpoint.items(): setattr(restored,key,value)
    p3=restored.sample_models(n_samples=a.CONFIG['posterior_samples'])
    assert np.array_equal(posterior,p3)
    checks={'initial_recreation_exact':True,'checkpoint_sampling_exact':True,
            'cpu_only':all(d.platform=='cpu' for d in a.jax.devices())}
    dump(out/'verification.json',checks)
    # Isolated regression probe, using only a deterministic transformation of
    # observed data. Neither probe state nor data is used by either comparison arm.
    probe_data=pd.concat([data, data.iloc[:32]*2],ignore_index=True)
    old_R=repeated.scorer.R.copy()
    signal.alarm(600)
    try:
        repeated.fit(probe_data,max_epochs=1)
    finally:
        signal.alarm(0)
    stale_rows=repeated.scorer.num_samples
    assert stale_rows==len(data) and np.array_equal(old_R,repeated.scorer.R)
    repaired=a.BGeScore(probe_data,a.UniformPrior())
    assert repaired.num_samples==len(probe_data) and not np.array_equal(old_R,repaired.R)
    dump(out/'stale_fit_regression.json',{'passed':True,'input_rows_second_fit':len(probe_data),
          'upstream_scorer_rows_after_second_fit':stale_rows,'upstream_R_unchanged':True,
          'fresh_scorer_rows':repaired.num_samples,'fresh_R_changed':True,
          'probe_excluded_from_comparison':True,'extra_probe_optimizer_updates':1})
    rows=[]; history=[]; score_rows=[]
    initial_metrics=lab.evaluate(posterior)
    for method in ['author_edge_entropy','random']:
        training=data.copy(); samples=posterior.copy(); available=list(range(args.variables)); prev=info
        rng=np.random.default_rng(args.seed+2000)
        rows.append(dict(method=method,round=0,selected='',**info,**initial_metrics))
        for r in range(1,args.rounds+1):
            ranking,scores=rank(acquisition,data.columns,samples)
            selected=int(next(i for i in ranking[::-1] if i in available)) if method=='author_edge_entropy' else int(rng.choice(available))
            for i,name in enumerate(data.columns):
                score_rows.append(dict(method=method,round=r,candidate=name,index=i,available=i in available,
                                       author_score=float(scores[i]),random_probability=1/len(available) if i in available else 0,
                                       selected=i==selected))
            # No truth, unseen candidate samples or evaluation data enters rank/fit.
            observed=lab.observe(selected)
            assert (observed.iloc[:,selected]==0).all()
            before=training.copy(); training=pd.concat([training,observed],ignore_index=True)
            assert np.array_equal(training.iloc[:len(before)].values,before.values)
            dest=out/method/f'round_{r:02d}';dest.mkdir(parents=True)
            observed.to_csv(dest/'added_data.csv',index=False)
            model,samples,fit_info=fit(cls,training,dest)
            assert fit_info['initial_parameter_sha']==info['initial_parameter_sha']
            assert fit_info['scorer_R_sha']!=prev['scorer_R_sha']
            assert fit_info['parameter_sha']!=prev['parameter_sha']
            rows.append(dict(method=method,round=r,selected=data.columns[selected],**fit_info,**lab.evaluate(samples)))
            history.append(dict(method=method,round=r,selected_index=selected,selected_gene=data.columns[selected],
                                available_before=available.copy(),rows_before=len(before),rows_added=len(observed),rows_after=len(training)))
            available.remove(selected);prev=fit_info
            pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
            pd.DataFrame(score_rows).to_csv(out/'candidate_scores.csv',index=False)
            dump(out/'selection_history.json',history)
            print(json.dumps(rows[-1]),flush=True)
    # Independent held-out responses are delivery artifacts; no model response API exists.
    for target in range(args.variables):
        lab.observe(target,128,evaluation=True).to_csv(out/f'evaluation_only_ko_{data.columns[target]}.csv',index=False)
    checks.update(all_scorer_rows_and_values_verified=True,all_initial_weights_equal=True,
                  all_rounds_updated_scorer_and_weights=True,all_losses_finite_and_samples_dags=True,
                  candidate_sets_without_replacement=True,heldout_responses_not_used=True)
    dump(out/'verification.json',checks)
    dump(out/'completion.json',{'seconds':time.monotonic()-start,'rounds_per_method':args.rounds,
         'fits':2+2*args.rounds,'response_prediction':'unsupported; no RMSE computed'})
    print('COMPLETE',time.monotonic()-start,flush=True)


if __name__=='__main__': main()
