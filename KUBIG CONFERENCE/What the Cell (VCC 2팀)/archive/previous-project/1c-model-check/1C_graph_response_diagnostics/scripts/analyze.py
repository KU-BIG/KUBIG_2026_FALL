import os,sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parent
sys.dont_write_bytecode=True
os.environ.update(MPLBACKEND='Agg',MPLCONFIGDIR=str(ROOT/'cache/mpl'),XDG_CACHE_HOME=str(ROOT/'cache'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
sys.path.insert(0,str(REPO/'1A_bayesdag_extension/scripts'))
import bayesdag_extension as b
from inspect_initial import restore_predictor
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=lambda z:z.item()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def reject(*args,**kw):raise AssertionError('Training/posterior extraction prohibited in this analysis')
for name in ['run_train','get_weighted_adj_matrix','_posterior_p_sample','_posterior_weights_sample','_train_helper_network']:
    setattr(b.ConditionalInterventionBayesDAG,name,reject)

def paths(adj,start,end):
    result=[]
    def walk(route):
        if route[-1]==end:result.append(route);return
        for dest in np.flatnonzero(adj[route[-1]]):
            if dest not in route:walk(route+[int(dest)])
    walk([start]);return result

def dag(adj):
    indegree=adj.sum(0).copy();q=list(np.flatnonzero(indegree==0));seen=[]
    while q:
        node=q.pop();seen.append(node)
        for j in np.flatnonzero(adj[node]):
            indegree[j]-=1
            if indegree[j]==0:q.append(j)
    return len(seen)==4

def main():
 c=json.loads((ROOT/'config.json').read_text());src=REPO/c['source_run'];out=ROOT/'results';out.mkdir(exist_ok=False)
 torch.set_num_threads(1);genes=list('ABCD');rows=[];graphrows=[];validation=[];jacrows=[];groups=[];decomp=[]
 original=pd.read_csv(src/'predictions.csv');metrics=pd.read_csv(src/'metrics.csv')
 false=original[(original.condition=='D')&original.gene.isin(['A','C'])].copy();false['false_effect']=false.predicted_direction!='near_zero';false.to_csv(out/'original_false_effects.csv',index=False)
 assert set(false[false.false_effect].seed)=={20261127}
 # Explicit one-edge directional aggregation test; does not alter any saved graph.
 toy=np.zeros((4,4));toy[1,0]=2.;embedded=np.array([3.,5.,7.,11.]);assert np.array_equal(toy.T@embedded,[10.,0.,0.,0.])
 for seed in c['seeds']:
    folder=src/f'seed_{seed}';path=folder/'D';before=sha(path/'predictive_snapshot.pt');model,state=restore_predictor(path)
    weighted=state['weighted'].numpy();adj=weighted!=0;assert adj.shape==(8,4,4)
    control=b.predict_samples(model,state);intervention=b.predict_samples(model,state,'B',1.)
    stored=np.load(path/'predictions.npz');np.testing.assert_array_equal(control,stored['control']);np.testing.assert_array_equal(intervention,stored['intervention'])
    assert control.shape==(8,512,4) and (intervention[:,:,1]==0).all()
    old_delta=intervention.mean((0,1)).astype(float)-control.mean((0,1)).astype(float)
    truth=np.load(folder/'evaluation_truth.npz');td=truth['intervention'].mean(0)-truth['control'].mean(0)
    threshold=np.load(folder/'direction_thresholds.npy');np.testing.assert_array_equal(td[[0,2]],np.zeros(2))
    originalrows=original[(original.seed==seed)&(original.condition=='D')].set_index('gene').loc[genes]
    np.testing.assert_allclose(old_delta,originalrows.predicted_change,atol=1e-14,rtol=0)
    rmse=float(np.sqrt(np.mean((old_delta[[0,2,3]]-td[[0,2,3]])**2)))
    np.testing.assert_allclose(rmse,metrics[(metrics.seed==seed)&(metrics.condition=='D')].rmse.item(),atol=1e-14,rtol=0)
    means0=control.astype(np.float64).mean(1);means1=intervention.astype(np.float64).mean(1);deltas=means1-means0
    regroup=deltas.mean(0);np.testing.assert_allclose(regroup,old_delta,atol=c['reaggregation_atol'],rtol=c['reaggregation_rtol'])
    no_path_max=0.;isolated_max=0.;nonedge_jac_max=0.;nonzero_edge_jac=0
    for k in range(8):
        assert dag(adj[k]) and not np.diag(adj[k]).any()
        edges=[genes[i]+'→'+genes[j] for i,j in zip(*np.where(adj[k]))]
        graphrows.append(dict(seed=seed,training_condition='D',sample_id=k,sample_weight=.125,edges=';'.join(edges),graph_binary_key=''.join(map(str,adj[k].astype(int).ravel())),weighted_sha=b.digest_tensors([state['weighted'][k]]),parameters_sha=b.digest_tensors([p[k] for p in state['params']]),buffers_sha=b.digest_tensors([p[k] for p in state['buffers']]),noise_sha=b.digest_tensors([state['noise'][k]])))
        # Replay each untouched graph/parameter/noise tuple independently.
        single={**state,'weighted':state['weighted'][k:k+1],'params':tuple(p[k:k+1] for p in state['params']),'buffers':tuple(p[k:k+1] for p in state['buffers']),'noise':state['noise'][k:k+1]}
        for target,expected in [(None,control[k]),('B',intervention[k])]:
            x=b.predict_samples(model,single,target,0. if target is None else 1.)[0]
            isolated_max=max(isolated_max,float(abs(x-expected).max()));np.testing.assert_allclose(x,expected,atol=1e-6,rtol=1e-6)
        # One-step Jacobian: output row, input column. Allowed entries = adj.T.
        xx=torch.tensor(means0[k],dtype=torch.float32,requires_grad=True)
        def mechanism(z):return model.ICGNN.predict(tuple(p[k] for p in state['params']),tuple(p[k] for p in state['buffers']),z[None,:],state['weighted'][k]).reshape(4)
        jac=torch.autograd.functional.jacobian(mechanism,xx).detach().numpy()
        bad=float(abs(jac[~adj[k].T]).max());nonedge_jac_max=max(nonedge_jac_max,bad);assert bad<=c['jacobian_nonedge_atol']
        nonzero_edge_jac+=int((abs(jac[adj[k].T])>c['jacobian_nonedge_atol']).sum())
        for target in range(4):
            for source in range(4):jacrows.append(dict(seed=seed,sample_id=k,source_gene=genes[source],target_gene=genes[target],edge=bool(adj[k,source,target]),derivative=float(jac[target,source])))
        for gene in c['targets']:
            j=genes.index(gene);routes=paths(adj[k],1,j);cellmax=float(abs(intervention[k,:,j]-control[k,:,j]).max())
            if not routes:no_path_max=max(no_path_max,cellmax);assert cellmax<=c['no_path_cell_atol']
            delta=deltas[k,j];rows.append(dict(seed=seed,training_condition='D',sample_id=k,response_gene=gene,sample_weight=.125,edges=';'.join(edges),direct_edge=bool(adj[k,1,j]),path_exists=bool(routes),paths=';'.join('→'.join(genes[z] for z in r) for r in routes),control_mean=means0[k,j],intervention_mean=means1[k,j],delta=delta,weighted_contribution=delta/8,true_delta=td[j],direction_threshold=threshold[j],direction='near_zero' if abs(delta)<=threshold[j] else ('up' if delta>0 else 'down'),cell_max_absolute_change=cellmax))
    assert nonzero_edge_jac>0 and sha(path/'predictive_snapshot.pt')==before
    validation.append(dict(seed=seed,prediction_samples_exact=True,original_rmse=rmse,regrouped_rmse=float(np.sqrt(np.mean((regroup[[0,2,3]]-td[[0,2,3]])**2))),max_regrouping_delta_difference=float(abs(regroup-old_delta).max()),isolated_sample_max_difference=isolated_max,no_path_cell_max=no_path_max,nonedge_jacobian_max=nonedge_jac_max,nonzero_edge_jacobians=nonzero_edge_jac))
 frame=pd.DataFrame(rows);frame.to_csv(out/'sample_responses.csv',index=False);graphs=pd.DataFrame(graphrows);graphs.to_csv(out/'graph_samples.csv',index=False);pd.DataFrame(jacrows).to_csv(out/'orientation_jacobians.csv',index=False)
 graphs.groupby(['seed','graph_binary_key','edges'],dropna=False).agg(count=('sample_id','size'),empirical_weight=('sample_weight','sum')).to_csv(out/'graph_frequencies.csv')
 for (seed,gene),g in frame.groupby(['seed','response_gene']):
    total=g.weighted_contribution.sum();true=g.true_delta.iloc[0]
    for present in [False,True]:
        h=g[g.path_exists==present];contribution=h.weighted_contribution.sum()
        groups.append(dict(seed=seed,training_condition='D',response_gene=gene,path_exists=present,count=len(h),sample_fraction=len(h)/8,conditional_mean_delta=h.delta.mean() if len(h) else np.nan,weighted_contribution=contribution,total_delta=total,signed_fraction_of_total=contribution/total if abs(total)>c['ratio_epsilon'] else np.nan,true_delta=true,positive_numeric=int((h.delta>c['no_path_cell_atol']).sum()),negative_numeric=int((h.delta<-c['no_path_cell_atol']).sum()),near_zero_numeric=int((abs(h.delta)<=c['no_path_cell_atol']).sum()),below_truth_magnitude_count=int((abs(h.delta)<abs(true)).sum()) if gene=='D' else np.nan))
    if gene=='D':
        yes=g[g.path_exists];no=g[~g.path_exists];f0=len(no)/8;f1=len(yes)/8;mu1=yes.delta.mean() if len(yes) else 0.;mu0=no.delta.mean() if len(no) else 0.
        missing=f0*(-true);present=f1*(mu1-true);absent_residual=f0*mu0
        assert abs(missing+present+absent_residual-(total-true))<1e-12
        decomp.append(dict(seed=seed,training_condition='D',response_gene='D',path_count=len(yes),absent_count=len(no),true_delta=true,total_delta=total,path_present_mean=mu1 if len(yes) else np.nan,path_present_min=yes.delta.min(),path_present_max=yes.delta.max(),signed_bias=total-true,missing_path_accounting_term=missing,present_path_accounting_term=present,absent_response_residual=absent_residual,cancellation_magnitude=float(g.weighted_contribution.abs().sum()-abs(total))))
 group=pd.DataFrame(groups);group.to_csv(out/'path_groups.csv',index=False);pd.DataFrame(decomp).to_csv(out/'gene_D_decomposition.csv',index=False)
 # Verify serialized contribution tables by re-reading, independent of in-memory grouping.
 disk=pd.read_csv(out/'sample_responses.csv');replayed=[]
 for seed,g in disk.groupby('seed'):
    delta=g.groupby('response_gene').weighted_contribution.sum().reindex(['A','C','D']).values
    old=original[(original.seed==seed)&(original.condition=='D')].set_index('gene').loc[['A','C','D']]
    np.testing.assert_allclose(delta,old.predicted_change,atol=c['reaggregation_atol'],rtol=c['reaggregation_rtol'])
    score=float(np.sqrt(np.mean((delta-old.true_change.values)**2)));oldscore=metrics[(metrics.seed==seed)&(metrics.condition=='D')].rmse.item();assert abs(score-oldscore)<c['reaggregation_atol']
    replayed.append(dict(seed=seed,original_rmse=oldscore,reaggregated_rmse=score,difference=score-oldscore))
 pd.DataFrame(replayed).to_csv(out/'reaggregated_metrics.csv',index=False)
 fig,axes=plt.subplots(3,3,figsize=(12,9))
 for i,seed in enumerate(c['seeds']):
    for j,gene in enumerate(c['targets']):
        ax=axes[i,j];g=frame[(frame.seed==seed)&(frame.response_gene==gene)]
        ax.bar(g.sample_id,g.delta,color=['#2778a5' if z else '#bbbbbb' for z in g.path_exists]);ax.axhline(g.true_delta.iloc[0],color='black',ls='--',label='SCM truth')
        ax.axhspan(-g.direction_threshold.iloc[0],g.direction_threshold.iloc[0],color='#dddddd',alpha=.4)
        ax.set(title=f'Seed {seed}: gene {gene}',xticks=range(8),xlabel='Saved sample index',ylabel='Mean change')
 fig.suptitle('Training condition D only | blue: B path present; gray: absent',fontsize=13);fig.tight_layout(rect=(0,0,1,.96));fig.savefig(out/'sample_response_paths.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,4));dd=pd.DataFrame(decomp);x=np.arange(3)
 ax.bar(x,dd.missing_path_accounting_term,label='Absent-path mixture term');ax.bar(x,dd.present_path_accounting_term,bottom=dd.missing_path_accounting_term,label='Present-path response term')
 ax.set(xticks=x,xticklabels=c['seeds'],ylabel='Signed underprediction bias',title='Gene D, training condition D: arithmetic decomposition');ax.legend();fig.tight_layout();fig.savefig(out/'gene_D_bias_decomposition.png',dpi=170);plt.close(fig)
 dump(out/'verification.json',{'passed':True,'training_calls':0,'posterior_resampling_calls':0,'condition':'D','graph_samples':24,'response_rows':len(frame),'row_is_cause_column_is_effect':True,'toy_orientation_passed':True,'numerical_atol':c['reaggregation_atol'],'no_path_cell_atol':c['no_path_cell_atol'],'checks':validation})
 print(group.to_string(index=False));print(pd.DataFrame(decomp).to_string(index=False));print('VERIFIED')
if __name__=='__main__':main()
