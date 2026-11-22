"""Recompute saved selections, responses, full-B RMSE and data provenance."""
import argparse,json,hashlib
from pathlib import Path
from bayesdag_extension import ROOT,GENES,np,pd,torch,load_scm,rank_candidates,predict_samples
from inspect_initial import restore_predictor
from run_four_round import BASE,TARGETS,observe,choose,evaluate,snapshot_sha,experiment_seed

def verify(out):
    torch.set_num_threads(1)
    c=json.loads((out/'config.json').read_text());seed=c['seed'];lab=load_scm()
    assert c['evaluation_alpha']==1 and c['actual_alpha']==.5 and c['assumed_alpha']==1
    assert c['likelihood_mode']=='masked' and c['candidates']==TARGETS and c['replacement']
    truth=dict(np.load(out/'evaluation_only.npz'))
    assert np.array_equal(truth['control'],lab(n_cells=4096,seed=seed+9000).values)
    assert np.array_equal(truth['full'],lab(n_cells=4096,seed=seed+9000,target='B',alpha=1).values)
    assert (truth['full'][:,1]==0).all()
    initial=pd.read_csv(out/'initial/training.csv').values
    np.testing.assert_allclose(initial,lab(n_cells=128,seed=seed).values,atol=1e-14,rtol=1e-14)
    model,initial_state=restore_predictor(out/'initial')
    repeated=torch.load(out/'initial_recreated/predictive_snapshot.pt',map_location='cpu')
    assert snapshot_sha(initial_state)==snapshot_sha(repeated)
    assert json.loads((out/'initial/fit.json').read_text())['after_sha256']==json.loads((out/'initial_recreated/fit.json').read_text())['after_sha256']
    starts=json.loads((out/'branch_initial_states.json').read_text())
    for k in ['data_sha256','mask_sha256','model_sha256','snapshot_sha256']:assert starts[0][k]==starts[1][k]
    assert starts[0]['snapshot_sha256']==snapshot_sha(initial_state)
    metrics=pd.read_csv(out/'metrics.csv');scores=pd.read_csv(out/'candidate_scores.csv')
    history=json.loads((out/'selection_history.json').read_text())
    budgets={};shared={};new_repeat_checks=[];recomputed=[]
    for strategy in ['project_response_disagreement','random']:
        prev=out/'initial';x=initial.copy();m=np.zeros_like(x);counts={g:0 for g in TARGETS}
        rng=np.random.default_rng(seed+2000);rows=metrics[metrics.strategy==strategy]
        assert rows['round'].tolist()==list(range(c['rounds']+1))
        for row in rows.to_dict('records'):
            r=row['round'];folder=out/'initial' if r==0 else out/strategy/f'round_{r:02d}'
            if r:
                pm,ps=restore_predictor(prev);table=rank_candidates(pm,ps,TARGETS,1.)
                stored=scores[(scores.strategy==strategy)&(scores['round']==r)]
                assert stored.target.tolist()==TARGETS and (stored.assumed_alpha==1).all()
                np.testing.assert_allclose(table.project_response_disagreement,stored.project_response_disagreement,rtol=1e-10,atol=1e-12)
                assert (stored.uniform_probability==1/3).all()
                selected=choose(table,strategy,rng);assert selected==row['selected'] and selected!='B'
                assert stored[stored.selected].target.tolist()==[selected]
                counts[selected]+=1;occ=counts[selected];assert occ==row['occurrence']
                h=[h for h in history if h['strategy']==strategy and h['round']==r][0]
                assert h['occurrence']==occ and h['experiment_seed']==experiment_seed(seed,selected,occ)
                added=pd.read_csv(folder/'added_data.csv').values
                expected=observe(lab,seed,selected,occ)
                np.testing.assert_allclose(added,expected,rtol=1e-14,atol=1e-14)
                assert hashlib.sha256(np.ascontiguousarray(expected).tobytes()).hexdigest()==h['added_data_sha256']
                key=(selected,occ)
                if key in shared:assert np.array_equal(added,shared[key])
                shared[key]=added.copy()
                if occ>1:
                    assert not np.array_equal(added,shared[(selected,occ-1)])
                    new_repeat_checks.append({'strategy':strategy,'target':selected,'occurrence':occ,'new_samples':True})
                addmask=np.zeros_like(added);addmask[:,GENES.index(selected)]=1
                assert np.array_equal(addmask,pd.read_csv(folder/'added_intervention_mask.csv').values)
                x=np.concatenate([x,added]);m=np.concatenate([m,addmask])
            training=pd.read_csv(folder/'training.csv').values;mask=pd.read_csv(folder/'intervention_mask.csv').values
            np.testing.assert_allclose(training,x,rtol=1e-14,atol=1e-14)
            assert np.array_equal(mask,m) and not mask[:,1].any()
            assert len(training)==128+32*r==row['n_rows']
            info=json.loads((folder/'fit.json').read_text())
            assert info['epochs']==c['epochs'] and info['chains']==4 and info['likelihood_mode']=='masked' and not info['alpha_in_likelihood']
            assert info['all_training_values_and_masks_verified']
            budgets[(strategy,r)]=[info[k] for k in ['epochs','n_rows','before_sha256','training_p_updates','training_weight_updates','posterior_p_updates','posterior_weight_updates']]
            model,state=restore_predictor(folder)
            assert snapshot_sha(state)==info['snapshot_sha256']
            assert torch.equal(initial_state['standard_noise'],state['standard_noise'])
            expected_noise=(state['base_mean']+state['base_logscale'].exp()*state['standard_noise']).reshape(8,128,4)
            assert torch.allclose(expected_noise,state['noise'],atol=1e-6,rtol=1e-6)
            frame,err,zero=evaluate(model,state,truth);stored=pd.read_csv(folder/'evaluation.csv')
            assert (stored.evaluation_alpha==1).all() and (stored.evaluation_target=='B').all()
            assert stored[stored.included_in_rmse].gene.tolist()==TARGETS
            cols=['predicted_control_mean','predicted_intervention_mean','predicted_change','true_change']
            np.testing.assert_allclose(frame[cols],stored[cols],atol=1e-10,rtol=1e-10)
            # Independent metric formula over saved coordinate errors (not evaluation()).
            included=stored[stored.included_in_rmse]
            independent=float(np.sqrt(np.sum((included.predicted_change-included.true_change)**2)/3))
            assert np.isclose(err,row['B_full_non_target_response_rmse'],atol=1e-10,rtol=1e-10)
            assert np.isclose(independent,err,atol=1e-10,rtol=1e-10)
            assert np.isclose(zero,row['zero_change_rmse'],atol=1e-10,rtol=1e-10)
            recomputed.append({'strategy':strategy,'round':r,'B_full_non_target_response_rmse':err})
            prev=folder
    for r in range(c['rounds']+1):assert budgets[('random',r)]==budgets[('project_response_disagreement',r)]
    if c['rounds']==4:
        assert len(new_repeat_checks)>=2
        for strategy in ['random','project_response_disagreement']:assert any(q['strategy']==strategy for q in new_repeat_checks)
    result={'passed':True,'metric_rows_recomputed':len(recomputed),'selections_recomputed':len(history),
        'B_full_only_non_target_metric':True,'B_intervention_absent_from_training':True,
        'initial_states_equal_and_recreated':True,'matched_training_and_sampling_budgets':True,
        'fixed_prediction_random_innovations':True,'same_target_occurrence_shared_samples':True,
        'repeat_checks':new_repeat_checks,'every_training_row_and_mask_verified':True}
    pd.DataFrame(recomputed).to_csv(out/'recomputed_metrics.csv',index=False)
    (out/'artifact_verification.json').write_text(json.dumps(result,indent=2))
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.6))
    for strategy,group in metrics.groupby('strategy',sort=False):
        ax.plot(group['round'],group.B_full_non_target_response_rmse,'o-',label=strategy)
    ax.axhline(metrics.zero_change_rmse.iloc[0],color='gray',ls='--',label='zero-change baseline')
    ax.set(xlabel='Round',ylabel='Mean-response RMSE on A/C/D',xticks=range(c['rounds']+1),
           title='Held-out B: 100% suppression only | assumed 100%, actual 50%')
    ax.grid(alpha=.25);ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
    print(json.dumps(result),flush=True)
    print(metrics[['strategy','round','selected','occurrence','B_full_non_target_response_rmse']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args()
    assert Path(a.name).name==a.name
    verify(BASE/a.name)
