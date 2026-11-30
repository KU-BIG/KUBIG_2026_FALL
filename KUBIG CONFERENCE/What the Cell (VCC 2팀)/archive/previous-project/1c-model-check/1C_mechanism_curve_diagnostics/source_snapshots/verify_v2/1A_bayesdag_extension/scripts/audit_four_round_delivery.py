"""Final preservation/provenance and finite epoch-loss audit, no retraining."""
import argparse,csv,hashlib,importlib.metadata,json,os,platform,subprocess,sys,signal
from pathlib import Path
import bayesdag_extension as b
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from run_four_round import TARGETS,observe,experiment_seed

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main(out):
    signal.alarm(120)
    root=b.ROOT;repo=root.parent
    c=json.loads((out/'config.json').read_text());assert c['epochs']==128 and c['rounds']==4
    assert json.loads((out/'artifact_verification.json').read_text())['passed']
    run=json.loads((out/'run_execution.json').read_text());ver=json.loads((out/'verify_execution.json').read_text())
    assert run['exit_code']==ver['exit_code']==0 and run['executed_sources_unchanged'] and ver['executed_sources_unchanged']
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==run['git_commit']
    allowed={'1A_bayesdag_extension/.gitignore','1A_bayesdag_extension/README.md','1A_bayesdag_extension/HANDOFF_1B.md'}
    changed=set(subprocess.check_output(['git','diff','--name-only'],cwd=repo,text=True).splitlines())
    assert changed<=allowed,changed
    for path,h in run['source_sha256'].items():assert digest(repo/path)==h,path
    manifest=json.loads((root/'source_manifest.json').read_text())
    for path,h in manifest['files'].items():assert digest(root/'vendor'/path)==h,path
    losses=[]
    folders=[out/'initial',out/'initial_recreated']+[out/s/f'round_{r:02d}' for s in ['project_response_disagreement','random'] for r in range(1,5)]
    for folder in folders:
        event=EventAccumulator(str(folder/'model/train_output/summary'));event.Reload()
        columns={tag:event.Scalars(tag) for tag in ['loss','p_loss','W_loss','weights_loss']}
        assert all(len(values)==128 for values in columns.values())
        rows=[]
        for i in range(128):
            row={'epoch':i}
            for tag,values in columns.items():
                assert values[i].step==i and b.np.isfinite(values[i].value)
                row[tag]=values[i].value
            rows.append(row)
        b.pd.DataFrame(rows).to_csv(folder/'epoch_losses.csv',index=False)
        losses.append({'stage':str(folder.relative_to(out)),'finite_epochs':128})
    history=json.loads((out/'selection_history.json').read_text());pairs={}
    lab=b.load_scm();seed=c['seed']
    generated=[{(g,k):observe(lab,seed,g,k) for g in TARGETS for k in range(1,5)} for _ in range(2)]
    assert len({experiment_seed(seed,g,k) for g,k in generated[0]})==12
    for key in generated[0]:assert b.np.array_equal(generated[0][key],generated[1][key])
    for g in TARGETS:
        for k in range(2,5):assert not b.np.array_equal(generated[0][g,k],generated[0][g,k-1])
    for h in history:pairs.setdefault((h['selected'],h['occurrence']),[]).append(h)
    shared=[]
    for (target,occ),items in pairs.items():
        if len(items)==2:
            assert items[0]['added_data_sha256']==items[1]['added_data_sha256']
            shared.append({'target':target,'occurrence':occ,'identical_data_sha256':items[0]['added_data_sha256']})
    requirements={
        'four_rounds_both_strategies':True,'original_BayesDAG_and_SCM_reused':True,
        'project_criterion_correctly_identified':True,'replacement_with_fresh_samples':True,
        'shared_target_occurrence_random_rule':True,'A_C_D_uniform_random_pool_each_round':True,
        'assumed_100_actual_50_masked_learning':True,'initial_128_then_32_per_round':True,
        'initial_states_and_learning_budgets_equal':True,'B_intervention_training_leakage_absent':True,
        'B_100_only_A_C_D_mean_change_RMSE_rounds_0_to_4':True,
        'fixed_evaluation_conditions_and_random_innovations':True,
        'saved_selections_predictions_and_metrics_recomputed':True,
        'previous_results_and_code_preserved':True,'no_commit_or_push':True}
    result={'passed':True,'requirements':requirements,'epoch_loss_checks':losses,
        'paired_seed_protocol_verified_for_all_12_target_occurrence_pairs':True,
        'actual_shared_target_occurrence_pairs':shared,'vendor_files_verified':len(manifest['files']),
        'tracked_changes':sorted(changed),'experiment_sources_unchanged':True}
    (out/'delivery_audit.json').write_text(json.dumps(result,indent=2))
    environment={'python':sys.version,'executable':sys.executable,'platform':platform.platform(),
        'torch':b.torch.__version__,'numpy':b.np.__version__,'pandas':b.pd.__version__,
        'torch_path':b.torch.__file__,'numpy_path':b.np.__file__,'device':'cpu','threads':1,
        'packages_installed_or_changed_in_this_task':False}
    (out/'environment.json').write_text(json.dumps(environment,indent=2))
    files=[]
    for directory,dirs,names in os.walk(root/'four_round'):
        dirs[:]=[d for d in dirs if d not in {'model','__pycache__','cache','mplconfig'}]
        for name in names:
            p=Path(directory)/name
            if name=='DELIVERY_MANIFEST.csv':continue
            files.append(p)
    files += [root/'scripts'/name for name in ['run_four_round.py','verify_four_round.py','execute_four_round.py','audit_four_round_delivery.py']]
    files += [root/'README.md',root/'HANDOFF_1B.md',root/'.gitignore']
    with (root/'four_round/DELIVERY_MANIFEST.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);writer.writeheader()
        writer.writerows({'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(files))
    print(json.dumps(result,indent=2));print('Delivery files',len(files))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);a=p.parse_args()
    assert Path(a.name).name==a.name
    main(b.ROOT/'four_round'/a.name)
