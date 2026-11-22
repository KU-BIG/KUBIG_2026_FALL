"""저장 posterior로 후보 점수/예측/오차를 독립 재계산하고 학습 자료 누출 경계를 검사한다."""
import json
from pathlib import Path
from bayesdag_extension import *
from inspect_initial import restore_predictor
from run_extension import evaluation


def main():
    checked=[];laboratory=load_scm()
    for out in sorted((ROOT/'results').iterdir()):
        if not out.is_dir() or not (out/'completion.json').exists():continue
        config=json.loads((out/'config.json').read_text());seed=config['seed']
        metrics=pd.read_csv(out/'metrics.csv');scores=pd.read_csv(out/'candidate_scores.csv')
        history=json.loads((out/'selection_history.json').read_text())
        initial=pd.read_csv(out/'initial/training.csv').values
        assert np.allclose(initial,laboratory(n_cells=128,seed=seed).values,rtol=1e-14,atol=1e-14)
        initial_info=json.loads((out/'initial/fit.json').read_text())
        recreated=json.loads((out/'initial_recreated/fit.json').read_text())
        assert initial_info['after_sha256']==recreated['after_sha256']
        model,snapshot=restore_predictor(out/'initial')
        before_scores=pd.read_csv(out/'initial_candidate_scores.csv')
        for alpha,recorded in before_scores.groupby('assumed_alpha',sort=False):
            recomputed=rank_candidates(model,snapshot,['A','C','D'],float(alpha))
            assert np.allclose(recorded[['author_edge_entropy','project_response_disagreement']],
                               recomputed[['author_edge_entropy','project_response_disagreement']],atol=1e-12,rtol=1e-10)
        for branch,rows in metrics.groupby('branch',sort=False):
            previous=initial.copy();available=['A','C','D'];prev_path=out/'initial'
            rng=np.random.default_rng(seed+2000)
            for row in rows.to_dict('records'):
                r=row['round'];folder=out/'initial' if r==0 else out/branch/f'round_{r:02d}'
                model,snapshot=restore_predictor(folder)
                frame,error,zero=evaluation(model,snapshot,laboratory,seed+9000)
                recorded=pd.read_csv(folder/'evaluation.csv')
                assert np.allclose(frame[['predicted_change','true_change']],recorded[['predicted_change','true_change']],atol=1e-12,rtol=1e-10)
                assert np.isclose(error,row['non_target_response_rmse'],atol=1e-12,rtol=1e-10)
                if r==0:continue
                selected=row['selected'];assert selected in available and selected!='B'
                pm,ps=restore_predictor(prev_path)
                recomputed=rank_candidates(pm,ps,available,row['assumed_alpha'])
                rec=scores[(scores.branch==branch)&(scores['round']==r)]
                assert rec.target.tolist()==recomputed.target.tolist()
                assert np.allclose(rec[['author_edge_entropy','project_response_disagreement']],recomputed[['author_edge_entropy','project_response_disagreement']],atol=1e-12,rtol=1e-10)
                expected=str(rng.choice(available)) if row['strategy']=='random' else sorted(
                    recomputed.to_dict('records'),key=lambda d:(-d['project_response_disagreement'],GENES.index(d['target'])))[0]['target']
                assert selected==expected
                added=pd.read_csv(folder/'added_data.csv').values
                expected_data=laboratory(n_cells=32,seed=seed+3000+GENES.index(selected),target=selected,alpha=.5).values
                assert np.allclose(added,expected_data,rtol=1e-14,atol=1e-14)
                training=pd.read_csv(folder/'training.csv').values
                assert np.allclose(training,np.concatenate([previous,added]),rtol=1e-14,atol=1e-14)
                masks=pd.read_csv(folder/'intervention_mask.csv').values
                assert masks.shape==training.shape and not masks[:,1].any()
                assert (masks[-32:,GENES.index(selected)]==1).all()
                assert (masks[-32:].sum(axis=1)==1).all()
                previous=training;prev_path=folder;available.remove(selected)
        checked.append({'run':out.name,'metric_rows':len(metrics),'selections':len(history),
                        'recomputed_scores_predictions_metrics':True,'added_data_and_prefixes_match':True,
                        'evaluation_target_B_not_intervened_in_training':True})
    # 원 vendor의 이번 작업 중 내용 보존을 해시로 확인한다.
    manifest=json.loads((ROOT/'source_manifest.json').read_text())
    for path,h in manifest['files'].items():
        assert hashlib.sha256((ROOT/'vendor'/path).read_bytes()).hexdigest()==h,path
    result={'passed':True,'runs':checked,'vendor_python_files_unchanged':len(manifest['files'])}
    (ROOT/'results/artifact_audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
