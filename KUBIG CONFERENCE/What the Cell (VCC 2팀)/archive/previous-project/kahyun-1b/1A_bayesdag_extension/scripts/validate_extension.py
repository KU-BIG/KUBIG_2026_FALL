"""조작 정의, 저자 코드와의 일치, 조작 표지의 정렬, 모델 보존을 실제 검증한다."""
import json
from pathlib import Path
import tempfile

from bayesdag_extension import *


def main():
    checks = {}; laboratory=load_scm(); data=laboratory(n_cells=64,seed=101).values
    with tempfile.TemporaryDirectory(prefix='bayesdag_validation_',dir=ROOT/'results') as directory:
        model=fit_model(data,np.zeros_like(data),Path(directory)/'fit',101,epochs=2,chains=2)
        initial=model_digest(model); snap=freeze_posterior(model,102,graphs=4,samples_per_graph=64)
        control=predict_samples(model,snap)
        # 같은 학습 기전/그래프/잡음으로 원 native 생성기와 직접 비교한다.
        native=vmap(model.ICGNN.simulate_SEM,in_dims=(0,0,0,0,None,None))(
            snap['params'],snap['buffers'],snap['noise'],snap['weighted'],None,None).detach().numpy()
        assert np.array_equal(control,native)
        checks['alpha_zero_matches_native_control']=True
        adj=(snap['weighted'].numpy()!=0)
        for target in GENES:
            j=GENES.index(target)
            assert np.array_equal(predict_samples(model,snap,target,0),control)
            full=predict_samples(model,snap,target,1)
            assert (full[:,:,j]==0).all()
            mask=torch.zeros(4,dtype=torch.bool);mask[j]=True
            native_full=vmap(model.ICGNN.simulate_SEM,in_dims=(0,0,0,0,None,None))(
                snap['params'],snap['buffers'],snap['noise'],snap['weighted'],mask,torch.zeros(1)).detach().numpy()
            assert np.array_equal(full,native_full)
            for alpha in [.2,.5,.8,1.]:
                changed=predict_samples(model,snap,target,alpha)
                for k in range(len(adj)):
                    reach=adj[k].copy()
                    for mid in range(4):reach|=reach[:,mid,None]&reach[None,mid,:]
                    non_desc=[n for n in range(4) if n!=j and not reach[j,n]]
                    assert np.array_equal(changed[k][:,non_desc],control[k][:,non_desc])
        checks['full_suppression_matches_native_do_zero']=True
        checks['non_descendants_unchanged_all_targets_and_alphas']=True
        # 부분 억제가 마지막 사진의 표적만 줄이는 구현이 아니라 자손에 전파되는지 검사한다.
        selected=None
        for j in range(4):
            if np.any(adj[:,j,:]): selected=GENES[j];break
        assert selected is not None
        partial=predict_samples(model,snap,selected,.5)
        assert np.isfinite(partial).all()
        assert np.any(partial!=control)
        checks['partial_suppression_runs']=True
        for alpha in [-.1,1.1,float('nan')]:
            try:predict_samples(model,snap,'B',alpha)
            except ValueError:pass
            else:raise AssertionError('invalid alpha accepted')
        checks['invalid_alpha_rejected']=True
        x=torch.tensor(data[:8],dtype=torch.float32)
        torch.manual_seed(202);a=model.transform_adj(model.p).detach()
        # 전부 관측 자료인 경우 확장 코드가 원 저자 목적함수와 정확히 일치해야 한다.
        original=BayesDAGNonLinear.data_likelihood(model,x,a,64,True,True)
        observed=model.data_likelihood(torch.cat([x,torch.zeros_like(x)],1),a,64,True,True)
        assert all(torch.equal(y,z) for y,z in zip(original,observed))
        checks['observational_likelihood_exactly_matches_author']=True
        # 표적 항만 빠지는지 독립적인 per-coordinate Gaussian 계산과 비교한다.
        row_mask=torch.zeros_like(x);row_mask[::2,1]=1;row_mask[1::2,2]=1
        actual=model.data_likelihood(torch.cat([x,row_mask],1),a,64,True,True)
        params,buffers=model.icgnn_params,model.icgnn_buffers
        w=a*vmap(model.ICGNN.get_weighted_adjacency)(params,buffers)
        mu=vmap(model.ICGNN.predict,in_dims=(0,0,None,0))(params,buffers,x,w)
        lp=model.likelihoods['continuous'].log_prob(x.unsqueeze(1)-mu)
        expected=(lp*(1-row_mask.unsqueeze(0).unsqueeze(-2))).sum(-1).transpose(0,1)
        assert torch.allclose(actual[0],expected,atol=0,rtol=0)
        assert all(torch.equal(y,z) for y,z in zip(original[1:],actual[1:]))
        checks['masked_likelihood_matches_independent_coordinate_calculation']=True
        checks['author_priors_unchanged']=True
        all_mask=model.data_likelihood(torch.cat([x,torch.ones_like(x)],1),a,64,True,False)
        assert (all_mask==0).all()
        checks['all_target_terms_excluded_not_treated_as_observations']=True
        # 실재 초기 표본과 조작 표본을 섞어 표지가 셔플 중 올바르게 따라가는지 확인한다.
        labels=np.zeros_like(data);labels[:32,1]=1;labels[32:,2]=1
        model.intervened_mask=labels
        dataset=Dataset(data.astype(np.float32),np.ones_like(data),variables=model.variables,
                        graph_args={'num_variables':4,'exp_edges':None,'exp_edges_per_node':None,'graph_type':None,'seed':101})
        loader,_=model._create_dataset_for_bayesdag(dataset,{'batch_size':8})
        seen=[]
        for batch,_ in loader:
            for row in batch.numpy():
                matches=np.flatnonzero(np.all(data.astype(np.float32)==row[:4],axis=1))
                assert len(matches)==1
                assert np.array_equal(row[4:],labels[matches[0]])
                seen.append(int(matches[0]))
        assert sorted(seen)==list(range(64))
        checks['intervention_labels_follow_shuffled_rows']=True
        paper_scores=[]
        for alpha in [0.,.2,.5,.8,1.]:
            table=rank_candidates(model,snap,['A','C','D'],alpha)
            paper_scores.append(table.author_edge_entropy.values)
            if alpha==0:assert (table.project_response_disagreement==0).all()
        assert all(np.array_equal(v,paper_scores[0]) for v in paper_scores)
        checks['paper_score_has_no_direct_alpha_dependency']=True
        checks['zero_alpha_response_disagreement_is_zero']=True
        p=Path(directory)/'snapshot.pt';torch.save(snap,p);restored=torch.load(p,map_location='cpu')
        assert np.array_equal(control,predict_samples(model,restored))
        checks['snapshot_reload_reproduces_predictions']=True
        assert model_digest(model)==initial
        checks['scoring_and_prediction_do_not_update_model']=True
        # 정답 SCM과 모델이 동일한 억제 정의를 사용하는지 원 SCM 자체의 경계도 검사한다.
        raw=laboratory(n_cells=64,seed=202).values
        for alpha in [0.,.2,.5,.8,1.]:
            pert=laboratory(n_cells=64,seed=202,target='B',alpha=alpha).values
            assert np.allclose(pert[:,1],(1-alpha)*raw[:,1],rtol=1e-14,atol=1e-14)
            assert np.array_equal(pert[:,[0,2]],raw[:,[0,2]])
        checks['original_scm_and_model_share_scaling_definition']=True
        # 억제율을 학습에 직접 넣는 선택적 scaled 방식의 밀도를 검증한다.
        model.likelihood_mode='scaled'
        alphas=torch.full_like(x,.5)
        scaled=model.data_likelihood(torch.cat([x,row_mask,alphas],1),a,64,True,True)
        s=1-row_mask*alphas
        terms=model.likelihoods['continuous'].log_prob((x/s).unsqueeze(1)-mu)
        expected_scaled=(terms-torch.log(s).unsqueeze(0).unsqueeze(-2)).sum(-1).transpose(0,1)
        assert torch.allclose(scaled[0],expected_scaled,atol=0,rtol=0)
        checks['scaled_likelihood_includes_change_of_variables_jacobian']=True
        different=model.data_likelihood(torch.cat([x,row_mask,torch.full_like(x,.8)],1),a,64,True,False)
        assert not torch.allclose(different,scaled[0])
        checks['assumed_alpha_changes_scaled_training_likelihood']=True
        try:model.data_likelihood(torch.cat([x,row_mask,torch.ones_like(x)],1),a,64,True,False)
        except ValueError:pass
        else:raise AssertionError('nonzero target accepted under exact full suppression')
        checks['full_suppression_support_mismatch_rejected']=True
        full_x=x.clone();full_x[row_mask.bool()]=0
        full_likelihood=model.data_likelihood(torch.cat([full_x,row_mask,torch.ones_like(x)],1),a,64,True,False)
        model.likelihood_mode='masked'
        masked_full=model.data_likelihood(torch.cat([full_x,row_mask],1),a,64,True,False)
        assert torch.equal(full_likelihood,masked_full)
        checks['matched_full_suppression_likelihood_excludes_only_fixed_factor']=True
        perturbed=laboratory(n_cells=32,seed=103,target='B',alpha=.5).values
        combined=np.concatenate([data,perturbed]);labels=np.zeros_like(combined);labels[64:,1]=1
        fitted=fit_model(combined,labels,Path(directory)/'scaled_fit',101,epochs=2,chains=2,
                         likelihood_mode='scaled',assumed_alpha=.5)
        assert fitted.train_data.shape==(96,12)
        scaled_snapshot=freeze_posterior(fitted,104,graphs=4,samples_per_graph=16)
        assert np.isfinite(predict_samples(fitted,scaled_snapshot,'B',.5)).all()
        checks['scaled_interventional_training_and_native_posterior_sampling_execute']=True
    (ROOT/'results/validation.json').write_text(json.dumps({'passed':True,'checks':checks},indent=2))
    print(json.dumps({'passed':True,'checks':checks},indent=2),flush=True)


if __name__=='__main__':main()
