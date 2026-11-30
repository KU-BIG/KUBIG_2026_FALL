"""작은 CPU 실험: BayesDAG 부분 억제 예측, 추천, 조건부 재학습, 독립 평가."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path

from bayesdag_extension import (
    ROOT, GENES, np, pd, torch, fit_model, freeze_posterior,
    load_scm, model_digest, predict_samples, rank_candidates,
)


def save_snapshot(model, snapshot, path):
    # 전체 모델 객체가 아닌 텐서와 초기화에 필요한 정보만 저장한다.
    torch.save(snapshot, path / "predictive_snapshot.pt")
    np.save(path / "adjacency.npy", (snapshot["weighted"].numpy()!=0).astype(int))


def evaluation(model, snapshot, laboratory, seed):
    """B는 추천 후보에서 제외하고 평가에만 사용한다. 점수는 비표적 A/C/D에서 계산한다."""
    rows = []; control = predict_samples(model, snapshot).mean((0,1))
    true_control = laboratory(n_cells=4096, seed=seed).values.mean(0)
    for alpha in [0.5, 1.0]:
        pred = predict_samples(model, snapshot, "B", alpha).mean((0,1))-control
        truth = laboratory(n_cells=4096, seed=seed, target="B", alpha=alpha).values.mean(0)-true_control
        other = [0,2,3]
        for j,g in enumerate(GENES):
            rows.append({"evaluation_target":"B", "evaluation_alpha":alpha, "gene":g,
                         "predicted_change":float(pred[j]), "true_change":float(truth[j]),
                         "included_in_rmse":j in other})
    frame = pd.DataFrame(rows)
    selected = frame[frame.included_in_rmse]
    rmse = float(np.sqrt(np.mean((selected.predicted_change-selected.true_change)**2)))
    zero = float(np.sqrt(np.mean(selected.true_change**2)))
    return frame, rmse, zero


def execute(out, seed, epochs, rounds):
    out.mkdir(parents=True, exist_ok=False)
    laboratory = load_scm()
    config = {"seed":seed, "epochs":epochs, "chains":4, "graphs":8, "samples_per_graph":128,
              "initial_rows":128, "rows_per_round":32, "rounds":rounds,
              "available_targets":["A","C","D"], "evaluation_targets":["B"],
              "actual_alpha":0.5, "assumed_alphas":[1.,0.5],
              "selection":"project_response_disagreement; author_edge_entropy reported separately",
              "learning":"conditional non-target likelihood; actual target values retained",
              "alpha_in_learning":False, "full_intervention_joint_likelihood":False,
              "python":sys.version, "torch":torch.__version__, "numpy":np.__version__,
              "platform":platform.platform()}
    (out / "config.json").write_text(json.dumps(config,indent=2,ensure_ascii=False))
    data = laboratory(n_cells=128,seed=seed).values
    mask = np.zeros_like(data)
    initial = fit_model(data,mask,out/"initial",seed,epochs=epochs)
    initial_hash = model_digest(initial)
    snapshot = freeze_posterior(initial,seed+100)
    save_snapshot(initial,snapshot,out/"initial")
    # 초기 상태를 동일 seed로 다시 학습해 재현성을 실제 검사한다.
    repeat = fit_model(data,mask,out/"initial_recreated",seed,epochs=epochs)
    assert model_digest(repeat)==initial_hash
    repeated_snapshot = freeze_posterior(repeat,seed+100)
    for key in ["weighted","noise"]: assert torch.equal(snapshot[key],repeated_snapshot[key])
    del repeat, repeated_snapshot
    initial_frame,initial_error,zero_error=evaluation(initial,snapshot,laboratory,seed+9000)
    initial_frame.to_csv(out/"initial/evaluation.csv",index=False)
    # 초기 자료만으로 억제율 가정별 후보 점수를 먼저 기록한다.
    initial_scores=[]
    for alpha in [0.,0.2,0.5,0.8,1.]:
        initial_scores.append(rank_candidates(initial,snapshot,["A","C","D"],alpha))
    pd.concat(initial_scores).to_csv(out/"initial_candidate_scores.csv",index=False)
    predictions=[]
    for target in GENES:
        for alpha in [0.,0.2,0.5,0.8,1.]:
            x=predict_samples(initial,snapshot,target,alpha)
            for j,g in enumerate(GENES):
                predictions.append({"target":target,"alpha":alpha,"gene":g,
                                    "predicted_mean":float(x[:,:,j].mean())})
    pd.DataFrame(predictions).to_csv(out/"partial_predictions.csv",index=False)
    all_metrics=[];all_scores=[];history=[]
    for alpha in [1.,0.5]:
        for strategy in ["project_response_disagreement","random"]:
            label=f"assumed_{alpha:g}_{strategy}"; branch=out/label; branch.mkdir()
            x=data.copy();m=mask.copy();model=initial;state=snapshot
            available=["A","C","D"];rng=np.random.default_rng(seed+2000)
            metrics=[{"branch":label,"assumed_alpha":alpha,"strategy":strategy,
                      "round":0,"selected":"","n_rows":len(x),
                      "non_target_response_rmse":initial_error,"zero_change_rmse":zero_error}]
            for r in range(1,rounds+1):
                scores=rank_candidates(model,state,available,alpha)
                paper_choice = sorted(scores.to_dict('records'),
                                      key=lambda d:(d['author_edge_entropy'],GENES.index(d['target'])))[-1]['target']
                selected = str(rng.choice(available)) if strategy=="random" else sorted(
                    scores.to_dict('records'),key=lambda d:(-d['project_response_disagreement'],GENES.index(d['target'])))[0]['target']
                scores["branch"]=label;scores["round"]=r;scores["selected"]=scores.target==selected
                all_scores.append(scores)
                added=laboratory(n_cells=32,seed=seed+3000+GENES.index(selected),
                                 target=selected,alpha=0.5).values
                added_mask=np.zeros_like(added);added_mask[:,GENES.index(selected)]=1
                x=np.concatenate([x,added]);m=np.concatenate([m,added_mask]);available.remove(selected)
                # 추천 시 가정과 분리하여 모든 전략에 동일한 조건부 갱신을 적용한다.
                model=fit_model(x,m,branch/f"round_{r:02d}",seed,epochs=epochs)
                state=freeze_posterior(model,seed+100+r)
                folder=branch/f"round_{r:02d}";save_snapshot(model,state,folder)
                pd.DataFrame(added,columns=GENES).to_csv(folder/"added_data.csv",index=False)
                frame,error,zero=evaluation(model,state,laboratory,seed+9000)
                frame.to_csv(folder/"evaluation.csv",index=False)
                history.append({"branch":label,"round":r,"selected":selected,"actual_alpha":0.5,
                                "assumed_alpha":alpha,"paper_edge_choice_diagnostic":paper_choice,
                                "initial_hash":initial_hash,"n_rows":len(x)})
                metrics.append({"branch":label,"assumed_alpha":alpha,"strategy":strategy,
                                "round":r,"selected":selected,"n_rows":len(x),
                                "non_target_response_rmse":error,"zero_change_rmse":zero})
                pd.DataFrame(metrics).to_csv(branch/"metrics.csv",index=False)
                print(json.dumps(metrics[-1]),flush=True)
            all_metrics.extend(metrics)
    assert model_digest(initial)==initial_hash
    metrics=pd.DataFrame(all_metrics);metrics.to_csv(out/"metrics.csv",index=False)
    pd.concat(all_scores).to_csv(out/"candidate_scores.csv",index=False)
    (out/"selection_history.json").write_text(json.dumps(history,indent=2))
    # 무작위 비교군은 추천용 억제율 가정만으로 변하면 안 된다.
    random=metrics[metrics.strategy=="random"]
    a=random[random.assumed_alpha==1.];b=random[random.assumed_alpha==.5]
    assert a.selected.tolist()==b.selected.tolist()
    assert np.allclose(a.non_target_response_rmse,b.non_target_response_rmse,atol=0,rtol=0)
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.5))
    for label,group in metrics.groupby("branch",sort=False):
        ax.plot(group['round'],group.non_target_response_rmse,'o-',label=label)
    ax.axhline(zero_error,color='gray',linestyle='--',label='zero-change baseline')
    ax.set(xlabel='Interventions observed',ylabel='Held-out B response RMSE (non-target genes)',
           title='BayesDAG project extension | small CPU diagnostic')
    ax.legend(fontsize=7);ax.grid(alpha=.2);fig.tight_layout();fig.savefig(out/"comparison.png",dpi=160);plt.close(fig)
    (out/"completion.json").write_text(json.dumps({"completed":True,"seed":seed,"rounds":rounds,
        "initial_recreated":True,"random_control_invariant_to_assumed_alpha":True,
        "initial_model_preserved":True,"paper_performance_reproduced":False},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--seed',type=int,default=20261119)
    p.add_argument('--epochs',type=int,default=16);p.add_argument('--rounds',type=int,default=2)
    a=p.parse_args()
    if not 1<=a.rounds<=3 or a.epochs<1: p.error('rounds=1~3, epochs>=1')
    if Path(a.name).name!=a.name:p.error('name must be one directory name')
    execute(ROOT/"results"/a.name,a.seed,a.epochs,a.rounds)
