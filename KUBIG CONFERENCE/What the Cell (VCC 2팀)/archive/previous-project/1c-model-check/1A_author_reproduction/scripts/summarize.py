"""Recompute delivered metrics from saved posterior; create comparison figures."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
import argparse,json
from pathlib import Path
os.environ.setdefault('XDG_CACHE_HOME',str(Path(__file__).resolve().parents[1]/'results/cache'))
Path(os.environ['XDG_CACHE_HOME']).mkdir(parents=True,exist_ok=True)
import author_adapter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from utils import directed_shd,undirected_shd,directed_edge_f1_score
p=argparse.ArgumentParser();p.add_argument('output');args=p.parse_args();out=Path(args.output)
df=pd.read_csv(out/'metrics.csv');truth=pd.read_csv(out/'truth_evaluation_only.csv',index_col=0).values
te=list(zip(*np.where(truth)))
checks=[]
for row in df.to_dict('records'):
 folder=out/'initial' if row['round']==0 else out/row['method']/f"round_{row['round']:02d}"
 post=np.load(folder/'posterior.npy');edges=[list(zip(*np.where(g))) for g in post]
 for name,fn in [('directed_shd',directed_shd),('undirected_shd',undirected_shd),('directed_f1',directed_edge_f1_score)]:
  assert np.isclose(row[name],np.mean([fn(te,e) for e in edges]))
 data=pd.read_csv(folder/'training.csv');assert len(data)==row['n_rows']==row['score_rows']
 checks.append({'method':row['method'],'round':row['round'],'recomputed_metrics_match':True})
(out/'artifact_verification.json').write_text(json.dumps(checks,indent=2))
history=json.loads((out/'selection_history.json').read_text())
scores=pd.read_csv(out/'candidate_scores.csv')
initial=pd.read_csv(out/'initial_observations.csv')
acq=author_adapter.load_acquisition()
for method in df.method.unique():
 previous=initial.copy(); previous_posterior=np.load(out/'initial/posterior.npy')
 available=list(range(initial.shape[1]));rng=np.random.default_rng(json.loads((out/'config.json').read_text())['seed']+2000)
 for item in [h for h in history if h['method']==method]:
  r=item['round'];selected=item['selected_index'];folder=out/method/f'round_{r:02d}'
  assert item['available_before']==available
  with np.errstate(divide='ignore',invalid='ignore'):
   ranking=acq.edge_entropy(list(initial.columns),previous_posterior,n_query=len(available)+r-1)
  expected=int(next(i for i in ranking[::-1] if i in available)) if method=='author_edge_entropy' else int(rng.choice(available))
  assert selected==expected
  recorded=scores[(scores.method==method)&(scores['round']==r)]
  assert len(recorded)==initial.shape[1] and recorded.selected.sum()==1
  assert int(recorded[recorded.selected]['index'].iloc[0])==selected
  data=pd.read_csv(folder/'training.csv');added=pd.read_csv(folder/'added_data.csv')
  assert len(added)==32 and len(data)==len(previous)+32
  assert np.allclose(data.iloc[:len(previous)].values,previous.values,atol=1e-14,rtol=1e-14)
  assert np.allclose(data.iloc[len(previous):].values,added.values,atol=1e-14,rtol=1e-14)
  assert (added.iloc[:,selected]==0).all()
  previous=data;previous_posterior=np.load(folder/'posterior.npy');available.remove(selected)
(out/'selection_data_verification.json').write_text(json.dumps({'all_saved_selections_recomputed':True,'all_added_data_and_prefixes_match':True,'random_rng_replayed':True,'rounds_checked':len(history)},indent=2))
fig,axes=plt.subplots(1,3,figsize=(12,3.8))
for method,group in df.groupby('method',sort=False):
 for ax,col,title in zip(axes,['directed_shd','directed_f1','expected_edges'],['Directed SHD (lower better)','Directed F1 (higher better)','Expected edge count']):
  ax.plot(group['round'],group[col],marker='o',label=method);ax.set(title=title,xlabel='Round');ax.set_xticks(group['round']);ax.grid(alpha=.2)
axes[0].legend(fontsize=8);fig.suptitle('Author GFlow + edge entropy vs random | reduced CPU training, single seed')
fig.tight_layout();fig.savefig(out/'comparison.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(8,4))
for method in df.method.unique():
 for r in df['round'].unique():
  folder=out/'initial' if r==0 else out/method/f'round_{r:02d}'
  losses=pd.read_csv(folder/'loss.csv')
  ax.plot(losses['update'],losses['loss'],alpha=.65,label=f'{method} r{r}')
ax.set(xlabel='Optimizer update (restart each fit)',ylabel='Author detailed-balance loss',title='Loss traces; not a convergence claim');ax.legend(fontsize=6,ncol=2);fig.tight_layout();fig.savefig(out/'losses.png',dpi=180)
print(df[['method','round','selected','n_rows','directed_shd','directed_f1','seconds']].to_string(index=False))
