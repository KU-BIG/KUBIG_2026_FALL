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
GENES=list('ABCD')
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item()))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def guard(*args,**kw):raise AssertionError('New training / posterior sampling is prohibited')
for method in ['run_train','get_weighted_adj_matrix','_posterior_p_sample','_posterior_weights_sample','_train_helper_network']:setattr(b.ConditionalInterventionBayesDAG,method,guard)
def paths(adj,s,t):
 result=[]
 def visit(route):
  if route[-1]==t:result.append(route);return
  for j in np.flatnonzero(adj[route[-1]]):
   if j not in route:visit(route+[int(j)])
 visit([s]);return result

def fixed_generate(model,state,value):
 z=state['noise'];x=torch.zeros_like(z)
 with torch.no_grad():
  for _ in range(4):
   mu=b.vmap(model.ICGNN.predict,in_dims=(0,0,0,0))(state['params'],state['buffers'],x,state['weighted'])
   x=mu.reshape_as(x)+z;x[:,:,1]=value
 assert torch.isfinite(x).all()
 return x.numpy()

def conditional(model,state,x):
 with torch.no_grad():
  mu=b.vmap(model.ICGNN.predict,in_dims=(0,0,None,0))(state['params'],state['buffers'],torch.tensor(x,dtype=torch.float32),state['weighted'])
 return mu.numpy().reshape(8,len(x),4)

def hill(x,k):return x**2/(k**2+x**2)
def truth_mechanism(x):return .10+1.3*hill(x[:,1],.8)+.9*hill(x[:,2],.8)
def scm_fixed(z,value=None):
 # Evaluation-only copy of original four equations; B constant replaces its mechanism.
 u=np.exp(.2*z-.2**2/2);x=np.zeros_like(z)
 for j,g in enumerate(GENES):
  if g=='A':signal=np.full(len(z),1.5)
  elif g=='B':signal=.15+1.6*hill(x[:,0],1.)
  elif g=='C':signal=.20+1.2*hill(x[:,0],1.2)
  else:signal=truth_mechanism(x)
  x[:,j]=signal*u[:,j]
  if g=='B' and value is not None:x[:,j]=value
 return x

def row_groups(mask):
 return {'all':np.ones(len(mask),bool),'observational':~mask.any(1),'interventional':mask.any(1),'do_A50':mask[:,0]==1,'do_C50':mask[:,2]==1,'do_D50':mask[:,3]==1,'D_likelihood_active':mask[:,3]==0}
