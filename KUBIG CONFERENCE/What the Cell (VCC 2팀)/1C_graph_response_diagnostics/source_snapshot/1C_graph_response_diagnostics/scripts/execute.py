from pathlib import Path
import json,hashlib,subprocess,sys,os,time,shutil
R=Path(__file__).resolve().parents[1];repo=R.parent
assert not (R/'logs/analysis.log').exists()
old={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['1C_model_check','1C_additional_diagnostics'] for p in (repo/folder).rglob('*') if p.is_file()}
(R/'preservation_before.json').write_text(json.dumps(old,indent=2))
files=list((R/'scripts').glob('*.py'))+[R/'config.json',R/'DESIGN.md']+list((repo/'1A_bayesdag_extension/scripts').glob('*.py'))+list((repo/'1A_bayesdag_extension/vendor').rglob('*.py'))+[repo/'1A_round1/01_scm_simulation.ipynb']
sources={}
for p in files:
 rel=p.relative_to(repo);dst=R/'source_snapshot'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst);sources[str(rel)]=hashlib.sha256(p.read_bytes()).hexdigest()
command=[sys.executable,str(R/'scripts/analyze.py')];rec={'command':command,'timeout_seconds':180,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'sources':sources,'start_unix':time.time()}
(R/'execution_before.json').write_text(json.dumps(rec,indent=2))
with (R/'logs/analysis.log').open('w') as log:
 try:r=subprocess.run(command,cwd=repo,stdout=log,stderr=subprocess.STDOUT,timeout=180,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'});rec['exit_code']=r.returncode
 except subprocess.TimeoutExpired:rec['exit_code']=124
rec['seconds']=time.time()-rec['start_unix'];rec['sources_unchanged']=all(hashlib.sha256((repo/p).read_bytes()).hexdigest()==h for p,h in sources.items());rec['previous_results_unchanged']=all(hashlib.sha256((repo/p).read_bytes()).hexdigest()==h for p,h in old.items())
(R/'execution.json').write_text(json.dumps(rec,indent=2));print({k:v for k,v in rec.items() if k!='sources'});sys.exit(rec['exit_code'])
