import argparse,subprocess,sys,json,time,hashlib,shutil,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];repo=R.parent
p=argparse.ArgumentParser();p.add_argument('phase',choices=['analyze','verify']);a=p.parse_args();prefix=R/'logs'/(a.phase+'_v2');assert not prefix.with_suffix('.log').exists()
snap=R/'source_snapshots'/(a.phase+'_v2');snap.mkdir(parents=True,exist_ok=False)
files=list((R/'scripts').glob('*.py'))+[R/'config.json',R/'DESIGN.md']+list((repo/'1A_bayesdag_extension/scripts').glob('*.py'))+list((repo/'1A_bayesdag_extension/vendor').rglob('*.py'))+[repo/'1A_round1/01_scm_simulation.ipynb'];hashes={}
for f in files:
 rel=f.relative_to(repo);dst=snap/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dst);hashes[str(rel)]=hashlib.sha256(f.read_bytes()).hexdigest()
cmd=[sys.executable,str(R/'scripts'/f'{a.phase}_v2.py')];record={'command':cmd,'started_unix':time.time(),'timeout_seconds':300,'sources':hashes,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()};(snap/'execution_before.json').write_text(json.dumps(record,indent=2))
with prefix.with_suffix('.log').open('w') as log:
 try:res=subprocess.run(cmd,cwd=repo,stdout=log,stderr=subprocess.STDOUT,timeout=300,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'});record['exit_code']=res.returncode
 except subprocess.TimeoutExpired:record['exit_code']=124
record['seconds']=time.time()-record['started_unix'];record['sources_unchanged']=all(hashlib.sha256((repo/f).read_bytes()).hexdigest()==h for f,h in hashes.items());prefix.with_suffix('.json').write_text(json.dumps(record,indent=2));print({k:v for k,v in record.items() if k!='sources'});sys.exit(record['exit_code'])
