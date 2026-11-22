"""Bounded execution with immutable source snapshots and logs."""
import argparse,subprocess,sys,json,time,hashlib,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[1];repo=R.parent
p=argparse.ArgumentParser();p.add_argument('phase',choices=['smoke','fit','evaluate','verify']);p.add_argument('--name',required=True);a=p.parse_args()
assert Path(a.name).name==a.name
prefix=R/'logs'/f'{a.name}_{a.phase}';prefix.parent.mkdir(exist_ok=True)
assert not prefix.with_suffix('.log').exists(),'Log exists; use a new name for a new run'
snap=R/'code_snapshots'/f'{a.name}_{a.phase}';snap.mkdir(parents=True,exist_ok=False)
files=list((R/'scripts').glob('*.py'))+[R/'config.json',R/'DESIGN_LOCK.md']+list((repo/'1A_bayesdag_extension/scripts').glob('*.py'))+[repo/'1A_round1/scm_candidate_experiment.py',repo/'1A_round1/01_scm_simulation.ipynb']
manifest={}
for f in files:
    rel=f.relative_to(repo);dst=snap/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dst);manifest[str(rel)]=hashlib.sha256(f.read_bytes()).hexdigest()
command=[sys.executable,str(R/'scripts'/('verify.py' if a.phase=='verify' else 'run_check.py'))]
command+=['--name',a.name] if a.phase=='verify' else [a.phase,'--name',a.name]
record={'command':command,'source_sha256':manifest,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'started_unix':time.time(),'timeout_seconds':{'smoke':180,'fit':900,'evaluate':180,'verify':240}[a.phase]}
(snap/'manifest.json').write_text(json.dumps(record,indent=2))
with prefix.with_suffix('.log').open('w') as log:
    try: result=subprocess.run(command,cwd=repo,stdout=log,stderr=subprocess.STDOUT,timeout=record['timeout_seconds']);record['exit_code']=result.returncode
    except subprocess.TimeoutExpired:record['exit_code']=124
record['seconds']=time.time()-record['started_unix'];record['source_unchanged']=all(hashlib.sha256((repo/f).read_bytes()).hexdigest()==h for f,h in manifest.items())
prefix.with_suffix('.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2));sys.exit(record['exit_code'])
