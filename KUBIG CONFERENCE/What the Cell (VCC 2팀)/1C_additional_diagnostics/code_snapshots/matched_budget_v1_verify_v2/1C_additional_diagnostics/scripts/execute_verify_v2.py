"""Bounded process with immutable source and original-file manifests."""
import argparse,subprocess,sys,json,time,hashlib,shutil,os
from pathlib import Path
R=Path(__file__).resolve().parents[1];repo=R.parent
p=argparse.ArgumentParser();p.add_argument('phase',choices=['smoke','fit','evaluate','verify']);p.add_argument('--name',required=True);a=p.parse_args();assert Path(a.name).name==a.name
prefix=R/'logs'/f'{a.name}_{a.phase}_v2';assert not prefix.with_suffix('.log').exists()
snap=R/'code_snapshots'/f'{a.name}_{a.phase}_v2';snap.mkdir(parents=True,exist_ok=False)
files=list((R/'scripts').glob('*.py'))+[R/'config.json',R/'DESIGN_LOCK.md']+list((repo/'1A_bayesdag_extension/scripts').glob('*.py'))+[repo/'1A_round1/01_scm_simulation.ipynb']+list((repo/'1A_bayesdag_extension/vendor').rglob('*.py'))
manifest={}
for f in files:
 rel=f.relative_to(repo);dst=snap/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dst);manifest[str(rel)]=hashlib.sha256(f.read_bytes()).hexdigest()
command=[sys.executable,str(R/'scripts'/('verify_v2.py' if a.phase=='verify' else 'run.py'))]+(['--name',a.name] if a.phase=='verify' else [a.phase,'--name',a.name])
record={'command':command,'source_sha256':manifest,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'started_unix':time.time(),'timeout_seconds':{'smoke':180,'fit':3600,'evaluate':180,'verify':240}[a.phase]}
(snap/'manifest.json').write_text(json.dumps(record,indent=2))
with prefix.with_suffix('.log').open('w') as log:
 try: result=subprocess.run(command,cwd=repo,stdout=log,stderr=subprocess.STDOUT,timeout=record['timeout_seconds'],env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'});record['exit_code']=result.returncode
 except subprocess.TimeoutExpired:record['exit_code']=124
record['seconds']=time.time()-record['started_unix'];record['source_unchanged']=all(hashlib.sha256((repo/f).read_bytes()).hexdigest()==h for f,h in manifest.items())
prefix.with_suffix('.json').write_text(json.dumps(record,indent=2));print({k:v for k,v in record.items() if k!='source_sha256'});sys.exit(record['exit_code'])
