"""Bounded, non-overwriting launcher with exact source archives."""
import argparse,datetime,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
root=Path(__file__).resolve().parents[1];base=root/'four_round'
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--seconds',type=int,default=1200)
p.add_argument('--verify',action='store_true');a,extra=p.parse_known_args()
if Path(a.name).name!=a.name or a.seconds<=0:p.error('invalid name or timeout')
mode='verify' if a.verify else 'run';label=a.name+'_'+mode;out=base/a.name
logs=base/'logs';logs.mkdir(parents=True,exist_ok=True);log=logs/(label+'.log');meta=logs/(label+'.json')
if log.exists() or meta.exists() or (out.exists() and not a.verify):raise SystemExit('Existing output/logs preserved; choose a new name.')
script='verify_four_round.py' if a.verify else 'run_four_round.py'
cmd=[sys.executable,'-u','-B',str(root/'scripts'/script),'--name',a.name]+extra
archive=base/'code_snapshots'/label;archive.mkdir(parents=True,exist_ok=False)
files=list((root/'scripts').glob('*.py'))+[root.parent/'1A_round1/01_scm_simulation.ipynb',root/'source_manifest.json']
hashes={str(f.relative_to(root.parent)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
for f in files:shutil.copy2(f,archive/f.name)
record={'command':cmd,'timeout_seconds':a.seconds,'git_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'started_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_sha256':hashes}
meta.write_text(json.dumps(record,indent=2));start=time.monotonic()
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
with log.open('x') as stream:
 try:code=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,env=env,timeout=a.seconds).returncode
 except subprocess.TimeoutExpired:code=124
record.update(exit_code=code,seconds=time.monotonic()-start,
              executed_sources_unchanged=all(hashlib.sha256(f.read_bytes()).hexdigest()==hashes[str(f.relative_to(root.parent))] for f in files))
meta.write_text(json.dumps(record,indent=2))
if out.exists():
 shutil.copy2(meta,out/(mode+'_execution.json'));shutil.copy2(log,out/(mode+'.log'))
print(json.dumps(record),flush=True);sys.exit(code)
