"""Wall-clock bounded subprocess; complete stdout/stderr and exit metadata."""
import argparse,json,os,subprocess,sys,time,hashlib,datetime
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--seconds',type=int,default=1800);a,extra=p.parse_known_args()
root=Path(__file__).resolve().parents[1];log=root/'logs'/f'{a.name}.log'
if (root/'results'/a.name).exists() or log.exists() or (root/'logs'/f'{a.name}_execution.json').exists():
 raise SystemExit('Output or log name already exists; choose a new --name. Existing files preserved.')
command=[sys.executable,'-B',str(root/'scripts/run_experiment.py'),'--output',str(root/'results'/a.name)]+extra
script_hashes={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in (root/'scripts').glob('*.py')}
started_at=datetime.datetime.now(datetime.timezone.utc).isoformat()
start=time.monotonic();env=os.environ.copy();env.update(JAX_PLATFORMS='cpu',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MPLBACKEND='Agg',PYTHONDONTWRITEBYTECODE='1')
with log.open('w') as f:
 try:
  result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=env,timeout=a.seconds)
  code=result.returncode
 except subprocess.TimeoutExpired:code=124
record={'command':command,'started_at_utc':started_at,'script_sha256':script_hashes,'exit_code':code,'seconds':time.monotonic()-start,'timeout_seconds':a.seconds}
(root/'logs'/f'{a.name}_execution.json').write_text(json.dumps(record,indent=2));print(json.dumps(record));sys.exit(code)
