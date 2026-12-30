"""Re-run frozen diagnostics in a new directory without touching existing results."""
import argparse,subprocess,sys,json,shutil,time,hashlib,os
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--worker',choices=['prepare','analyze_v2','verify_v3']);a=p.parse_args();assert Path(a.name).name==a.name
out=R/'replays'/a.name
if a.worker:
 import common,importlib
 common.ROOT=out
 mod=importlib.import_module(a.worker)
 if a.worker!='prepare':mod.main()
else:
 out.mkdir(parents=True,exist_ok=False)
 for name in ['config.json','DESIGN.md']:shutil.copy2(R/name,out/name)
 code=out/'code';code.mkdir()
 hashes={}
 for f in (R/'scripts').glob('*.py'):shutil.copy2(f,code/f.name);hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
 records=[]
 for phase in ['prepare','analyze_v2','verify_v3']:
  cmd=[sys.executable,__file__,'--name',a.name,'--worker',phase];start=time.time()
  with (out/f'{phase}.log').open('w') as log:
   try:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=300,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'});rc=r.returncode
   except subprocess.TimeoutExpired:rc=124
  records.append(dict(phase=phase,command=cmd,seconds=time.time()-start,exit_code=rc,timeout_seconds=300));(out/'execution.json').write_text(json.dumps({'records':records,'code_sha256':hashes},indent=2))
  if rc:sys.exit(rc)
 print('REPLAY_VERIFIED',a.name)
