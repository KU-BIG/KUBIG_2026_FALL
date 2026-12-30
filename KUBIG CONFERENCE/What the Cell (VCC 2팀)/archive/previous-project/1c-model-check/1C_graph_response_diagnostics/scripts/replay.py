"""Repeat the same read-only analysis into a fresh named output directory."""
import argparse,subprocess,sys,json,shutil,time,hashlib,os
from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--worker',action='store_true');a=p.parse_args();assert Path(a.name).name==a.name
out=R/'replays'/a.name
if a.worker:
 import analyze
 analyze.ROOT=out
 analyze.main()
else:
 out.mkdir(parents=True,exist_ok=False)
 for name in ['config.json','DESIGN.md']:shutil.copy2(R/name,out/name)
 for f in (R/'scripts').glob('*.py'):shutil.copy2(f,out/f.name)
 command=[sys.executable,__file__,'--name',a.name,'--worker'];start=time.time()
 with (out/'execution.log').open('w') as log:
  try:r=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=180,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'});code=r.returncode
  except subprocess.TimeoutExpired:code=124
 (out/'execution.json').write_text(json.dumps({'command':command,'exit_code':code,'seconds':time.time()-start,'timeout_seconds':180,'analysis_sha256':hashlib.sha256((R/'scripts/analyze.py').read_bytes()).hexdigest()},indent=2));print(code);sys.exit(code)
