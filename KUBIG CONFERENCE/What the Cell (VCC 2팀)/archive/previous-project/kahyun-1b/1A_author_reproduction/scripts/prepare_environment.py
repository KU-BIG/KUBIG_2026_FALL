import subprocess,sys,time,json
from pathlib import Path
r=Path(__file__).resolve().parents[1];env=r/'.venv';t=time.monotonic();records=[]
if env.exists():
 raise SystemExit('Refusing to modify an existing environment; use the prepared .venv or choose a new location.')
with (r/'logs/environment_install.log').open('w') as f:
 for cmd,limit in [([sys.executable,'-m','venv',str(env)],180),([str(env/'bin/python'),'-m','pip','install','-r',str(r/'requirements-bootstrap.txt')],900)]:
  try: code=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=limit).returncode
  except subprocess.TimeoutExpired:code=124
  records.append({'command':cmd,'exit_code':code,'timeout':limit})
  if code:break
(r/'logs/environment_install.json').write_text(json.dumps({'steps':records,'seconds':time.monotonic()-t},indent=2));print(records);sys.exit(code)
