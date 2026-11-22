"""실행별 시간 제한과 로그, 종료 코드를 보존하는 실행기이다."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--seconds',type=int,default=600)
p.add_argument('--validate',action='store_true');a,extra=p.parse_known_args()
if Path(a.name).name!=a.name or a.seconds<=0:p.error('invalid name or seconds')
log=root/'logs'/f'{a.name}.log';record=root/'logs'/f'{a.name}.json'
if log.exists() or record.exists():raise SystemExit('로그가 이미 존재한다. 새 이름을 사용한다.')
script='validate_extension.py' if a.validate else 'run_extension.py'
command=[sys.executable,'-u','-B',str(root/'scripts'/script)]
if not a.validate:command+=['--name',a.name]
command+=extra
start=time.monotonic();started=datetime.datetime.now(datetime.timezone.utc).isoformat()
source_bytes={f.name:f.read_bytes() for f in (root/'scripts').glob('*.py')}
hashes_before={name:hashlib.sha256(body).hexdigest() for name,body in source_bytes.items()}
archive=root/'logs/code_snapshots';archive.mkdir(exist_ok=True)
for name,body in source_bytes.items():
    destination=archive/(Path(name).stem+'_'+hashes_before[name][:12]+'.py')
    if not destination.exists():destination.write_bytes(body)
env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
with log.open('w') as stream:
    try:code=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,env=env,timeout=a.seconds).returncode
    except subprocess.TimeoutExpired:code=124
hashes_after={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (root/'scripts').glob('*.py')}
result={'command':command,'exit_code':code,'seconds':time.monotonic()-start,'started_at_utc':started,
        'timeout_seconds':a.seconds,'script_sha256':hashes_before,'script_sha256_after':hashes_after,
        'code_unchanged_during_execution':hashes_before==hashes_after,
        'hash_capture':'before_execution_with_source_archive'}
record.write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
raise SystemExit(code)
