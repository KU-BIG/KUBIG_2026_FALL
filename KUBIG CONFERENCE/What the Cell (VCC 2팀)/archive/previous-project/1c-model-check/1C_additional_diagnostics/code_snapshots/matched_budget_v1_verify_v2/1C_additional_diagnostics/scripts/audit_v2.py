"""Final preservation and source-integrity audit; no Git mutations."""
from pathlib import Path
import json,hashlib,subprocess
R=Path(__file__).resolve().parents[1];repo=R.parent
before=json.loads((R/'preservation_before.json').read_text())['previous_1C_files']
for p,h in before.items():assert hashlib.sha256((repo/p).read_bytes()).hexdigest()==h,p
assert subprocess.check_output(['git','diff','--name-only'],cwd=repo,text=True)==''
assert subprocess.check_output(['git','diff','--cached','--name-only'],cwd=repo,text=True)==''
records=[json.loads(p.read_text()) for p in (R/'logs').glob('*.json')]
assert len(records)==5 and sum(r['exit_code']==0 for r in records)==4 and all(r['source_unchanged'] for r in records)
assert json.loads((R/'logs/matched_budget_v1_verify_v2.json').read_text())['exit_code']==0
assert json.loads((R/'logs/matched_budget_v1_verify.json').read_text())['exit_code']==1
for rec in records:
 for rel,h in rec['source_sha256'].items():assert hashlib.sha256((repo/rel).read_bytes()).hexdigest()==h,rel
subprocess.run(['git','diff','--check'],cwd=repo,check=True)
status=subprocess.check_output(['git','status','--short'],cwd=repo,text=True)
assert set(status.splitlines())=={'?? 1C_model_check/','?? 1C_additional_diagnostics/'},status
record={'passed':True,'previous_1C_files_preserved':len(before),'tracked_files_unchanged':True,'all_recorded_sources_unchanged':True,'four_phases_successful_after_float_comparison_fix':True,'original_verification_failure_preserved':True,'git_status':status,'commit_push_notion_changes':False}
(R/'final_audit.json').write_text(json.dumps(record,indent=2))
files=sorted(str(p.relative_to(R)) for p in R.rglob('*') if p.is_file() and 'cache' not in p.parts and '__pycache__' not in p.parts)
(R/'FILE_INDEX.txt').write_text('\n'.join(files)+'\n');print(json.dumps(record,indent=2))
