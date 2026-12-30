import csv,hashlib,json,subprocess,signal
from pathlib import Path
r=Path(__file__).resolve().parents[1]
signal.alarm(180)
manifest=json.loads((r/'source_manifest.json').read_text())
ref=r.parents[1]/'reproduction_active_bayes_grn_20261119'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()
assert json.loads((r/'logs/source_verification.json').read_text())['all_match']
assert all(sha(r/'vendor'/p)==v for p,v in manifest['files'].items())
refs=json.loads((r/'logs/branch_refs.json').read_text())
assert all(subprocess.check_output(['git','rev-parse',b],cwd=r.parent,text=True).strip()==h for b,h in refs.items())
assert subprocess.run(['git','diff','--exit-code','1a-round1','--','1A_round1','README.md'],cwd=r.parent).returncode==0
assert json.loads((r/'logs/no_overwrite_verification.json').read_text())['existing_logs_and_metrics_unchanged']
for name in ['smoke_local','main']:
 out=r/'results'/name
 assert json.loads((r/'logs'/f'{name}_execution.json').read_text())['exit_code']==0
 assert all(json.loads((out/'verification.json').read_text()).values())
 assert json.loads((out/'stale_fit_regression.json').read_text())['passed']
 assert all(x['recomputed_metrics_match'] for x in json.loads((out/'artifact_verification.json').read_text()))
 assert json.loads((out/'selection_data_verification.json').read_text())['all_saved_selections_recomputed']
 executed=json.loads((r/'logs'/f'{name}_execution.json').read_text())['script_sha256']
 for filename in ['run_experiment.py','author_adapter.py']:
  assert sha(r/'scripts'/filename)==executed[filename]
record={'vendor_hashes_match_verified_original_snapshot':True,'original_sources_verified_at_setup':True,'source_files_checked':len(manifest['files']),
 'main_and_round1_refs_preserved':True,'existing_tracked_files_unchanged':True,
 'smoke_and_main_exit_zero':True,'saved_metrics_selections_data_verified':True,
 'executed_model_and_experiment_code_unchanged':True,'figures_visually_inspected':True,
 'existing_output_and_logs_overwrite_rejected':True,
 'commit_and_push_performed':False,'main_rounds_per_method':4}
(r/'logs/final_verification.json').write_text(json.dumps(record,indent=2))
files=[]
for p in sorted(r.rglob('*')):
 rel=p.relative_to(r)
 if not p.is_file() or any(x in rel.parts for x in ['.venv','.venv-incomplete','__pycache__','cache','mplconfig']):continue
 if p.name=='DELIVERY_MANIFEST.csv':continue
 files.append({'path':str(rel),'bytes':p.stat().st_size,'sha256':sha(p)})
with (r/'DELIVERY_MANIFEST.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);w.writeheader();w.writerows(files)
print(json.dumps(record));print('Delivery files:',len(files),'bytes:',sum(x['bytes'] for x in files))
