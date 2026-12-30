from pathlib import Path
import csv,gzip,json,hashlib,collections,math
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'evaluation_design'; P=D/'public_profiles'
candidates=list(csv.DictReader((D/'candidate_readiness.csv').open()))
man=json.loads((P/'source_manifest.json').read_text()); profiles={}; stats=[]
for m in man:
    path=P/(m['plate']+'_normalized_negcon.csv.gz'); assert hashlib.sha256(path.read_bytes()).hexdigest()==m['sha256']
    with gzip.open(path,'rt') as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
    assert len(rows)==384 and len({r['Metadata_Well'] for r in rows})==384
    assert {r['Metadata_Plate'] for r in rows}=={m['plate']}
    profiles[m['plate']]={r['Metadata_Well']:r for r in rows}
    stats.append(dict(plate=m['plate'],rows=len(rows),control_types=dict(collections.Counter(r['Metadata_control_type'] for r in rows)),feature_count=sum(k.startswith(('Cells_','Cytoplasm_','Nuclei_')) for k in fields)))
result=[]; selected=[]
for c in candidates:
    for pair in c['plate_wells'].split(';'):
        plate,well=pair.split(':'); r=profiles[plate][well]
        exact=r['Metadata_broad_sample']==c['broad_sample']
        result.append(dict(drug=c['drug'],plate=plate,well=well,expected_broad_sample=c['broad_sample'],profile_broad_sample=r['Metadata_broad_sample'],profile_drug=r['Metadata_pert_iname'],broad_id_exact_match=exact,control_type=r['Metadata_control_type'],response_strength='unassigned'))
        selected.append(r)
with (D/'profile_candidate_matches.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=result[0].keys(),lineterminator=chr(10)); w.writeheader(); w.writerows(result)
assert len(result)==18
report=dict(passed=all(r['broad_id_exact_match'] for r in result),candidate_drugs=len(candidates),matched_plate_wells=len(result),all_broad_ids_exact=all(r['broad_id_exact_match'] for r in result),profiles=stats,source_bytes=sum(m['bytes'] for m in man),response_strength_assigned=False,segmentation_tested=False)
(D/'profile_join_validation.json').write_text(json.dumps(report,indent=2)+chr(10))
print(json.dumps(report,indent=2)); print('MISMATCHES',[r for r in result if not r['broad_id_exact_match']])
assert report['passed']
