from pathlib import Path
import urllib.request,json,hashlib,gzip,csv
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evaluation_design/public_profiles'; OUT.mkdir(exist_ok=True)
(OUT/'.gitignore').write_text('*.csv.gz'+chr(10))
repo='carpenter-singh-lab/2024_Chandrasekaran_NatureMethods'
def get(url):
    with urllib.request.urlopen(url,timeout=60) as r: return r.read()
lock=OUT/'source_manifest.json'
commit=json.loads(lock.read_text())[0]['commit'] if lock.exists() else json.loads(get('https://api.github.com/repos/'+repo+'/commits/main'))['sha']
manifest=[]
for plate in ['BR00117011','BR00117012']:
    rel='profiles/2020_11_04_CPJUMP1/'+plate+'/'+plate+'_normalized_negcon.csv.gz'
    raw='https://raw.githubusercontent.com/'+repo+'/'+commit+'/'+rel
    pointer=get(raw).decode(); info=dict(line.split(' ',1) for line in pointer.splitlines())
    size=int(info['size']); expected=info['oid'].split(':')[1]; assert size<20_000_000
    url='https://media.githubusercontent.com/media/'+repo+'/'+commit+'/'+rel
    p=OUT/(plate+'_normalized_negcon.csv.gz')
    data=p.read_bytes() if p.exists() else get(url)
    assert len(data)==size and hashlib.sha256(data).hexdigest()==expected
    if not p.exists(): p.write_bytes(data)
    with gzip.open(p,'rt') as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
    print(plate,'bytes',size,'rows',len(rows),'columns',len(fields))
    meta=[k for k in fields if k.startswith('Metadata')]; print('METADATA',meta); print({k:rows[0][k] for k in meta})
    manifest.append(dict(plate=plate,bytes=size,sha256=expected,url=url,commit=commit,rows=len(rows),columns=len(fields),metadata_columns=meta))
(OUT/'source_manifest.json').write_text(json.dumps(manifest,indent=2)+chr(10))
print('DOWNLOAD_VERIFIED',sum(r['bytes'] for r in manifest))
