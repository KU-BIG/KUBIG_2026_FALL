import concurrent.futures,hashlib,json,re,urllib.request
from pathlib import Path
P=Path("cellflux_jump/evaluation_design/preprocessing_feasibility");P.mkdir(exist_ok=True);(P/".gitignore").write_text("assets/"+chr(10))
d=json.loads(Path("cellflux_jump/evaluation_design/raw_site_check/impa_source_inventory.json").read_text())
files=[f for f in d["files"] if f.endswith((".py",".yaml",".yml",".md"))]
pattern=re.compile(r"illum|flatfield|percentile|quantiz|uint8|rescale|np\.log|numpy\.log",re.I)
def scan(f):
    u="https://raw.githubusercontent.com/theislab/IMPA/"+d["commit"]+"/"+f
    with urllib.request.urlopen(u,timeout=30) as r:b=r.read(1_000_001)
    assert len(b)<=1_000_000
    lines=b.decode().splitlines()
    return {"path":f,"url":u,"bytes":len(b),"sha256":hashlib.sha256(b).hexdigest(),"matches":[{"line":i+1,"text":l[:500]} for i,l in enumerate(lines) if pattern.search(l)]}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:results=list(ex.map(scan,files))
report={"commit":d["commit"],"extensions":[".py",".yaml",".yml",".md"],"files_scanned":len(results),"bytes":sum(x["bytes"] for x in results),"results":results,"scope_note":"Pinned repository code/config/docs only; not notebooks, archived releases, external preprocessing assets or author correspondence."}
(P/"source_audit.json").write_text(json.dumps(report,indent=2)+chr(10))
print("SCANNED",len(results),report["bytes"])
for r in results:
    if r["matches"]:print(r["path"],r["matches"][:8])
