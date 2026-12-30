"""Fetch pinned public CellFlux model assets; no model execution."""
from pathlib import Path
import hashlib,json,urllib.request
ROOT=Path(__file__).resolve().parents[1]
REV='ac33c8d5d74b06062bb3de571ff14d47314eb27e'
BASE='https://huggingface.co/suyc21/CellFlux/resolve/'+REV+'/'
ASSETS=[('data/cpg0000/cpg0000_combined_embeddings.csv','data/embeddings/cpg0000_combined_embeddings.csv','d6950ffc945700e5317fcce26869cf03c6b11924e01eec25eb5baa25e24b447f',6160200),('checkpoints/cellflux/cpg0000/checkpoint.pth','checkpoints/checkpoint.pth','486b4491ede0c425b7a1f14ea221891c3b66dcbb9820bb2053e6af9b939d0eb1',901638255)]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def main():
    result=[]
    for remote,local,expected,size in ASSETS:
        p=ROOT/local;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists() or sha(p)!=expected:
            tmp=p.with_suffix(p.suffix+'.part');n=0;last=0
            with urllib.request.urlopen(BASE+remote,timeout=120) as response,tmp.open('wb') as f:
                while chunk:=response.read(8*1024*1024):
                    n+=len(chunk)
                    if n>size:raise ValueError('Asset exceeds pinned size')
                    f.write(chunk)
                    if n-last>=100000000: print(local,n,'/',size,flush=True);last=n
            assert tmp.stat().st_size==size and sha(tmp)==expected
            tmp.replace(p)
        assert p.stat().st_size==size and sha(p)==expected
        result.append(dict(path=local,url=BASE+remote,sha256=expected,bytes=size))
        print('VERIFIED',local,flush=True)
    out=ROOT/'pilot_runtime';out.mkdir(exist_ok=True)
    (out/'asset_verification.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
