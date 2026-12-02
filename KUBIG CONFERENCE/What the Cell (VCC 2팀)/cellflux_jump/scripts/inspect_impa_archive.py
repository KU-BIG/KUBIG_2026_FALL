import io,json,urllib.request,zipfile
from pathlib import Path
P=Path("cellflux_jump/evaluation_design/preprocessing_feasibility")
URL="https://zenodo.org/records/14618599/files/IMPA_source.zip?download=1"
class RangeReader(io.RawIOBase):
    def __init__(self):
        self.pos=0;self.total=0;self.etag=None
        with urllib.request.urlopen(urllib.request.Request(URL,headers={"Range":"bytes=0-0"}),timeout=30) as r:
            assert r.status==206;self.size=int(r.headers["Content-Range"].split("/")[1]);assert len(r.read(2))==1;self.total=1;self.etag=r.headers.get("ETag")
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        assert 0<=self.pos<=self.size
        return self.pos
    def read(self,n=-1):
        n=self.size-self.pos if n<0 else min(n,self.size-self.pos)
        if n==0:return b""
        assert self.total+n<=2_000_000,"Archive metadata read limit reached"
        end=self.pos+n-1;headers={"Range":f"bytes={self.pos}-{end}"}
        if self.etag:headers["If-Match"]=self.etag
        with urllib.request.urlopen(urllib.request.Request(URL,headers=headers),timeout=30) as r:
            assert r.status==206 and r.headers["Content-Range"]==f"bytes {self.pos}-{end}/{self.size}"
            b=r.read(n+1);assert len(b)==n
        self.total+=n;self.pos+=n;return b
r=RangeReader()
with zipfile.ZipFile(r) as z:
    members=[{"name":x.filename,"bytes":x.file_size,"compressed_bytes":x.compress_size} for x in z.infolist()]
    matches=[x for x in members if any(s in x["name"].lower() for s in ["preprocess","illum","flatfield","normaliz"]) or x["name"].endswith((".py",".ipynb"))]
report={"url":URL,"archive_bytes":r.size,"metadata_bytes_read":r.total,"members":members,"code_and_preprocessing_candidates":matches,"nested_archives_inspected":False}
(P/"archive_inventory.json").write_text(json.dumps(report,indent=2)+chr(10))
print("ZIP_MEMBERS",len(members),"BYTES_READ",r.total)
print("MATCHES",matches)
