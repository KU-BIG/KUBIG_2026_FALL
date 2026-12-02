"""Bounded streaming extraction of approved expanded manifest. No GPU/model code."""
import collections,concurrent.futures,csv,hashlib,io,json,os,shutil,struct,tarfile,threading,time,traceback,zlib
from pathlib import Path,PurePosixPath
import numpy as np
import urllib.request
P=Path("cellflux_jump/evaluation_design/expanded_manifest");OUT=P/"assets/images";OUT.mkdir(parents=True,exist_ok=True)
(P/".gitignore").write_text("assets/"+chr(10))
PLAN=json.loads((P/"preparation_summary.json").read_text());URL=PLAN["download_plan"]["source"];CAP=14_000_000_000
ARCH=json.loads(Path("cellflux_jump/evaluation_design/preprocessing_feasibility/archive_inventory.json").read_text());TOTAL=ARCH["archive_bytes"]
ROWS=list(csv.DictReader((P/"image_manifest.csv").open()));assert len(ROWS)==440 and hashlib.sha256((P/"image_manifest.csv").read_bytes()).hexdigest()==PLAN["manifest_sha256"]
WANTED={r["archive_suffix"]:r for r in ROWS};assert len(WANTED)==440
LEDGER=P/"download_budget.json";lock=threading.Lock()
budget=json.loads(LEDGER.read_text()) if LEDGER.exists() else {"reserved_bytes":0,"requests":0,"cap_bytes":CAP}
state={"status":"running","started_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"requested_images":440,"images":[],"files_scanned":0,"compressed_bytes_consumed":0,"manifest_sha256":PLAN["manifest_sha256"],"gpu_used":False,"full_archive_crc_verified":False,"note":"Per-file SHA256 recorded; whole archive CRC is not checked when stopping early."}
found=set();etag=None;last=0

def atomic(path,obj):
 tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(obj,indent=2)+chr(10));tmp.replace(path)
def save():
 with lock:state["budget_reserved_bytes"]=budget["reserved_bytes"];state["http_requests"]=budget["requests"]
 state["found_images"]=len(found);state["elapsed_seconds"]=round(time.monotonic()-started,1)
 atomic(P/"download_report.json",state)
def get_range_once(start,end):
 global etag
 n=end-start+1
 with lock:
  assert budget["reserved_bytes"]+n<=CAP,"Transfer cap reached"
  budget["reserved_bytes"]+=n;budget["requests"]+=1;atomic(LEDGER,budget)
 headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"}
 if etag:headers["If-Match"]=etag
 with urllib.request.urlopen(urllib.request.Request(URL,headers=headers),timeout=120) as r:
  assert r.status==206 and r.headers.get("Content-Range")==f"bytes {start}-{end}/{TOTAL}","Range response mismatch"
  tag=r.headers.get("ETag")
  with lock:
   if etag and tag:assert etag==tag,"Source changed"
   if tag:etag=tag
  b=r.read(n);assert len(b)==n,"Truncated range"
  return b
def get_range(start,end):
 for attempt in range(4):
  try:return get_range_once(start,end)
  except urllib.error.HTTPError as e:
   if e.code not in (429,500,502,503,504) or attempt==3:raise
   print("RETRY_HTTP",e.code,"attempt",attempt+1,flush=True);time.sleep(3*(attempt+1))

class ParallelRange:
 def __init__(self,start,total):
  self.start=start;self.total=total;self.next=0;self.queue=collections.deque();self.pool=concurrent.futures.ThreadPoolExecutor(max_workers=2);self.buf=b"";self.pos=0
  for _ in range(2):self.submit()
 def submit(self):
  if self.next>=self.total:return
  n=min(16*1024*1024,self.total-self.next);lo=self.start+self.next;self.next+=n;self.queue.append(self.pool.submit(get_range,lo,lo+n-1))
 def read(self,n):
  if self.pos>=len(self.buf):
   if not self.queue:return b""
   self.buf=self.queue.popleft().result();self.pos=0;self.submit()
  b=self.buf[self.pos:self.pos+n];self.pos+=len(b);return b
 def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
class Inflate(io.RawIOBase):
 def __init__(self,raw,total):self.raw=raw;self.remaining=total;self.pending=b"";self.z=zlib.decompressobj(-15)
 def readable(self):return True
 def readinto(self,b):
  global last
  while True:
   if self.pending:
    chunk=self.z.decompress(self.pending,len(b));self.pending=self.z.unconsumed_tail
    if chunk:b[:len(chunk)]=chunk;return len(chunk)
   elif self.remaining:
    chunk=self.raw.read(min(1048576,self.remaining));assert chunk,"Unexpected end"
    self.remaining-=len(chunk);state["compressed_bytes_consumed"]+=len(chunk);self.pending=chunk
    if time.monotonic()-last>20:
     last=time.monotonic();save();print("PROGRESS",len(found),"/440",round(state["compressed_bytes_consumed"]/1e9,3),"GB",state["files_scanned"],"members",flush=True)
   else:
    assert self.z.eof,"Incomplete ZIP stream"
    return 0

def keep(key,payload,source):
 row=WANTED[key];a=np.load(io.BytesIO(payload),allow_pickle=False)
 assert a.shape==(96,96,5) and a.dtype==np.uint8 and np.isfinite(a).all(),"Bad NPY: "+key
 path=OUT/key;assert ".." not in PurePosixPath(key).parts and not key.startswith("/")
 path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():
  tmp=path.with_suffix(".npy.part");tmp.write_bytes(payload);tmp.replace(path)
 else:assert hashlib.sha256(path.read_bytes()).digest()==hashlib.sha256(payload).digest()
 channels=[{"channel":c,"min":int(a[:,:,c].min()),"max":int(a[:,:,c].max()),"mean":float(a[:,:,c].mean()),"std":float(a[:,:,c].std()),"zero_fraction":float((a[:,:,c]==0).mean()),"saturated_fraction":float((a[:,:,c]==255).mean())} for c in range(5)]
 state["images"].append({"sample_id":row["sample_id"],"role":row["role"],"condition":row["condition"],"plate":row["plate"],"well":row["well"],"released_split":row["released_split"],"archive_suffix":key,"path":str(path),"source":source,"bytes":len(payload),"sha256":hashlib.sha256(payload).hexdigest(),"shape":list(a.shape),"dtype":str(a.dtype),"channels":channels,"constant_channels":[x["channel"] for x in channels if x["min"]==x["max"]]})
 found.add(key)
started=time.monotonic()
def main():
 assert shutil.disk_usage(".").free>=500_000_000
 for key,row in WANTED.items():
  dest=OUT/key
  if dest.exists():keep(key,dest.read_bytes(),"existing_destination")
  elif row["local_existing_path"]:keep(key,Path(row["local_existing_path"]).read_bytes(),"existing_validation")
 save();print("REUSED",len(found),flush=True)
 if len(found)<440:
  header=get_range(1649,1649+255);h=struct.unpack_from("<4s5H3L2H",header)
  assert h[0]==b"PK"+bytes([3,4]) and h[3]==8
  name=header[30:30+h[-2]].decode();assert name==PLAN["download_plan"]["zip_member"]
  start=1649+30+h[-2]+h[-1];total=PLAN["download_plan"]["compressed_member_bytes"]
  state["zip_member"]=name;state["zip_data_start"]=start;state["zip_compressed_bytes"]=total
  network=ParallelRange(start,total)
  try:
   source=io.BufferedReader(Inflate(network,total),buffer_size=262144)
   with tarfile.open(fileobj=source,mode="r|gz") as archive:
    for member in archive:
     state["files_scanned"]+=1
     key="/".join(PurePosixPath(member.name).parts[-3:])
     if key not in WANTED or key in found:continue
     assert member.isfile() and 0<member.size<1_000_000
     payload=archive.extractfile(member).read();assert len(payload)==member.size
     keep(key,payload,member.name)
     if len(found)%20==0:save();print("FOUND",len(found),flush=True)
     if len(found)==440:break
  finally:network.close()
 state["missing_paths"]=sorted(set(WANTED)-found)
 assert not state["missing_paths"],"Requested images missing"
 state["status"]="complete";save();print("COMPLETE",len(found),"images",state["budget_reserved_bytes"],"reserved bytes",flush=True)
if __name__=="__main__":
 try:main()
 except Exception as e:
  state["status"]="failed";state["error"]=repr(e);state["missing_paths"]=sorted(set(WANTED)-found);save();traceback.print_exc();raise
