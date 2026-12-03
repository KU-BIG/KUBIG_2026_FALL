"""Bounded streaming extraction of approved expanded manifest. No GPU/model code."""
import collections,concurrent.futures,csv,hashlib,io,json,os,shutil,struct,tarfile,threading,time,traceback,zlib
from pathlib import Path,PurePosixPath
import numpy as np
import fcntl
import http.client
import os
import urllib.request
P=Path("cellflux_jump/evaluation_design/expanded_manifest");OUT=P/"assets/images";OUT.mkdir(parents=True,exist_ok=True)
(P/".gitignore").write_text("assets/"+chr(10))
PLAN=json.loads((P/"preparation_summary.json").read_text());URL=PLAN["download_plan"]["source"];CAP=16_000_000_000
ARCH=json.loads(Path("cellflux_jump/evaluation_design/preprocessing_feasibility/archive_inventory.json").read_text());TOTAL=ARCH["archive_bytes"]
ROWS=list(csv.DictReader((P/"image_manifest.csv").open()));assert len(ROWS)==440 and hashlib.sha256((P/"image_manifest.csv").read_bytes()).hexdigest()==PLAN["manifest_sha256"]
WANTED={r["archive_suffix"]:r for r in ROWS};assert len(WANTED)==440
LEDGER=P/"download_budget.json";lock=threading.Lock()
budget=json.loads(LEDGER.read_text()) if LEDGER.exists() else {"reserved_bytes":0,"requests":0,"cap_bytes":CAP}
state={"status":"running","started_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"requested_images":440,"images":[],"files_scanned":0,"compressed_bytes_consumed":0,"manifest_sha256":PLAN["manifest_sha256"],"gpu_used":False,"full_archive_crc_verified":False,"note":"Per-file SHA256 and ZIP member CRC are checked; other ZIP members are out of scope."}
found=set();etag=None;last=0

def atomic(path,obj):
 tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(obj,indent=2)+chr(10));tmp.replace(path)
def save():
 with lock:state["budget_reserved_bytes"]=budget["reserved_bytes"];state["http_requests"]=budget["requests"]
 state["found_images"]=len(found);state["elapsed_seconds"]=round(time.monotonic()-started,1)
 atomic(P/"download_report.json",state)
CHUNK_SIZE = 8 * 1024 * 1024
CACHE_ROOT = P / "assets" / "range_cache"


class ShortRangeError(OSError):
    pass


def get_range_once(start, end):
    size = end - start + 1
    with lock:
        if budget["reserved_bytes"] + size > CAP:
            raise RuntimeError("Transfer cap reached")
        budget["reserved_bytes"] += size
        budget["requests"] += 1
        atomic(LEDGER, budget)
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    if etag is not None:
        headers["If-Match"] = etag
    request = urllib.request.Request(URL, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        expected = f"bytes {start}-{end}/{TOTAL}"
        if response.status != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError(f"Unexpected range response for {start}-{end}")
        tag = response.headers.get("ETag")
        if etag is not None and tag != etag:
            raise ValueError("Source ETag changed or was omitted")
        payload = response.read(size)
        if len(payload) != size:
            raise ShortRangeError(f"Received {len(payload)} of {size} bytes")
        return payload, tag


def fetch_range(start, end):
    for attempt in range(4):
        try:
            return get_range_once(start, end)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            error = exc
        except (ShortRangeError, http.client.IncompleteRead, TimeoutError,
                ConnectionError, urllib.error.URLError) as exc:
            if attempt == 3:
                raise
            error = exc
        print(f"RETRY_RANGE {start}-{end}: {error}", flush=True)
        time.sleep(3 * (attempt + 1))


def get_range(start, end):
    path = cache_dir / f"{start}-{end}.bin"
    if path.exists():
        data = path.read_bytes()
        digest, payload = data[:32], data[32:]
        if len(payload) == end - start + 1 and hashlib.sha256(payload).digest() == digest:
            return payload
        print(f"REFETCH_CORRUPT_CACHE {start}-{end}", flush=True)
    payload, _ = fetch_range(start, end)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as f:
        f.write(hashlib.sha256(payload).digest())
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    return payload


def open_archive_header():
    global etag, cache_dir
    header, tag = fetch_range(1649, 1649 + 255)
    etag = tag if tag and tag.startswith('"') and tag.endswith('"') else None
    fields = struct.unpack_from("<4s5H3L2H", header)
    name = header[30:30 + fields[-2]].decode()
    if (fields[0] != b"PK\x03\x04" or fields[3] != 8 or not fields[2] & 8
            or name != PLAN["download_plan"]["zip_member"]):
        raise ValueError("Unexpected ZIP member header")
    start = 1649 + 30 + fields[-2] + fields[-1]
    total = PLAN["download_plan"]["compressed_member_bytes"]
    descriptor, _ = fetch_range(start + total, start + total + 23)
    signature, crc, compressed_size, unpacked_size = struct.unpack("<4sLQQ", descriptor)
    if (signature != b"PK\x07\x08" or compressed_size != total
            or crc != 3634629633 or unpacked_size != 13208876401):
        raise ValueError("ZIP member descriptor differs from the pinned release")
    identity = json.dumps([URL, TOTAL, etag, header.hex(), descriptor.hex()])
    cache_dir = CACHE_ROOT / hashlib.sha256(identity.encode()).hexdigest()
    cache_dir.mkdir(parents=True, exist_ok=True)
    state["archive_etag"] = etag
    state["cached_ranges_before_run"] = sum(1 for _ in cache_dir.glob("*.bin"))
    return name, start, total, crc, unpacked_size


class TransferBudgetError(RuntimeError):
    pass


def check_transfer_budget(start, total):
    missing_bytes = 0
    for offset in range(0, total, CHUNK_SIZE):
        size = min(CHUNK_SIZE, total - offset)
        first = start + offset
        path = cache_dir / f"{first}-{first + size - 1}.bin"
        if not path.exists() or path.stat().st_size != size + 32:
            missing_bytes += size
    if budget["reserved_bytes"] + missing_bytes > CAP:
        raise TransferBudgetError(
            f"Need at least {missing_bytes} more bytes; "
            f"{CAP - budget['reserved_bytes']} remain under the cap"
        )


class ParallelRange:
 def __init__(self,start,total):
  self.start=start;self.total=total;self.next=0;self.queue=collections.deque();self.pool=concurrent.futures.ThreadPoolExecutor(max_workers=2);self.buf=b"";self.pos=0
  for _ in range(2):self.submit()
 def submit(self):
  if self.next>=self.total:return
  n=min(CHUNK_SIZE,self.total-self.next);lo=self.start+self.next;self.next+=n;self.queue.append(self.pool.submit(get_range,lo,lo+n-1))
 def read(self,n):
  if self.pos>=len(self.buf):
   if not self.queue:return b""
   self.buf=self.queue.popleft().result();self.pos=0;self.submit()
  b=self.buf[self.pos:self.pos+n];self.pos+=len(b);return b
 def close(self):self.pool.shutdown(wait=True,cancel_futures=True)
class Inflate(io.RawIOBase):
 def __init__(self,raw,total):self.raw=raw;self.remaining=total;self.pending=b"";self.z=zlib.decompressobj(-15);self.crc=0;self.unpacked_size=0
 def readable(self):return True
 def readinto(self,b):
  global last
  while True:
   if self.pending:
    chunk=self.z.decompress(self.pending,len(b));self.pending=self.z.unconsumed_tail
    if self.z.unused_data:
     raise ValueError("Unexpected data after ZIP member")
    if chunk:
     self.crc=zlib.crc32(chunk,self.crc)
     self.unpacked_size+=len(chunk)
     b[:len(chunk)]=chunk
     return len(chunk)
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
 if shutil.disk_usage(OUT).free < max(0, CAP-budget["reserved_bytes"]) + 500_000_000:
  raise RuntimeError("Insufficient disk space for the remaining transfer budget")
 for key,row in WANTED.items():
  if row["local_existing_path"]:
   keep(key,Path(row["local_existing_path"]).read_bytes(),"existing_validation")
 save();print("REUSED",len(found),flush=True)
 if len(found)<440:
  name,start,total,crc,unpacked_size=open_archive_header()
  check_transfer_budget(start,total)
  state.update(zip_member=name,zip_data_start=start,zip_compressed_bytes=total)
  network=ParallelRange(start,total)
  try:
   inflated=Inflate(network,total)
   source=io.BufferedReader(inflated,buffer_size=262144)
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
   while source.read(1024*1024):
    pass
   if (not inflated.z.eof or inflated.remaining or inflated.crc!=crc
       or inflated.unpacked_size!=unpacked_size or inflated.z.unused_data):
    raise ValueError("ZIP member CRC or length mismatch")
   state["zip_member_crc_verified"]=True
  finally:network.close()
 state["missing_paths"]=sorted(set(WANTED)-found)
 assert not state["missing_paths"],"Requested images missing"
 state["status"]="complete";save();print("COMPLETE",len(found),"images",state["budget_reserved_bytes"],"reserved bytes",flush=True)
if __name__ == "__main__":
    with (OUT.parent / "acquisition.lock").open("a") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if LEDGER.exists():
            budget = json.loads(LEDGER.read_text())
        try:
            main()
        except Exception as exc:
            state["status"] = "failed"
            state["error"] = repr(exc)
            state["missing_paths"] = sorted(set(WANTED) - found)
            save()
            raise
