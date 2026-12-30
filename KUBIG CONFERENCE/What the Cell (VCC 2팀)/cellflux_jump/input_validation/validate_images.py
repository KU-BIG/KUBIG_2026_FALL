import csv, hashlib, io, json, struct, tarfile, time, zlib, sys, traceback
from pathlib import Path, PurePosixPath
import requests
import numpy as np
ROOT=Path(__file__).resolve().parent
(ROOT/'images').mkdir(exist_ok=True)
URL='https://zenodo.org/records/14618599/files/IMPA_source.zip?download=1'
META='https://huggingface.co/suyc21/CellFlux/resolve/ac33c8d5d74b06062bb3de571ff14d47314eb27e/data/cpg0000/metadata_large_gene2vec_subset.csv'
EXPECTED='e74e516d3189a009761b3a0bf8f0286040e99fc18cb22a60b1597a793da1618d'
IDS=['BRD-K91543828-001-02-0','BRD-K37355418-236-01-6','BRD-K30177383-001-01-0','BRD-A84687895-001-03-2','BRD-K55966568-001-09-6']
SEED='cellflux-input-check-v1'
state={'status':'running','archive_bytes_read':0,'files_scanned':0,'images':[], 'errors':[], 'numpy_version':np.__version__, 'python_version':sys.version, 'source_url':URL}
def save():
 p=ROOT/'validation_report.json.tmp'
 p.write_text(json.dumps(state,indent=2)+chr(10))
 p.replace(ROOT/'validation_report.json')
def get_range(start,end):
 r=requests.get(URL,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(30,120))
 if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/33762690906':
  r.close(); raise RuntimeError('Server did not honor exact range; stopped before downloading body')
 return r
from concurrent.futures import ThreadPoolExecutor
from collections import deque
class ParallelRange:
 def __init__(self,start,total):
  self.start=start;self.total=total;self.next=0;self.pool=ThreadPoolExecutor(max_workers=8);self.queue=deque();self.buf=b'';self.pos=0
  for _ in range(8):self.submit()
 def submit(self):
  if self.next>=self.total:return
  lo=self.start+self.next;size=min(16*1024*1024,self.total-self.next);self.next+=size
  self.queue.append(self.pool.submit(self.fetch,lo,size))
 def fetch(self,lo,size):
  with get_range(lo,lo+size-1) as r:
   data=r.raw.read(size+1)
  if len(data)!=size:raise EOFError('Incomplete range chunk')
  return data
 def read(self,n):
  if self.pos==len(self.buf):
   if not self.queue:return b''
   self.buf=self.queue.popleft().result();self.pos=0;self.submit()
  b=self.buf[self.pos:self.pos+n];self.pos+=len(b);return b
 def __enter__(self):return self
 def __exit__(self,*args):
  self.pool.shutdown(wait=True,cancel_futures=True)

class InflateStream(io.RawIOBase):
 def __init__(self,raw,total):
  super().__init__();self.raw=raw;self.remaining=total;self.pending=b'';self.z=zlib.decompressobj(-15);self.last=time.monotonic()
 def readable(self):return True
 def readinto(self,b):
  while True:
   if self.pending:
    chunk=self.z.decompress(self.pending,len(b));self.pending=self.z.unconsumed_tail
    if chunk:b[:len(chunk)]=chunk;return len(chunk)
   elif self.remaining:
    chunk=self.raw.read(min(1048576,self.remaining))
    if not chunk:raise EOFError('Truncated network stream')
    self.remaining-=len(chunk);state['archive_bytes_read']+=len(chunk);self.pending=chunk
    if time.monotonic()-self.last>20:
     self.last=time.monotonic();save();print(f"PROGRESS {state['archive_bytes_read']/1e9:.3f} GB; {len(state['images'])}/24 images; {state['files_scanned']} files",flush=True)
   else:
    if not self.z.eof:raise EOFError('Incomplete outer ZIP deflate stream')
    return 0

def main():
 print('Fetching pinned metadata',flush=True)
 meta=ROOT/'metadata.csv'
 if not meta.exists():
  r=requests.get(META,timeout=120);r.raise_for_status();payload=r.content
  if hashlib.sha256(payload).hexdigest()!=EXPECTED:raise RuntimeError('Metadata checksum mismatch')
  meta.write_bytes(payload)
 payload=meta.read_bytes()
 if hashlib.sha256(payload).hexdigest()!=EXPECTED:raise RuntimeError('Metadata checksum mismatch')
 rows=list(csv.DictReader(io.StringIO(payload.decode())))
 plates=sorted({r['PLATE'] for r in rows if r['PERT_TYPE']=='Compound'})
 def pick(rs):return min(rs,key=lambda r:hashlib.sha256((SEED+'|'+r['SAMPLE_KEY']).encode()).hexdigest())
 chosen=[]
 for bid in IDS:
  for plate in plates:chosen.append(pick([r for r in rows if r['BROAD_SAMPLE']==bid and r['PLATE']==plate and r['STATE']=='trt' and r['SPLIT']=='test']))
 for plate in plates:chosen.append(pick([r for r in rows if r['BROAD_SAMPLE']=='DMSO' and r['STATE']=='control' and r['PLATE']==plate and r['SPLIT']=='test']))
 wanted={}
 for r in chosen:
  p=r['SAMPLE_KEY'].split('_');key='/'.join([p[0],'_'.join(p[1:3]),'_'.join(p[1:])+'.npy'])
  wanted[key]=r
 assert len(wanted)==24
 state['manifest']=[dict(relative_image_path=k,**{c:r[c] for c in ['SAMPLE_KEY','BROAD_SAMPLE','CPD_NAME','PLATE','WELL','STATE','SPLIT']}) for k,r in wanted.items()]
 state['metadata_sha256']=EXPECTED
 # Local ZIP header confirms the previously inspected central-directory entry.
 with get_range(1649,1649+255) as r:header=r.raw.read(256)
 h=struct.unpack_from('<4s5H3L2H',header)
 if h[0]!=b'PK\x03\x04' or h[3]!=8:raise RuntimeError('Unexpected ZIP member header')
 name=header[30:30+h[-2]].decode()
 if name!='IMPA_sources/datasets/cpg0000_u2os_normalized_segmented_large.tar.gz':raise RuntimeError(name)
 start=1649+30+h[-2]+h[-1];total=13211524076
 state['member_name']=name;state['member_start']=start;state['member_compressed_bytes']=total
 state['archive_integrity_note']='Only requested images retained; full archive CRC not verified when stopping early. Per-image SHA256 recorded.'
 save();print('Streaming CPG0000 only; limit 13.212 GB; no full archive saved',flush=True)
 found=set();first=[]
 with ParallelRange(start,total) as response:
  source=io.BufferedReader(InflateStream(response,total),buffer_size=262144)
  with tarfile.open(fileobj=source,mode='r|gz') as archive:
   for member in archive:
    state['files_scanned']+=1
    if len(first)<12:first.append(member.name);state['first_archive_members']=first
    key='/'.join(PurePosixPath(member.name).parts[-3:])
    if key not in wanted or key in found:continue
    if not member.isfile() or member.size>10000000:raise RuntimeError('Unexpected image member type/size')
    payload=archive.extractfile(member).read()
    arr=np.load(io.BytesIO(payload),allow_pickle=False)
    finite=bool(np.isfinite(arr).all())
    record={k:wanted[key][k] for k in ['SAMPLE_KEY','BROAD_SAMPLE','CPD_NAME','PLATE','WELL','STATE','SPLIT']}
    record.update(path='images/'+key,archive_path=member.name,bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest(),shape=list(arr.shape),dtype=str(arr.dtype),finite=finite,min=float(np.min(arr)),max=float(np.max(arr)))
    if arr.ndim==3:
     record['channels']=[{'index':c,'min':float(arr[:,:,c].min()),'max':float(arr[:,:,c].max()),'mean':float(arr[:,:,c].mean()),'std':float(arr[:,:,c].std()),'zero_fraction':float(np.mean(arr[:,:,c]==0))} for c in range(arr.shape[2])]
    record['expected_shape']=list(arr.shape)==[96,96,5]
    record['in_0_255_range']=finite and record['min']>=0 and record['max']<=255
    dest=ROOT/'images'/key;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(payload)
    found.add(key);state['images'].append(record);save()
    print(f"FOUND {len(found)}/24 {record['CPD_NAME']} {record['PLATE']} {arr.shape} {arr.dtype} [{record['min']}, {record['max']}]",flush=True)
    if len(found)==24:break
 state['missing_paths']=sorted(set(wanted)-found)
 state['shape_check_passed']=len(found)==24 and all(r['expected_shape'] for r in state['images'])
 state['range_check_passed']=len(found)==24 and all(r['in_0_255_range'] for r in state['images'])
 state['biological_channel_order']='Not established from array alone'
 state['status']='complete' if len(found)==24 else 'incomplete'
 save();print('FINAL',json.dumps({k:state[k] for k in ['status','archive_bytes_read','shape_check_passed','range_check_passed','missing_paths']}),flush=True)
try:main()
except Exception:
 state['status']='failed';state['errors'].append(traceback.format_exc());save();traceback.print_exc();sys.exit(1)
