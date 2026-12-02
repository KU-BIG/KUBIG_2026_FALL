"""Read-only, bounded HTTP range access to the public plate SQLite database.
Requires apsw==3.54.0.0; all reads capped at 16 MiB per process.
"""
import apsw, json, urllib.request, time
from pathlib import Path
URL = "https://cellpainting-gallery.s3.amazonaws.com/cpg0000-jump-pilot/source_4/workspace/backend/2020_11_04_CPJUMP1/BR00117011/BR00117011.sqlite"
SIZE = 14693106688
OUT = Path("cellflux_jump/evaluation_design/raw_site_check")
class RemoteFile:
    def __init__(self):
        self.cache = {}; self.bytes = 0; self.requests = 0; self.etag = None; self.started = time.monotonic()
    def xRead(self, amount, offset):
        result = bytearray()
        while amount:
            start = offset // 65536 * 65536
            if start not in self.cache:
                end = min(start+65536, SIZE)-1
                if self.bytes + end-start+1 > 16*1024*1024 or time.monotonic()-self.started > 180:
                    raise RuntimeError("Bounded read limit reached")
                headers = {"Range":f"bytes={start}-{end}"}
                if self.etag: headers["If-Match"] = self.etag
                with urllib.request.urlopen(urllib.request.Request(URL, headers=headers), timeout=20) as response:
                    assert response.status == 206
                    assert response.headers["Content-Range"] == f"bytes {start}-{end}/{SIZE}"
                    etag = response.headers["ETag"]
                    if self.etag: assert etag == self.etag
                    self.etag = etag
                    data = response.read(end-start+2)
                    assert len(data) == end-start+1
                self.cache[start] = data; self.bytes += len(data); self.requests += 1
            chunk = self.cache[start][offset-start:offset-start+amount]
            if not chunk: raise RuntimeError("Unexpected EOF")
            result.extend(chunk); amount -= len(chunk); offset += len(chunk)
        return bytes(result)
    def xFileSize(self): return SIZE
    def xClose(self): pass
    def xLock(self, level): pass
    def xUnlock(self, level): pass
    def xCheckReservedLock(self): return False
    def xFileControl(self, op, ptr): return False
    def xSectorSize(self): return 4096
    def xDeviceCharacteristics(self): return apsw.SQLITE_IOCAP_IMMUTABLE
class RemoteVFS(apsw.VFS):
    def __init__(self):
        super().__init__("cellflux_http_readonly", "")
        self.file = RemoteFile()
    def xOpen(self, name, flags):
        if not flags[0] & apsw.SQLITE_OPEN_MAIN_DB: raise RuntimeError("Only main database reads allowed")
        flags[1] = apsw.SQLITE_OPEN_READONLY
        return self.file
    def xAccess(self, name, flags): return False

def connect():
    vfs = RemoteVFS()
    db = apsw.Connection("public-plate.sqlite", flags=apsw.SQLITE_OPEN_READONLY, vfs="cellflux_http_readonly")
    return vfs, db

def main():
    vfs, db = connect()
    schema = list(db.execute("SELECT type,name,tbl_name,rootpage,sql FROM sqlite_master"))
    report = {"url":URL,"file_bytes":SIZE,"apsw_version":apsw.apswversion(),"schema":schema,"downloaded_bytes":vfs.file.bytes,"requests":vfs.file.requests,"etag":vfs.file.etag}
    (OUT/"sqlite_schema.json").write_text(json.dumps(report,indent=2)+chr(10))
    print("SCHEMA",[(r[0],r[1],r[3]) for r in schema])
    print("INDEXES",[r[4] for r in schema if r[0]=="index"])
    print("DOWNLOADED_BYTES",vfs.file.bytes)
if __name__ == "__main__": main()
