"""Acquire the public SRP307169 scPlantDB matrix into isolated test-only storage."""
import ctypes as ct
from ctypes import wintypes as w
import gzip
from pathlib import Path
import shutil
import time

from guard import OUT,ROOT,sha,read,now,require,cpu_only,save_json

DIR=OUT/"leaf"/"source"
HOST="biobigdata.nju.edu.cn"
RESOURCE="/scplantdb/datasets/SRP307169.h5ad.gz"
MATRIX=DIR/"SRP307169.h5ad"
ARCHIVE=DIR/"SRP307169.h5ad.gz"
RECEIPT=DIR/"source.json"
SIZE=75758302
ETAG='"6449261f-483fade"'


def acquire(part):
    # Use the native Windows certificate store. No project data is sent.
    api=ct.WinDLL("winhttp",use_last_error=True)
    H,U,P=w.HANDLE,w.DWORD,w.LPCWSTR
    handles=[]
    def call(name,ret,signature,*args):
        fn=getattr(api,name)
        fn.argtypes=signature
        fn.restype=ret
        res=fn(*args)
        if not res:
            raise ct.WinError(ct.get_last_error())
        if ret is H:
            handles.append(res)
        return res
    try:
        session=call("WinHttpOpen",H,[P,U,P,P,U],"RootCellAI-local-audit/1.0",0,None,None,0)
        call("WinHttpSetTimeouts",w.BOOL,[H,ct.c_int,ct.c_int,ct.c_int,ct.c_int],
             session,10000,30000,30000,60000)
        server=call("WinHttpConnect",H,[H,P,w.WORD,U],session,HOST,443,0)
        req=call("WinHttpOpenRequest",H,[H,P,P,P,P,H,U],server,"GET",RESOURCE,None,None,None,8388608)
        pos=part.stat().st_size if part.exists() else 0
        require(0<=pos<=SIZE,"Invalid partial file")
        if pos==SIZE:
            return
        header=(f"Range: bytes={pos}-\r\n" if pos else "")+f"If-Match: {ETAG}\r\n"
        call("WinHttpSendRequest",w.BOOL,[H,P,U,H,U,U,H],req,header,len(header),None,0,0,None)
        call("WinHttpReceiveResponse",w.BOOL,[H,H],req,None)
        buf=ct.create_unicode_buffer(8192)
        size=U(ct.sizeof(buf))
        call("WinHttpQueryHeaders",w.BOOL,[H,U,P,H,ct.POINTER(U),H],req,22,None,buf,ct.byref(size),None)
        txt=buf.value
        require((" 206 " if pos else " 200 ") in txt.splitlines()[0],txt.splitlines()[0])
        fields={k.strip().lower():v.strip() for k,v in
                (line.split(":",1) for line in txt.splitlines() if ":" in line)}
        require(int(fields["content-length"])==SIZE-pos and fields["etag"]==ETAG,
                "Unexpected archive version")
        if pos:
            require(fields["content-range"].startswith(f"bytes {pos}-"),"Partial offset")
        data=ct.create_string_buffer(1024**2)
        n=U()
        with part.open("ab") as fp:
            while True:
                call("WinHttpReadData",w.BOOL,[H,H,U,ct.POINTER(U)],req,data,len(data),ct.byref(n))
                if not n.value:
                    break
                fp.write(data.raw[:n.value])
        require(part.stat().st_size==SIZE,"Incomplete download")
    finally:
        for handle in reversed(handles):
            api.WinHttpCloseHandle(H(handle))


def main():
    cpu_only()
    DIR.mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(DIR).free>16*2**30,"Storage floor")
    if RECEIPT.exists():
        r=read(RECEIPT)
        require(sha(ARCHIVE)==r["archive_sha256"] and sha(MATRIX)==r["matrix_sha256"],"Matrix drift")
        print("Source already verified")
        return
    if not ARCHIVE.exists():
        part=ARCHIVE.with_suffix(".gz.part")
        for attempt in range(3):
            try:
                acquire(part)
                break
            except OSError as exc:
                print(now(),type(exc).__name__,str(exc),flush=True)
                if attempt==2:
                    raise
                time.sleep(2)
        require(part.stat().st_size==SIZE,"Archive size")
        part.rename(ARCHIVE)
    require(ARCHIVE.stat().st_size==SIZE,"Archive version")
    if not MATRIX.exists():
        tmp=MATRIX.with_suffix(".h5ad.part")
        with gzip.open(ARCHIVE,"rb") as a, tmp.open("wb") as b:
            while block:=a.read(2**20):
                require(b.tell()<2**30,"Unexpected decompressed size")
                b.write(block)
        tmp.rename(MATRIX)
    with MATRIX.open("rb") as fp:
        require(fp.read(8)==b"\x89HDF\r\n\x1a\n","HDF5 signature")
    data=dict(source="https://"+HOST+RESOURCE,etag=ETAG,archive_bytes=SIZE,time=now(),
              archive_sha256=sha(ARCHIVE),matrix_sha256=sha(MATRIX),matrix_bytes=MATRIX.stat().st_size,
              acquisition=sha(Path(__file__)),role="test_only",accession="GSE167135",sra="SRP307169")
    save_json(RECEIPT,data)
    print(data)


if __name__=="__main__":
    main()
