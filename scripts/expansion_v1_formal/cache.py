"""Label-free canonical CSR generation and verification, exclusively from signed raw/X."""
from common import *
from raw_counts import WIDTH,HEADER,project,canonical,check_rows
import gzip
import h5py
import numpy as np
from scipy.sparse import csr_matrix
from concurrent.futures import ThreadPoolExecutor

SIZE=261139
KEYS=("indptr","indices","data","agi_n","agi_umi")

class Source:
    def __init__(self,tmp):
        m=validate_anchor()
        self.tmp=tmp
        self.n,self.total,self.source,self.study=np.empty((4,SIZE),np.int32)
        self.profiles=np.empty(SIZE,"S64")
        prev=(-1,b"",b"")
        with (ROOT/m["ordered_cells"]).open("rb") as f:
            require(next(f).strip()==HEADER,"Roster header")
            for pos,line in enumerate(f):
                key,src,t,n,umi,profile=project(line,pos,ORDER)
                require(t==-1 and key>prev and n<=WIDTH and umi<2**31 and pos<SIZE,"Ordinal, tissue or integer")
                self.n[pos],self.total[pos],self.source[pos],self.study[pos]=n,umi,src,key[0]
                self.profiles[pos]=profile
                prev=key
        require(pos+1==SIZE and int(self.n.sum())<2**31,"Invalid CSR size")
        self.reads=[]
        self.audit={}
        g=ROOT/"configs/agi_features.csv"
        require(sha(g)==m["sha256"][rel(g)],"AGI signature")
        self.map={r["h5ad_id"]:int(r["agi_col0"]) for r in table(g)}
        require(len(self.map)==WIDTH and list(self.map.values())==list(range(WIDTH)),"Gene ordering")
        for i,s in enumerate(ORDER):
            p=PRE/"counts"/(s+".json")
            require(sha(p)==m["sha256"][rel(p)],"Source audit")
            self.audit[s]=load(p)
            ids=self.source[self.study==i]
            require(len(ids)==len(np.unique(ids)) and ids.min()>=0 and ids.max()<self.audit[s]["n"],"Source mapping")

    @contextlib.contextmanager
    def source_file(self, s, purpose):
        """Only an exact temporary H5AD byte stream may be materialized, one at a time."""
        a = self.audit[s]["archive"]
        original = ROOT / a["source"]
        require(sha(original) == a["sha256"], "Archive changed")
        temporary = original.suffix == ".gz"
        path = original
        if temporary:
            path = writable(self.tmp / (s + ".h5ad"))
            require(not path.exists(), "Temporary file already present")
            guard(ram=72*MIB, disk=a["size"]+128*MIB)
        try:
            if temporary:
                h = hashlib.sha256()
                with gzip.open(original, "rb") as src, path.open("xb") as dst:
                    while block := src.read(4*MIB):
                        guard(disk=len(block)+64*MIB)
                        h.update(block)
                        dst.write(block)
                require(h.hexdigest() == a["h5ad_sha256"], "H5AD changed")
            else:
                require(a["h5ad_sha256"] == a["sha256"], "Raw input binding")
            require(path.stat().st_size == a["size"], "Archive size")
            with h5py.File(path, "r", rdcc_nbytes=24*MIB) as f:
                x = f["raw/X"]
                names = f["raw/var/_index"].asstr()[:]
                mapping = np.array([self.map.get(v, -1) for v in names], dtype=np.int32)
                require(len(np.unique(mapping[mapping >= 0])) == self.audit[s]["matched_distinct_agi"]
                        and x.attrs["encoding-type"] == "csr_matrix"
                        and tuple(x.attrs["shape"]) == (self.audit[s]["n"], len(names)), "CSR schema")
                ptr = x["indptr"][:].astype(np.int64)
                require(ptr[0] == 0 and np.all(np.diff(ptr) > 0) and ptr[-1] == len(x["data"])
                        == len(x["indices"]), "CSR pointer")
                yield x, ptr, mapping
            self.reads.append(dict(study=s, purpose=purpose, source_sha256=a["sha256"],
                                   h5ad_sha256=a["h5ad_sha256"], uncompressed_bytes=a["size"]))
        finally:
            if temporary and path.exists() and path.parent == self.tmp and path.name == s + ".h5ad":
                path.unlink()


    def build(self,folder,mon):
        nnz=int(self.n.sum())
        guard(disk=nnz*8+128*MIB)
        ptr=np.zeros(SIZE+1,np.int32)
        np.cumsum(self.n,out=ptr[1:])
        for k,a in zip(("indptr","agi_n","agi_umi"),(ptr,self.n,self.total)):
            np.save(folder/(k+".npy"),a,allow_pickle=False)
        ix,values=(np.lib.format.open_memmap(folder/(k+".npy"),mode="w+",dtype=np.int32,
                            shape=(nnz,)) for k in ("indices","data"))
        for i,s in enumerate(ORDER):
            with mon.step("cache_"+s), self.source_file(s,"cache") as (raw,rptr,agi):
                ids=np.flatnonzero(self.study==i)
                ids=ids[np.argsort(self.source[ids])]
                if i==5:
                    miss=np.load(ROOT/load(MAN)["structural_missing_mask"],allow_pickle=False)
                    require(miss.sum()==1475 and np.array_equal(miss,~np.isin(np.arange(WIDTH),agi)),"Shulse axis")
                rows=self.source[ids]
                d,j=raw["data"],raw["indices"]
                start=0
                while start<len(rows):
                    lo=int(rows[start])
                    stop=int(np.searchsorted(rows,lo+1024))
                    hi=int(rows[stop-1])+1
                    span=slice(rptr[lo],rptr[hi])
                    x=canonical(d[span],j[span],(rptr[lo:hi+1]-rptr[lo]).astype(np.int32),rows[start:stop]-lo,agi)
                    dest=ids[start:stop]
                    require(np.array_equal(np.diff(x.indptr),self.n[dest]),"Row size")
                    for idx,l,r in zip(dest,x.indptr,x.indptr[1:]):
                        p=slice(ptr[idx],ptr[idx+1])
                        ix[p],values[p]=x.indices[l:r],x.data[l:r]
                    start=stop
                ix.flush()
                values.flush()
        del ix,values
        with mon.step("verify_all_cache_rows"):
            a=arrays(folder)
            require(np.array_equal(a["indptr"],ptr) and np.array_equal(a["agi_n"],self.n)
                    and np.array_equal(a["agi_umi"],self.total),"Persisted totals")
            verified=0
            for start in range(0,SIZE,1024):
                end=min(start+1024,SIZE)
                sl=slice(ptr[start],ptr[end])
                x=csr_matrix((a["data"][sl],a["indices"][sl],ptr[start:end+1]-ptr[start]),shape=(end-start,WIDTH))
                require(x.has_canonical_format and x.data.min()>0 and x.indices.min()>=0 and x.indices.max()<WIDTH,"CSR")
                check_rows(x,self,np.arange(start,end))
                verified+=end-start
            require(verified==SIZE,"Missing row")
            del x,a
        return dict(shape=[SIZE,WIDTH],dtype="int32",nnz=nnz,verified_rows=verified,coverage=1.,
            row_fields=["agi_n","agi_umi","profile_sha256"],canonical=True,labels_or_obs_stored=False,
            source_files=self.reads,roster_sha256=ROW_SHA,manifest_sha256=MAN_SHA,
            environment_sha256=sha(ENV),cache_source=sha(__file__))

def arrays(folder=CACHE):
    return {k:np.load(folder/(k+".npy"),mmap_mode="r",allow_pickle=False) for k in KEYS}

def verify_cache():
    import stat
    r=load(CACHE_R)
    old=load(PREVIOUS/"identity.json")
    require(old["inputs"][rel(CACHE_R)]==sha(CACHE_R)
            and old["inputs"][rel(ENV)]==sha(PREVIOUS/"environment_host.json")
            and old["sources"][rel(Path(__file__))]==sha(PREVIOUS/"scripts/cache.py"),"Original cache binding")
    require(r["verified_rows"]==SIZE and r["shape"]==[SIZE,WIDTH] and not r["labels_or_obs_stored"]
            and r["environment_sha256"]==sha(PREVIOUS/"environment_host.json") and r["roster_sha256"]==ROW_SHA
            and r["cache_source"]==sha(PREVIOUS/"scripts/cache.py")
            and len(r["source_files"])==9,"Cache attestation")
    files=[CACHE/(k+".npy") for k in KEYS]
    require(set(CACHE.iterdir())==set(files) and set(r["files"])==set(map(rel,files)),"Cache inventory")
    def check_one(p):
        require(not p.stat().st_mode & stat.S_IWRITE and sha(p)==r["files"][rel(p)],"Read-only cache integrity "+p.name)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(check_one,files))
    return r

def main():
    execution()
    with exclusive():
        r=verify_cache()
        sealed(REUSE,dict(original_receipt=sha(CACHE_R),creator_environment=r["environment_sha256"],
                 creator_identity=sha(PREVIOUS/"identity.json"),cache_implementation=r["cache_source"],
                 current_environment=sha(ENV),verified_rows=SIZE,files=r["files"],reused=True,rebuilt=False))
if __name__=="__main__":
    main()
