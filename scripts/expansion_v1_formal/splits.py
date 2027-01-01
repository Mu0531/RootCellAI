"""Fixed index views. Only labels on a training or authorized calibration side are decoded."""
from common import *
from cache import arrays, SIZE
from raw_counts import HEADER, WIDTH, BATCH, caps,selected,logged
from concurrent.futures import ThreadPoolExecutor
from scipy.sparse import csr_matrix
import numpy as np

def support():
    r=table(PUB/"support_k9.csv")
    require(tuple(v["study"] for v in r)==ORDER,"Study order")
    return np.array([[int(v[t]) for t in TISSUES] for v in r])

def plan():
    sup=support()
    outer=[("outer",i,None,t) for i in range(9) for t in range(6) if sup[i,t]>=50]
    inner=[("inner",i,j,t) for i in range(9) for j in range(i+1,9) for t in range(6)
           if max(sup[i,t],sup[j,t])>=50]
    closed=[("closed",i,None,None) for i in range(9)]
    require((len(inner),len(outer),len(closed),sum(int(sup[i,t]>=50)+int(sup[j,t]>=50) for _,i,j,t in inner))==(216,52,9,416),"Split count")
    return inner+outer+closed

def job(key):
    mode,i,j,t=key
    return mode+"_"+ORDER[i]+("_"+ORDER[j] if j is not None else "")+("_"+TISSUES[t] if t is not None else "")

def roster(exclude):
    m=validate_anchor()
    label=np.full(SIZE,-1,np.int8)
    study=np.empty(SIZE,np.int8)
    skip=set(exclude)
    with (ROOT/m["ordered_cells"]).open("rb") as f:
        require(next(f).strip()==HEADER,"Header")
        for idx,line in enumerate(f):
            front=line.split(b",",2)
            i=study[idx]=int(front[1])
            if i not in skip:
                label[idx]=TISSUES.index(line.split(b",",10)[9].decode("ascii"))
    require(idx+1==SIZE,"Rows")
    for i,v in enumerate(support()):
        part=label[study==i]
        require(len(part)==sum(v) and (np.all(part==-1) if i in skip else
                np.array_equal(np.bincount(part,minlength=6),v)),"Tissue support or blackout")
    return study,label

class Split:
    def __init__(self,key,blind=False):
        mode,i,j,t=key
        pair=mode=="inner"
        self.key=key
        self.classes=np.array([u for u in range(6) if u!=t],np.int8)
        excluded=[i,j] if pair else [i]
        study,label=roster(excluded if blind or not pair else [])
        self.study=study
        tr=~np.isin(study,excluded)
        if t is not None:
            tr &= label!=t
        self.train=np.flatnonzero(tr).astype(np.int32)
        self.y=np.searchsorted(self.classes,label[self.train]).astype(np.int64)
        require(np.array_equal(np.unique(label[self.train]),self.classes)
                and len(np.unique(study[self.train]))==9-len(excluded),"Train isolation")
        sup=support()
        self.views={}
        for u in sorted(excluded):
            if pair and not blind and sup[i+j-u,t]<50:
                continue
            mask=study==u
            if pair and not blind:
                mask &= label!=t
                require(mask.sum()==sup[u].sum()-sup[u,t],"Inner known support")
            self.views[ORDER[u]]=np.flatnonzero(mask).astype(np.int32)
        self.query=np.concatenate(list(self.views.values()))
        require(not tr[self.query].any() and (np.diff(self.query)>0).all(),"Disjoint query views")
        if blind:
            require(pair and {i,j}=={0,1} and t==1 and len(self.train)==202079 and
                    np.array_equal(self.query,np.arange(28381)) and np.all(label[self.query]==-1),"Blind scope")
        if not pair:
            require(np.all(label[self.query]==-1),"Outer labels accessed")

def blocks(rows,worker,n):
    # Release file mappings in bounded windows even on a 16 GiB host.
    with ThreadPoolExecutor(max_workers=n) as pool:
        for start in range(0,len(rows),BATCH*16):
            a=arrays()
            def run(j):
                ids=rows[j:j+BATCH]
                l,h=int(ids[0]),int(ids[-1])+1
                ptr=a["indptr"][l:h+1]
                sl=slice(ptr[0],ptr[-1])
                part=csr_matrix((a["data"][sl],a["indices"][sl],ptr-ptr[0]),shape=(h-l,WIDTH))
                if h-l!=len(ids):
                    part=part[ids-l]
                return worker(j,ids,part,a)
            yield from pool.map(run,range(start,min(start+BATCH*16,len(rows)),BATCH))
            del a

def variance(rows,n):
    def moments(j,ids,x,a):
        w=x.data.astype(np.float64)
        return np.bincount(x.indices,w,minlength=WIDTH),np.bincount(x.indices,w*w,minlength=WIDTH)
    total,sq=np.zeros((2,WIDTH))
    for first,second in blocks(rows,moments,n):
        total+=first
        sq+=second
    m=len(rows)
    mu,sd,cap=caps(total,sq,m)
    def clipped(j,ids,x,a):
        idx=x.data>cap[x.indices]
        return x.indices[idx], x.data[idx].astype(np.float64)
    for f,x in blocks(rows,clipped,n):
        if len(f):
            total+=np.bincount(f,cap[f]-x,minlength=WIDTH)
            sq+=np.bincount(f,cap[f]**2-x**2,minlength=WIDTH)
    return (m*mu**2+sq-2*total*mu)/((m-1)*sd**2)

def genes(data,n):
    batches=[]
    for idx in np.unique(data.study[data.train]):
        note("hvg",study=ORDER[idx])
        rows=data.train[data.study[data.train]==idx]
        batches.append(variance(rows,n))
    require(np.isfinite(batches).all(),"HVG")
    return selected(np.stack(batches))

import ctypes
def transform(rows,g,n):
    guard(len(rows)*8000+192*MIB)
    require(rows.dtype==g.dtype==np.int32 and rows.flags.c_contiguous and len(rows)>0
            and 0<=rows[0]<=rows[-1]<SIZE and (np.diff(rows)>0).all()
            and len(g)==2000 and 0<=g[0]<g[-1]<WIDTH and (np.diff(g)>0).all(),"CSR index domain")
    _gather=ctypes.CDLL(str(OUT/"native/csr_rows.dll")).gather
    _gather.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int32,ctypes.c_void_p]
    _gather.restype=None
    x=np.empty((len(rows),2000),dtype=np.float32)
    pos=np.full(WIDTH,-1,np.int32)
    pos[g]=np.arange(len(g),dtype=np.int32)
    with ThreadPoolExecutor(max_workers=n) as pool:
        for start in range(0,len(rows),BATCH*16):
            a=arrays()
            require(all(v.dtype==np.int32 and v.flags.c_contiguous for v in a.values()),"CSR storage")
            def gather(j):
                ids=rows[j:j+BATCH]
                block=x[j:j+len(ids)]
                _gather(a["indptr"].ctypes.data,a["indices"].ctypes.data,a["data"].ctypes.data,
                        ids.ctypes.data,pos.ctypes.data,len(ids),block.ctypes.data)
                block*=np.float32(10000)/a["agi_umi"][ids,None].astype(np.float32)
                np.log1p(block,out=block)
            list(pool.map(gather,range(start,min(start+BATCH*16,len(rows)),BATCH)))
            del a
    return x

def depth(rows,g):
    # Raw diagnostics only. Each OOF part uses its own training-selected HVGs.
    out=np.empty(len(rows),np.float64)
    def part(j,ids,x,a):
        out[j:j+len(ids)]=np.asarray(x[:,g].sum(axis=1)).ravel()/a["agi_umi"][ids]
    for _ in blocks(rows,part,load(ENV)["threads"]["preprocess"]):
        pass
    return arrays()["agi_n"][rows].astype(np.float64),out
