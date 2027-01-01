"""Reference-only labels. Store the transposed CSC for R as HDF5 vectors."""
from evaluator import *
from scipy.sparse import csr_matrix
from concurrent.futures import ThreadPoolExecutor
import h5py, argparse
from bootstrap import stamp_check
def split_for(key,cap):
    data=splits.Split(key)
    _,i,_,t=key
    tr=data.train
    y=data.classes[data.y]
    require(np.all(data.study[tr]!=i) and np.all(data.study[data.query]==i) and
        (t is None or np.all(y!=t)),"train-query leakage")
    path=E.FOLDS/splits.job(key)/"mlp11.npz"
    with np.load(path,allow_pickle=False) as f:
        require(np.array_equal(tr,f["train"]) and np.array_equal(data.query,f["query"]),"roster drift")
    if cap:
        require(cap in (500,1000,2000),"unplanned cap")
        keep=[]
        for j in range(9):
            for c in range(6):
                idx=np.flatnonzero((data.study[tr]==j)&(y==c))
                if len(idx)>cap:idx=np.random.default_rng([SEED,j,c]).choice(idx,cap,replace=False)
                keep.append(idx)
        chosen=np.sort(np.concatenate(keep))
        data.train=tr[chosen]
        data.y=data.y[chosen]
    require(np.all(data.study[data.train]!=i) and
            (t is None or np.all(data.classes[data.y]!=t)) and
            len(data.query)==int(splits.support()[i].sum()),"post-cap isolation")
    return data

def panel(i):
    m=E.load(E.MAN)
    miss=[]
    for study in ORDER:
        p=E.PRE/"counts"/(study+"_structural_missing.npy")
        require(sha(p)==m["sha256"][E.rel(p)],"panel signature")
        mask=np.load(p,allow_pickle=False)
        require(mask.dtype==bool and mask.shape==(32241,),"mask")
        miss.append(mask)
    leave=np.delete(np.stack(miss),i,axis=0)
    genes=np.flatnonzero(~miss[i]&~leave.all(axis=0))
    require(len(genes)==(30766 if i==5 else 32241),"panel")
    return genes
def identifier(data):
    return hashlib.sha256(data.train.astype("<i4",copy=False).tobytes()).hexdigest()

def write_input(key,cap,file,kind,threads=4,chunk=1024):
    stamp_check()
    require(file.resolve().is_relative_to(X) and kind in ("raw","log"),"file")
    data=split_for(key,cap)
    genes=panel(key[1])
    agi=ROOT/"configs/agi_features.csv"
    require(sha(agi)==E.load(E.MAN)["sha256"][E.rel(agi)],"gene id digest")
    names=np.array([v["h5ad_id"].encode("ascii") for v in table(agi)])[genes]
    require(len(np.unique(names))==len(names),"genes")
    a=E.arrays()
    def gather(rows):
        l,h=int(rows[0]),int(rows[-1]+1)
        # Gather only used rows from possibly non-contiguous study/category samples.
        if h-l>4*len(rows):
            from scipy.sparse import csr_matrix
            base=csr_matrix((a["data"],a["indices"],a["indptr"]),shape=(len(data.study),32241),copy=False)
            mat=base[rows]
        else:
            from scipy.sparse import csr_matrix
            p=a["indptr"][l:h+1]
            sl=slice(p[0],p[-1])
            mat=csr_matrix((a["data"][sl],a["indices"][sl],p-p[0]),shape=(h-l,32241),copy=False)
            if h-l!=len(rows):mat=mat[rows-l]
        if len(genes)<32241:mat=mat[:,genes]
        require(mat.has_sorted_indices and np.all(np.diff(mat.indptr)>0),"empty or unsorted")
        values=mat.data
        if kind=="log":
            denom=np.add.reduceat(values,mat.indptr[:-1],dtype=np.float64)
            values=np.log1p(values*np.repeat(10000./denom,np.diff(mat.indptr)))
            require(np.all(np.abs(np.add.reduceat(np.expm1(values),mat.indptr[:-1])-10000)<.1),"CP10K")
        return mat.indptr,mat.indices,values
    file.parent.mkdir(parents=True,exist_ok=True)
    with h5py.File(file,"w") as h,ThreadPoolExecutor(threads) as pool:
        h["genes"]=names
        h.attrs["scale"]=kind
        h.attrs["train_sha256"]=identifier(data)
        h.attrs["cap"]=cap
        for group,rows in (("ref",data.train),("query",data.query)):
            g=h.create_group(group)
            g["cell_ordinal"]=rows
            if group=="ref":g["label"]=np.array(TISSUES,dtype="S16")[data.classes[data.y]]
            n=int(np.sum(a["indptr"][rows+1]-a["indptr"][rows],dtype=np.int64))
            full=len(genes)==32241
            opts={} if full else dict(chunks=(262144,),maxshape=(None,))
            iv=g.create_dataset("i",(n,),dtype="i4",**opts)
            xv=g.create_dataset("x",(n,),dtype=("f8" if kind=="log" else "i4"),**opts)
            pos=0
            pp=np.zeros(len(rows)+1,np.int32)
            for j in range(0,len(rows),chunk*threads):
                pieces=[rows[k:k+chunk] for k in range(j,min(j+chunk*threads,len(rows)),chunk)]
                for p,idx,xv0 in pool.map(gather,pieces):
                    end=pos+len(idx)
                    iv[pos:end]=idx
                    xv[pos:end]=xv0
                    pp[j+1:j+len(p)]=p[1:]+pos
                    j+=len(p)-1
                    pos=end
            if not full:iv.resize((pos,));xv.resize((pos,))
            require(pos==len(iv)==len(xv) and np.all(np.diff(pp)>0),"size")
            g["p"]=pp
            print(now(),group,len(rows),pos,flush=True)
        require(set(h["query"])=={"cell_ordinal","p","i","x"} and set(h)=={"genes","ref","query"},"query fields")
    return dict(train=len(data.train),query=len(data.query),train_sha256=identifier(data),n_genes=len(genes))
if __name__=="__main__":
    _,name,cap,kind,output,*args=sys.argv
    print(now(),write_input(next(k for k in keys() if splits.job(k)==name),int(cap),Path(output),kind,*map(int,args)),flush=True)
