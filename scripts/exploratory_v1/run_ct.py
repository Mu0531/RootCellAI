"""CellTypist with an on-demand centered StandardScaler. Training and classifiers are the package's."""
import sys,os,time,gc,types,random,json,inspect
from pathlib import Path
def mark(*x):print(time.strftime("%Y-%m-%d %H:%M:%S"),*x,flush=True)
mark("startup")
import h5py,numpy as np,pandas as pd
from scipy.sparse import csr_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from numba import njit
from anndata import AnnData
from threadpoolctl import threadpool_limits
import celltypist as ct
from joblib import parallel_config
SEED=20261222
def init():
    np.random.seed(SEED)
    random.seed(SEED)
@njit(nogil=True)
def rows_dense(rows,ptr,j,x,base):
    result=np.empty((len(rows),len(base)),np.float32)
    for r in range(len(rows)):
        result[r,:]=base
        i=rows[r]
        for p in range(ptr[i],ptr[i+1]):
            result[r,j[p]]=x[p]
    return result

class Input:
    # Do not call CSR.toarray for all reference cells. Only the official sampled rows are materialized.
    def __init__(self,X):
        self.X=X
        self.shape=X.shape
        self.active=np.arange(X.shape[1])
    def sum(self,axis):
        assert axis==0
        count=np.zeros(self.shape[1],np.int64)
        for pos in range(0,self.X.nnz,2**21):
            count+=np.bincount(self.X.indices[pos:pos+2**21],minlength=self.shape[1])
        return count
    def __getitem__(self,ix):
        assert ix[0]==slice(None) and ix[1].dtype==bool
        self.active=np.flatnonzero(ix[1])
        return self

class Centered:
    def __init__(self,m,base):
        self.m=m
        self.shape=m.shape
        self.base=base
    def __gt__(self,v):
        assert v==10
        return "clipped"
    def __setitem__(self,key,val):
        assert key=="clipped" and val==10
    def __getitem__(self,key):
        if isinstance(key,tuple):
            assert key[0]==slice(None)
            idx=key[1]
            return Centered(self.m[:,idx],self.base[idx])
        return rows_dense(np.asarray(key),self.m.indptr,self.m.indices,self.m.data,self.base)

class BlockScaler(StandardScaler):
    def fit_transform(self,panel,*args,**kwargs):
        assert self.with_mean and self.with_std and not args and not kwargs
        X=panel.X
        keep=panel.active
        # Fit global means and population variances with the sparse statistics kernel.
        # Centering, float32 cast at each arithmetic step, and upper clipping follow dense StandardScaler.
        stat=StandardScaler(with_mean=False)
        for offset in range(0,X.shape[0],4096):
            stat.partial_fit(X[offset:offset+4096].astype(np.float64))
        self.n_features_in_=len(keep)
        self.n_samples_seen_=stat.n_samples_seen_
        self.mean_=stat.mean_[keep]
        self.scale_=stat.scale_[keep]
        self.var_=stat.var_[keep]
        mu=self.mean_.astype(np.float32)
        sd=self.scale_.astype(np.float32)
        remap=np.full(X.shape[1],-1,np.int32)
        remap[keep]=np.arange(len(keep))
        for lo in range(0,X.nnz,2**21):
            sl=slice(lo,lo+2**21)
            j=X.indices[sl]
            j[:]=remap[j]
            assert np.all(j>=0)
            v=X.data[sl]
            v-=mu[j]
            v/=sd[j]
            np.minimum(v,10,out=v)
        base=(-self.mean_).astype(np.float32)
        base/=sd
        np.minimum(base,10,out=base)
        m=csr_matrix((X.data,X.indices,X.indptr),shape=(X.shape[0],len(keep)),copy=False)
        return Centered(m,base)

def train(X,y,genes,threads):
    # Bind only the allocation adapter in a private namespace. Package files and the training bytecode stay intact.
    f=ct.train
    assert ct.__version__=="1.7.1" and f.__globals__["StandardScaler"] is StandardScaler
    func=types.FunctionType(f.__code__,{**f.__globals__,"StandardScaler":BlockScaler},f.__name__,f.__defaults__,f.__closure__)
    func.__kwdefaults__=f.__kwdefaults__
    init()
    with parallel_config(backend="threading"):
        return func(X=Input(X),labels=y,genes=genes,feature_selection=True,top_genes=300,
                    use_SGD=True,mini_batch=True,n_jobs=threads,random_state=SEED,check_expression=False)

def check_expr(X):
    assert X.has_sorted_indices and np.all(np.diff(X.indptr)>0)
    for lo in range(0,X.shape[0],1024):
        p=X.indptr[lo:lo+1025]
        x=X.data[p[0]:p[-1]].astype(np.float64)
        assert np.isfinite(x).all() and min(x.min(),0.)==0.
        assert np.max(np.abs(np.add.reduceat(np.expm1(x),p[:-1]-p[0])-1e4))<.1

def get(g,ncol,lo=0,hi=None):
    p=g["p"][lo:hi+1 if hi is not None else None]
    sl=slice(p[0],p[-1])
    x=g["x"].astype("f4")[sl]
    j=g["i"][sl]
    m=csr_matrix((x,j,p-p[0]),shape=(len(p)-1,ncol),copy=False)
    check_expr(m)
    return m

def datafr(result,ids,vote=False):
    dec=result.decision_matrix
    prob=result.probability_matrix
    labels=result.predicted_labels["majority_voting" if vote else "predicted_labels"].astype(str).to_numpy()
    assert np.array_equal(dec.index.to_numpy(),ids.astype(str)) and dec.columns.equals(prob.columns)
    idx=dec.columns.get_indexer(labels)
    assert (idx>=0).all()
    score=-dec.to_numpy()[np.arange(len(ids)),idx]
    reject=(prob.to_numpy()[np.arange(len(ids)),idx]<.5)
    if not vote:
        assert np.array_equal(-score,dec.to_numpy().max(axis=1))
        assert np.array_equal(reject,prob.to_numpy().max(axis=1)<.5)
    assert np.isfinite(score).all()
    return pd.DataFrame(dict(cell_ordinal=ids,assigned=labels,score=score,native_reject=reject.astype(int),
         secondary="",multi=((prob.to_numpy()>=.5).sum(axis=1)>=2).astype(int)))

def adata(X,names,ids):
    ad=AnnData(X)
    ad.var_names=names
    ad.obs_names=ids.astype(str)
    return ad

def selftest():
    init()
    z=np.random.uniform(0,5,(2060,635)).astype("f4")
    z[z<4.4]=0
    z[:,0]=0
    z[:,1]=1
    z=np.log1p(z*(10000/z.sum(axis=1,keepdims=True)))
    g=np.array([f"g{j}" for j in range(z.shape[1])])
    y=np.array(["a","b","c","d","e","f"])[np.arange(len(z))%6]
    m=csr_matrix(z)
    check_expr(m)
    # Synthetic engineering parity only, no project labels.
    init()
    comp=ct.train(X=m,labels=y,genes=g,feature_selection=True,top_genes=300,use_SGD=True,mini_batch=True,
                  n_jobs=1,random_state=SEED,check_expression=False)
    m2=train(m,y,g,1)
    assert np.array_equal(comp.features,m2.features)
    for a,b in ((comp.scaler.mean_,m2.scaler.mean_),(comp.scaler.scale_,m2.scaler.scale_),
                (comp.classifier.coef_,m2.classifier.coef_),(comp.classifier.intercept_,m2.classifier.intercept_)):
        mark("synthetic adapter max absolute difference",float(np.max(abs(a-b))))
        assert np.allclose(a,b,rtol=1e-6,atol=1e-6)
    q=adata(csr_matrix(z),g,np.arange(len(z)))
    datafr(ct.annotate(q,model=m2,mode="best match",majority_voting=False),np.arange(len(z)))
    mark("adapter PASS")

def bench():
    init()
    # Same 1000-row mini-batch, 6 classes, float32 and two representative widths.
    times={}
    for width in (30000,1500):
        xx=np.random.default_rng(SEED).standard_normal((1000,width),dtype=np.float32)
        y=np.arange(1000)%6
        for n in (1,3,6,8):
            clf=SGDClassifier(loss="log_loss",n_jobs=n,random_state=SEED)
            with parallel_config(backend="threading"):
                clf.partial_fit(xx,y,classes=np.arange(6))
                tt=[]
                for _ in range(9):
                    st=time.perf_counter()
                    clf.partial_fit(xx,y,classes=np.arange(6))
                    tt.append(time.perf_counter()-st)
                times.setdefault(n,[]).append(float(np.median(tt)))
    mark("SGD timings",times)
    (Path(__file__).resolve().parents[2]/"artifacts/exploratory_v1/logs/ct_bench.json").write_text(json.dumps(times))

def main(file,out,n,batch,vote):
    with h5py.File(file) as f,threadpool_limits(limits=1,user_api="blas"):
        assert f.attrs["scale"]=="log" and set(f["query"])=={"cell_ordinal","p","x","i"}
        names=f["genes"].asstr()[:]
        y=f["ref/label"].asstr()[:].astype(str)
        ids=f["query/cell_ordinal"][:]
        mark("load training")
        X=get(f["ref"],len(names))
        mark("train",n)
        model=train(X,y,names,n)
        del X
        gc.collect()
        mark("inductive")
        parts=[]
        for lo in range(0,len(ids),batch):
            sel=ids[lo:lo+batch]
            ad=adata(get(f["query"],len(names),lo,lo+len(sel)),names,sel)
            res=ct.annotate(ad,model=model,mode="best match",majority_voting=False)
            parts.append(datafr(res,sel))
            del ad,res
        pd.concat(parts,ignore_index=True).to_csv(out,index=False,float_format="%.17g")
        mark("inductive saved")
        if vote:
            gc.collect()
            with threadpool_limits(limits=n,user_api="blas"):
                ad=adata(get(f["query"],len(names)),names,ids)
                res=ct.annotate(ad,model=model,mode="best match",majority_voting=True)
                datafr(res,ids,True).to_csv(Path(out).with_suffix(".vote.csv"),index=False,float_format="%.17g")
                mark("majority saved")
if __name__=="__main__":
    if sys.argv[1]=="test":
        selftest();bench()
    else:main(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
