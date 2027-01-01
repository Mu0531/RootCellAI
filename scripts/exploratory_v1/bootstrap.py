"""Paired, true-class stratified query bootstrap. No fitting and no writes to formal artifacts."""
import concurrent.futures as cf
import zipfile
from evaluator import *

def stamp_check():
    checked()
    sig=load(X/"timestamp.json")
    z=X/"analysis_plan.zip"
    require(sig["chain_verified"] and sig["bundle_sha256"]==sha(z) and sig["tsr_sha256"]==sha(z.with_suffix(".tsr")),"RFC3161")
    with zipfile.ZipFile(z) as a:
        for p in (X/"ANALYSIS_PLAN.md",HERE/"evaluator.py",X/"control.json"):
            require(a.read(p.name)==p.read_bytes(),"plan drift")
def samples(y,seed,b):
    gen=np.random.default_rng(seed)
    groups=[np.flatnonzero(y==k) for k in range(6)]
    w=np.empty((b,len(y)),np.int32)
    for row in w:
        for ids in groups:
            n=len(ids)
            if n:row[ids]=np.bincount(gen.integers(n,size=n),minlength=n)
    return w

class Block:
    """Count high-tail rejections. The first known rank strictly beyond 10% in
    descending order is the last accepted block. This includes all higher
    unknown-only blocks even when the known target is exactly an integer."""
    def __init__(self,y,pred,score,accept,t):
        self.data=score,accept,y,pred,t
        k=y!=t
        self.nk=int(k.sum())
        self.ne=int(((y==2)&k).sum())
        self.nu=len(y)-self.nk
        self.deploy=np.flatnonzero(k&~accept)
        order=np.argsort(-score,kind="stable")
        self.sorted=[]
        for mask in (k,~k,k&(pred!=y),k&(y==2)):
            idx=order[mask[order]]
            self.sorted.append((idx,-score[idx]))
    def weighted(self,w):
        m=len(w)
        rows=np.arange(m)
        idx,z=self.sorted[0]
        limit=min(len(idx),self.nk//8+128)
        while True:
            cc=np.cumsum(w[:,idx[:limit]],axis=1,dtype=np.int32)
            reached=cc>self.nk//10
            if reached[:,-1].all():break
            require(limit<len(idx),"stratum drift")
            limit=len(idx)
        cutoff=z[np.argmax(reached,axis=1)]
        def tail(key):
            idx,z=self.sorted[key]
            l=np.searchsorted(z,cutoff,side="left")
            h=np.searchsorted(z,cutoff,side="right")
            hmax=int(h.max())
            c=cc if key==0 and hmax<=limit else np.cumsum(w[:,idx[:hmax]],axis=1,dtype=np.int32)
            if not hmax:return np.zeros(m,np.int64),np.zeros(m,np.int64)
            low=np.where(l==0,0,c[rows,l-1]).astype(np.int64)
            return low,np.where(h==0,0,c[rows,h-1]).astype(np.int64)-low
        before,tie=tail(0)
        num=self.nk-10*before
        den=10*tie
        require(np.all((0<=num)&(num<den)),"boundary multiplicity")
        def rejected(key):
            a,b=tail(key)
            return a*den+b*num
        unknown,wrong,endo=map(rejected,(1,2,3))
        err=w[:,self.sorted[2][0]].sum(axis=1)
        reject=w[:,self.deploy].sum(axis=1)
        return [(unknown,self.nu*den),((err*den-wrong)*10,9*self.nk*den),
                (abs(self.ne*den-10*endo),10*self.ne*den),(abs(self.nk-10*reject),np.full(m,10*self.nk))]
    def explicit(self,w):
        score,accept,y,pred,t=self.data
        ids=np.repeat(np.arange(len(y)),w)
        _,m=E.operating(score[ids],accept[ids],y[ids],pred[ids],t)
        return [m["matched"][k] for k in ("unknown_reject","risk","gap")]+[m["deployed"]["abs_miss"]]

def build():
    study,truth=splits.roster([])
    blocks={}
    binding=sha(E.IDENT)
    for key in keys():
        _,i,_,t=key
        if t is None:continue
        s=ORDER[i]
        for model in ("mlp11","lightgbm"):
            a=E.packet(key,model,study,truth,binding)
            y=truth[a["query"]]
            pred=a["classes"][a["logits"].argmax(axis=1)]
            require(np.array_equal(a["query"],np.flatnonzero(study==i)),"pairing")
            for method,z,ok in E.scores(model,a,E.read_policy(key,model),0,0):
                if method in (A,B,C,H):
                    blocks[s,TISSUES[t],method]=Block(y,pred,z,ok,t)
    require(len(blocks)==112,"model count")
    return blocks,{s:truth[study==ORDER.index(s)] for s in NEW}

def endpoints(v,studies):
    eligible=D.rotations(studies)
    def avg(xs):
        a=list(xs)
        return sum(a)/len(a)
    def study_mean(fn):
        return avg(avg(fn(s,t) for t in eligible[s]) for s in studies)
    def diff(s,t,j,m1=C,m0=A):
        return v[s,t,m1][j]-v[s,t,m0][j]
    gain=study_mean(lambda s,t:diff(s,t,0))
    risk=study_mean(lambda s,t:diff(s,t,1))
    gap=avg(avg(diff(s,t,2) for s in studies if t in eligible[s])
            for t in TISSUES if t!=D.ENDO and any(t in ts for ts in eligible.values()))
    mad=study_mean(lambda s,t:v[s,t,C][3])
    pairs=[study_mean(lambda s,t:diff(s,t,0,m1,m0)) for m1,m0 in PAIRS]
    return [100*x for x in (gain,risk,gap,mad,*pairs)]

def tests(blocks,ys,pool):
    seq=np.random.SeedSequence([SEED,1001]).spawn(5)
    draws={s:np.vstack([np.ones(len(y),np.int32),samples(y,seed,3)]) for (s,y),seed in zip(ys.items(),seq)}
    def check(key):
        block=blocks[key]
        w=draws[key[0]]
        values=block.weighted(w)
        records=[]
        for i,row in enumerate(w):
            exact=[F(int(a[i]),int(b[i])) if b[i] else None for a,b in values]
            exp=block.explicit(row)
            require(exact==exp,f"replication {key} draw {i}: {exact} != {exp}")
            records.append((exact,exp))
        return key,records
    checks=dict(pool.map(check,blocks))
    tests=[]
    for b in range(4):
        v={k:r[b][0] for k,r in checks.items()}
        pts=endpoints(v,NEW)
        require(pts==endpoints({k:r[b][1] for k,r in checks.items()},NEW),"aggregate mismatch")
        if b==0:
            require(list(map(float,pts))==list(checked()["points_pp"].values()),"point mismatch")
            point=v
        tests.append(dict(draw=b,test="all_one" if b==0 else "explicit_repeat",
                         model_rotations=len(blocks),metrics_checked=4*len(blocks),aggregate_checked=8,
                         exact_fraction_equality=True))
    summary("bootstrap_tests.csv",tests)
    put(X/"bootstrap_tests.json",dict(passed=True,at=now(),tests=tests))
    return point

def main():
    stamp_check()
    blocks,ys=build()
    print(now(),"scores ready",flush=True)
    with cf.ThreadPoolExecutor(10) as pool:
        point=tests(blocks,ys,pool)
        print(now(),"exact tests pass",flush=True)
        sets=[("S_new","",NEW)]+[("study",s,(s,)) for s in NEW]+[("omit",s,tuple(q for q in NEW if q!=s)) for s in NEW]
        summary("study_and_leave_one_out.csv",[dict(view=view,study=s,n_studies=len(group),**dict(zip(NAMES,endpoints(point,group)))) for view,s,group in sets])
        rng={s:np.random.default_rng(seed) for s,seed in zip(NEW,np.random.SeedSequence(SEED).spawn(5))}
        out=[]
        for start in range(0,2000,32):
            b=min(2000-start,32)
            weights={s:samples(ys[s],rng[s],b) for s in NEW}
            def calc(k):
                return k,[a/d if d[0] else None for a,d in blocks[k].weighted(weights[k[0]])]
            out.append(np.array(endpoints(dict(pool.map(calc,blocks)),NEW)).T)
            print(now(),start+b,flush=True)
    arr=np.concatenate(out)
    require(arr.shape==(2000,8) and np.isfinite(arr).all() and
            max(abs(arr[:,0]-arr[:,4]-arr[:,5]).max(),abs(arr[:,0]-arr[:,6]-arr[:,7]).max())<1e-12,"paired identities")
    lo,hi=np.percentile(arr,[2.5,97.5],axis=0,method="linear")
    summary("bootstrap_intervals.csv",[dict(endpoint=k,point_pp=pt,lower95_pp=l,upper95_pp=h,
          B=2000,seed=SEED,condition="fixed_models_locked_deployment_query_cells_only")
          for k,pt,l,h in zip(NAMES,endpoints(point,NEW),lo,hi)])
    put(X/"bootstrap_draws.csv",R.csv_bytes([dict(draw=i+1,**dict(zip(NAMES,v))) for i,v in enumerate(arr)]))
    put(X/"bootstrap_done.json",dict(at=now(),draws_sha256=sha(X/"bootstrap_draws.csv"),seed=SEED,tests=sha(X/"bootstrap_tests.json")))
    print(now(),"bootstrap PASS",flush=True)
if __name__=="__main__":main()
