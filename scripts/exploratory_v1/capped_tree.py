"""Formal LightGBM workflow on exactly the capped training roster. Query labels stay masked."""
import os,sys,types
from inputs import *
import trees
from raw_counts import fit_scale,standardize
from threadpoolctl import threadpool_limits
from monitor import memory

def local(fn,**overrides):
    return types.FunctionType(fn.__code__,{**fn.__globals__,**overrides},fn.__name__,fn.__defaults__,fn.__closure__)
def available(need=0):
    require(memory()[1]*2**30>need,"insufficient commit")
def log_stage(*args,**kwargs):print(now(),args,kwargs,flush=True)
def run(key,output,n,cap):
    stamp_check()
    require(output.resolve().is_relative_to(X) and cap in (2000,1000,500),"cap & output")
    data=split_for(key,cap)
    print(now(),identifier(data),len(data.train),len(data.query),flush=True)
    # Formal algorithm bytecode. Local log sink and the exploratory monitor's memory policy.
    select=local(splits.genes,note=log_stage)
    transform=local(splits.transform,guard=available)
    fit=local(trees.fit_tree,dataset=local(trees.dataset,guard=available))
    pre=E.load(E.ENV)["threads"]["preprocess"]
    with threadpool_limits(limits=pre):
        g=select(data,pre)
        x=transform(data.train,g,pre)
        state=fit_scale(x,pre)
        standardize(x,state,pre)
        q=standardize(transform(data.query,g,pre),state,pre)
    print(now(),"tree",trees.params(n,len(data.classes)),flush=True)
    model=fit(x,data.y,n,len(data.classes))
    z=trees.tree_logits(model,q,n)
    pred=data.classes[z.argmax(axis=1)]
    score=policies.raw_scores(z,0,0,"lightgbm")["max_logit"] if key[3] is not None else -np.max(z,axis=1)
    require(np.isfinite(score).all() and len(z)==len(data.query),"score")
    with output.open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["cell_ordinal","assigned","score","native_reject","secondary","multi"])
        for ordinal,label,val in zip(data.query,pred,score):w.writerow([ordinal,TISSUES[label],format(val,".17g"),0,"",""])
    print(now(),"saved",flush=True)
if __name__=="__main__":
    _,name,out,n,cap=sys.argv
    run(next(k for k in keys() if splits.job(k)==name),Path(out),int(n),int(cap))
