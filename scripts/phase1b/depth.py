"""Paired integer downsampling of held-out roots, using frozen estimators only."""
from locked import *
import gc
from scipy.sparse import vstack
from rootcellai.cohort import verify

D=OUT/'depth'
TAGS=('p100','p050','p025','p010','ATML1p','TMMp')
RATES=(1.,.5,.25,.1,2628,450)
OLD_SHA=read(V/'verification.json')['sha256']
DIAG_SHA=read(DIAG/'report/verification.json')['sha256']
SEED_ROOT=20261228

def sample(c,q,o,genes):
    draws=[np.random.Generator(np.random.PCG64([SEED_ROOT,o,j])) for j in range(6)]
    notes=[hashlib.sha256() for _ in TAGS]
    parts=[[] for _ in TAGS]
    depth=np.zeros((6,len(q)),dtype='int64')
    detect=np.zeros_like(depth)
    expected=np.zeros_like(depth,dtype='float64')
    for idx,x in c.blocks(q):
        ptr=x.indptr
        v=x.data.astype('int32')
        must(np.array_equal(x.data,v) and (v>0).all() and int(x.shape[1])==32241,'Full counts')
        at=np.searchsorted(q,idx)
        for j,target in enumerate(RATES):
            p=target if j<4 else np.minimum(1.,target/c.total[idx])
            expected[j,at]=p*c.total[idx]
            prob=p if j<4 else np.repeat(p,np.diff(ptr))
            raw=v if j==0 else draws[j].binomial(v,prob).astype('int32')
            must(np.all(raw>=0) and np.all(raw<=v),'Not thinning')
            notes[j].update(raw.tobytes())
            depth[j,at]=np.add.reduceat(raw,ptr[:-1],dtype=np.int64)
            detect[j,at]=np.add.reduceat(raw>0,ptr[:-1],dtype=np.int64)
            sub=x.copy()
            sub.data=raw
            sub=sub[:,genes]
            sub.eliminate_zeros()
            parts[j].append(sub)
    must(np.array_equal(depth[0],c.total[q]) and np.array_equal(detect[0],c.size[q]),'Identity draw')
    for j in [4,5]:
        fixed=depth[0]<=RATES[j]
        must(np.array_equal(depth[0,fixed],depth[j,fixed]) and
             np.array_equal(detect[0,fixed],detect[j,fixed]),'Originally shallow cells changed')
    sparse=[]
    for j in range(6):
        sparse.append(vstack(parts[j],format='csr'))
        parts[j].clear()
    return sparse,depth,detect,expected,[h.hexdigest() for h in notes]

def take_matrix(block,columns,depth,mean,scale):
    x=block[:,columns].toarray().astype('float32')
    frac=x.sum(1,dtype=np.int64)/np.maximum(1,depth)
    x*=np.float32(10000)/np.maximum(1,depth)[:,None].astype('float32')
    np.log1p(x,out=x)
    x-=mean
    x/=scale
    np.clip(x,-10,10,out=x)
    must(np.isfinite(x).all() and (frac>=0).all() and (frac<=1).all(),'Projection')
    return x,frac

def jobname(o,t):return f's{o}-t{t}-outer'

def identity():
    return dict(code=hashes([CODE/f for f in ['local.py','locked.py','depth.py']]+[POLICIES,RULE,
           OUT/'DEPTH_PLAN_2026-12-28.md',ROOT/'src/rootcellai/cohort.py',ROOT/'src/rootcellai/uncertainty/distance.py',
           ROOT/'scripts/diagnostics/scoring.py',ROOT/'scripts/diagnostics/representations.py',
           ROOT/'scripts/v121_baseline/original_cpu.py']),rates=RATES,seed=SEED_ROOT,studies=STUDIES,
           input_seals={str(k.relative_to(ROOT)):v for k,v in INPUTS.items()},training=False)

def pathjob(o,t):
    return D/'folds'/(jobname(o,t)+'.npz')

def verify_job(o,t):
    dest=pathjob(o,t)
    receipt=dest.with_suffix('.json')
    if not receipt.exists():return False
    r=read(receipt)
    must(r['sha256']==sha(dest) and r['rule']==sha(D/'identity.json') and r['all_logits_exact'],dest)
    return True

def load_heads(c,o,t):
    j=jobname(o,t)
    fn=j+'.npz'
    sources=[V/'nested'/fn,V/'restore'/('lightgbm-'+fn),V/'restore'/('logreg-'+fn),DIAG/'ood_cache'/fn]
    for p in sources:
        manifest=OLD_SHA if p.is_relative_to(V) else DIAG_SHA
        must(sha(p)==manifest[p.relative_to(ROOT).as_posix()],p)
    mlp11=bundle(V/'nested'/fn)
    mlp16=bundle(MAIN/('mlp-'+fn))
    tr,q=split(c.study,c.label,o,t,-1)
    y=c.label[tr]
    for k in ('train','query','genes','mean','scale','classes'):
        must(np.array_equal(mlp11[k],mlp16[k]),k)
    must(np.array_equal(mlp11['query'],q) and np.array_equal(tr,mlp11['train']),'Train/query scope')
    ref11=mlp11['reference_embedding']
    networks={'mlp11':head11(mlp11,5),'mlp16':rep.load_mlp(mlp16)}
    train_x=rep.matrix(c,tr,mlp16)
    ref16=rep.embed(networks['mlp16'],train_x)
    del train_x
    refs={'mlp11':ref11,'mlp16':ref16}
    fixed={m:(normalize(ref),rep.mahal_params(ref,y)) for m,ref in refs.items()}
    for m in ('lightgbm','logreg'):
        head=bundle(V/'restore'/(m+'-'+fn))
        must(np.array_equal(head['classes'],np.unique(y)),'Head classes')
        networks[m]=aux_head(m,head)
    expected={m:old_packet(c,m,o,t,extended=True) for m in MODELS}
    return mlp11,networks,fixed,expected

def forward(networks,fixed,x):
    for m in MODELS:
        side={}
        if m in fixed:
            z,h=infer11(networks[m],x) if m=='mlp11' else rep.infer(networks[m],x)
            h0,params=fixed[m]
            side={'mlp_l2':kth_distance(h0,normalize(h),50),'mahal_mlp':rep.mahal_query(params,h)}
        else:
            z=aux_infer(m,networks[m],x)
        yield m,z,side

def run_fold(c,o,t,genes,sp,depth,detect,policies):
    start=time.monotonic()
    j=jobname(o,t)
    mlp,networks,fixed,expected=load_heads(c,o,t)
    q=mlp['query']
    known=c.label[q]!=t
    kq=q[known]
    col=np.searchsorted(genes,mlp['genes'])
    must(np.array_equal(genes[col],mlp['genes']) and len(col)==2000,j)
    data={'rows':kq,'genes':mlp['genes']}
    checks={}
    outputs={}
    for m in MODELS:
        for key in CORE[m]:
            outputs[m+'_'+key]=[]
    outputs.update(detected=[],fraction=[])
    for idx,tag in enumerate(TAGS):
        print(now(),j,tag,round(time.monotonic()-start,1),info(),flush=True)
        # The original full query is used for the identity check. Other rows are never evaluated as OOD.
        take=np.ones_like(known) if idx==0 else known
        keep=known if idx==0 else np.ones(len(kq),bool)
        x,frac=take_matrix(sp[idx][take],col,depth[idx,take],mlp['mean'],mlp['scale'])
        if not idx:
            must(np.array_equal(frac,mlp['fraction']) and np.array_equal(detect[idx],mlp['detected']),
                 'Depth or fraction drift')
            must(np.array_equal(x,rep.matrix(c,q,mlp)),'Frozen input mismatch')
        for m,z,side in forward(networks,fixed,x):
            if not idx:
                original,cache=expected[m]
                must(np.array_equal(z,original['logits']),('Original logits',m,float(abs(z-original['logits']).max())))
                checks[m+'_logits']=digest(z)
                for k,a in side.items():
                    delta=float(abs(a-cache[k]).max())
                    must(delta<1e-8,(m,k,delta))
                    checks[m+'_'+k+'_error']=delta
            policy=policies[f'{m}-s{o}-t{t}']
            keys=list(CORE[m])
            if m=='mlp11':
                side.update(detected=detect[idx,take],fraction=frac)
                keys.extend(['detected','fraction'])
            vals=readouts(m,z,policy,side,keys)
            if not idx:
                orig_vals=readouts(m,original['logits'],policy,cache,keys)
                for name in keys:
                    must(np.array_equal(vals[name][1],orig_vals[name][1]),('Deployment drift',m,j,name))
            for key,(score,rej) in vals.items():
                name=key if key in ('detected','fraction') else m+'_'+key
                outputs[name].append((score[keep],rej[keep]))
        margins()
        del x
    for key,ls in outputs.items():
        data[key]=np.stack([v for v,_ in ls])
        data[key+'_reject']=np.stack([r for _,r in ls])
    data['fraction_raw']=-data['fraction']
    must(len(outputs)==16 and all(v.shape==(6,len(kq)) for k,v in data.items() if k not in ('rows','genes')),j)
    pools=[(v['internal_api'],v['num_threads']) for v in threadpool_info()]
    must(all(n<=4 for _,n in pools),pools)
    dest=pathjob(o,t)
    h=packet(dest,data)
    rec=dict(sha256=h,n=len(kq),rule=sha(D/'identity.json'),all_logits_exact=True,
             checks=checks,elapsed_s=time.monotonic()-start,finished=now(),pools=pools)
    store(dest.with_suffix('.json'),rec)
    print(now(),'Verified',j,rec['n'],rec['elapsed_s'],flush=True)

def execute(limit=None):
    policies=guard()
    verify()
    c=Cohort()
    store(D/'identity.json',identity())
    done=sum(verify_job(o,t) for o in range(4) for t in range(6))
    for o in range(4):
        if all(verify_job(o,t) for t in range(6)):continue
        q=np.flatnonzero(c.study==o)
        genes=np.unique(np.concatenate([bundle(V/'nested'/(jobname(o,t)+'.npz'),'genes')['genes'] for t in range(6)]))
        print(now(),'Drawing',STUDIES[o],len(q),len(genes),flush=True)
        sp,depth,detect,expected,notes=sample(c,q,o,genes)
        dst=D/'studies'/(STUDIES[o]+'.npz')
        h=packet(dst,dict(rows=q,genes=genes,total=depth,detected=detect,expected=expected))
        store(dst.with_suffix('.json'),dict(n=len(q),sha256=h,raw_sha256=notes,union=len(genes),rule=sha(D/'identity.json')))
        for t in range(6):
            if verify_job(o,t):continue
            if (D/'STOP').exists():return
            margins(.8)
            store(D/'state.json',dict(status='running',time=now(),pid=os.getpid(),done=done,active=jobname(o,t)),True)
            run_fold(c,o,t,genes,sp,depth,detect,policies)
            gc.collect()
            done+=1
            if limit and done>=limit:
                store(D/'state.json',dict(status='pilot',time=now(),pid=os.getpid(),done=done,active=None),True)
                return
        del sp,depth,detect,expected
    must(done==24,'Incomplete')
    store(D/'state.json',dict(status='complete',time=now(),pid=os.getpid(),done=done,active=None),True)

if __name__=='__main__':
    with single('depth',1.5):
        execute(1 if '--pilot' in sys.argv else None)
