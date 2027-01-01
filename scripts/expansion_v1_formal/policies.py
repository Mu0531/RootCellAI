"""Policy generation from directed known-only OOF views. No outer predictions are accessed."""
from common import *
from storage_contract import *
from retention import read_bundle
from splits import job,roster,support,depth,plan
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp,softmax,xlogy
from fractions import Fraction
import importlib.util
import math

FOLDS=OUT/"folds"
POL=OUT/"policies"
POL_SEAL=OUT/"policies.lock.json"

def kernel(name):
    path=PUB/(name+".py")
    require(sha(path)==ANCHORS[path.name],"Locked implementation "+name)
    spec=importlib.util.spec_from_file_location("preregistered_"+name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

score_lock=kernel("score_lock")

def policy_path(key,m):
    return POL/(job(key)+"_"+m+".json")

def inner_key(i,j,t):
    return ("inner",min(i,j),max(i,j),t)

def temperature(z,y,starts):
    z=z.astype(np.float64,copy=False)
    truth=z[np.arange(len(z)),y]
    counts=np.diff(starts)
    def loss(T):
        scaled=z/T
        nll=logsumexp(scaled,axis=1)-truth/T
        return float((np.add.reduceat(nll,starts[:-1])/counts).mean())
    r=minimize_scalar(lambda a:loss(math.exp(a)),method="bounded",bounds=(math.log(.05),math.log(20.)),
                      options={"xatol":1.e-10})
    require(r.success and np.isfinite(r.fun),"Temperature fitting failed")
    return min([.05,1.,20.,math.exp(r.x)],key=lambda t:(loss(t),abs(math.log(t)),t))

def raw_scores(z,n,f,model):
    z=z.astype(np.float64,copy=False)
    if model=="lightgbm":
        neg=np.fromiter((score_lock.negative_max(row) for row in z.tolist()),dtype=np.float64,count=len(z))
    else:
        neg=-np.max(z,axis=1)
    pr=softmax(z,axis=1)
    return dict(max_logit=neg,energy=-logsumexp(z,axis=1),entropy=-np.sum(xlogy(pr,pr),axis=1),
                detected=-n,fraction=-f)

class Mass:
    def __init__(self,n):
        self.n=list(map(int,n))
        require(len(n)==8 and min(n)>0,"OOF parts")
        self.L=math.lcm(*self.n)
        self.total=self.L*8
        self.weight=[self.L//v for v in self.n]
        self.starts=np.cumsum([0]+self.n)
        self.group=np.repeat(np.arange(8,dtype=np.int8),self.n)

    def split(self,a):
        return {i:a[l:r].tolist() for i,(l,r) in enumerate(zip(self.starts,self.starts[1:]))}

    def coverage(self,ok):
        a=np.add.reduceat(ok.astype(np.int64),self.starts[:-1])
        return sum(int(v)*w for v,w in zip(a,self.weight))/self.total

    def limit(self,a,num=90,valid=None,nearest=False):
        # Stable order within a tie has no effect. For nearest coverage, complete ties
        # are compared in descending probability order, preferring the first on equal error.
        require(np.isfinite(a).all(),"Nonfinite OOF")
        if num==90 and valid is None and not nearest:
            return float(score_lock.inclusive_upper(self.split(a)))
        ids=np.arange(len(a)) if valid is None else np.flatnonzero(valid)
        require(len(ids)>0,"Empty gate")
        order=ids[np.argsort(a[ids],kind="stable")]
        v=a[order]
        groups=self.group[order].tolist()
        ends=np.flatnonzero(np.r_[v[:-1]!=v[1:],True])
        mass=0
        start=0
        best=None
        for end in ends:
            end=int(end)
            for idx in range(start,end+1):
                mass+=self.weight[groups[idx]]
            diff=100*mass-num*self.total
            value=float(v[end])
            if nearest and (best is None or abs(diff)<best[0]):
                best=(abs(diff),value)
            if diff>=0:
                return best[1] if nearest else value
            start=end+1
        require(nearest and best is not None,"Insufficient exact mass")
        return best[1]

def read_policy(key,m):
    p=policy_path(key,m)
    obj=load(p)
    check_policy(obj)
    require(obj["outer"]==ORDER[key[1]] and obj["held"]==key[3] and obj["model"]==m
            and obj["protocol_sha256"]==PROTO and p.stat().st_size<=POLICY_CAP,"Wrong policy")
    return obj

def collect(key,study,labels):
    _,i,_,t=key
    classes=np.array([v for v in range(6) if v!=t],np.int8)
    tr=np.flatnonzero((study!=i)&(labels!=t)).astype(np.int32)
    require(np.all(labels[study==i]==-1),"Outer tissue blackout")
    parts={m:{} for m in MODEL_FIELDS}
    views={}
    cols={m:[] for m in MODEL_FIELDS}
    dist={m:{d:[] for d in DIST[m]} for m in MODEL_FIELDS}
    ordinals,nd,fr=[],[],[]
    for j,s in enumerate(ORDER):
        if i==j:
            continue
        pair=inner_key(i,j,t)
        folder=FOLDS/job(pair)
        rec=load(folder/"commit.json")
        ids=np.flatnonzero((study==j)&(labels!=t)).astype(np.int32)
        require(rec["views"][s]==spec(ids) and len(ids)>0,"OOF known support")
        ordinals.append(ids)
        for m in MODEL_FIELDS:
            path=folder/(m+".npz")
            sig=sha(path)
            require(sig==rec["files"][path.name] and rec["identity_sha256"]==sha(IDENT),"OOF package changed")
            parts[m][s]=sig
            a=read_bundle(path,m,t)
            loc=int(np.searchsorted(a["query"],ids[0]))
            stop=loc+len(ids)
            require(np.array_equal(a["query"][loc:stop],ids) and np.array_equal(a["classes"],classes)
                    and np.array_equal(a["train"],tr[study[tr]!=j]),"Directed calibration leakage")
            if m=="mlp11":
                views[s]=dict(outer=ORDER[i],inner=s,held=t,known_n=len(ids),ordinals_sha256=array_sha(ids),
                              split=job(pair),start=loc,stop=stop)
                n,f=depth(ids,a["genes"])
                nd.append(n)
                fr.append(f)
                g=a["genes"]
            else:
                require(np.array_equal(a["genes"],g) and loc==views[s]["start"],"OOF transform")
            cols[m].append(a["logits"][loc:stop].copy())
            for d in dist[m]:
                dist[m][d].append(a[d][loc:stop].copy())
    ids=np.concatenate(ordinals)
    require(bitwise(tr,ids),"OOF coverage, order or leakage")
    y=np.searchsorted(classes,labels[ids])
    support_y=np.bincount(y,minlength=5).tolist()
    base=dict(outer=ORDER[i],held=t,classes=classes.tolist(),oof_index_views=views,training_roster_sha256=array_sha(tr),
              inner_study_n={s:v["known_n"] for s,v in views.items()},oof_ids_sha256=array_sha(ids),
              class_support=support_y,conformal_status="missing" if 0 in support_y else "supported",
              unknown_direction="higher",schema=SCHEMA,tie_rule=TIE,score=FORMULA,protocol_sha256=PROTO,manifest_sha256=MAN_SHA)
    mass=Mass(list(base["inner_study_n"].values()))
    n,f=np.concatenate(nd),np.concatenate(fr)
    for m in MODEL_FIELDS:
        logits=np.concatenate(cols[m])
        z=logits.astype(np.float64,copy=False)
        distances={d:np.concatenate(vals) for d,vals in dist[m].items()}
        d=distances["mlp_l2" if m=="mlp11" else "pca_raw"]
        T=temperature(z,y,mass.starts)
        pr=softmax(z/T,axis=1).max(axis=1)
        scores=raw_scores(z,n,f,m)
        limits={k:mass.limit(v) for k,v in scores.items()}
        acceptance={k:mass.coverage(v<=limits[k]) for k,v in scores.items()}
        probability_threshold=-mass.limit(-pr)
        gates={"0":dict(T=T,P=probability_threshold,D=None,coverage=mass.coverage(pr>=probability_threshold))}
        if m=="mlp11":
            gates["0"]["mahal_limit"]=mass.limit(distances["mahal_mlp"])
        for key_g,percent in (("5",95),("8",92)):
            D=mass.limit(d,percent)
            P=-mass.limit(-pr,valid=d<=D,nearest=True)
            gates[key_g]=dict(T=T,D=D,P=P,coverage=mass.coverage((d<=D)&(pr>=P)))
        p=dict(base,model=m,oof_parts=parts[m],oof_logits_sha256=array_sha(logits),oof_distance_sha256=array_sha(d),
               temperature=T,gates=gates,limits=limits,inner_acceptance=acceptance)
        p["policy_sha256"]=policy_hash(p)
        check_policy(p)
        yield m,p

def lock_all(binding,progress):
    if POL_SEAL.exists():
        return validate_policies(binding)
    for key in plan()[216:268]:
        study,labels=roster([key[1]])
        for m,p in collect(key,study,labels):
            path=policy_path(key,m)
            if not path.exists():
                sealed(path,p)
            require(read_policy(key,m)==p,"OOF calibration drift")
            progress()
    require(binding==sha(IDENT),"Identity")
    files=hashes(POL.glob("*.json"))
    require(len(files)==156,"Policy count")
    sealed(POL_SEAL,dict(identity=binding,files=files,count=156,created=now()))
    return validate_policies(binding)

def validate_policies(binding):
    r=load(POL_SEAL)
    require(r["identity"]==binding and r["count"]==len(r["files"])==156
            and r["files"]==hashes(POL.glob("*.json")),"Policy seal")
    for key in plan()[216:268]:
        for m in MODEL_FIELDS:
            p=read_policy(key,m)
            for s,v in p["oof_index_views"].items():
                k=inner_key(key[1],ORDER.index(s),key[3])
                rec=load(FOLDS/job(k)/"commit.json")
                require(v["split"]==job(k) and rec["files"][m+".npz"]==p["oof_parts"][s]
                        and v["ordinals_sha256"]==rec["views"][s]["sha256"]
                        and v["known_n"]==v["stop"]-v["start"]==rec["views"][s]["shape"][0]
                        and rec["identity_sha256"]==binding,"OOF signature")
    return sha(POL_SEAL)
