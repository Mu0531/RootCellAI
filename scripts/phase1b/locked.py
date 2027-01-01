"""Read-only application of calibration policies and complete CPU heads."""
from local import *
sys.path.insert(0,str(ROOT/'scripts/v121_baseline'))
sys.path.insert(1,str(ROOT/'scripts/diagnostics'))
import original_cpu as upstream
import representations as rep
env()
import numpy as np
from scoring import component_scores,probabilities
from scipy.special import softmax
from rootcellai.cohort import Cohort,split,SEED
from rootcellai.uncertainty.distance import kth_distance
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits,threadpool_info

POLICIES=V/'score/policies.json'
RULE=OUT/'labels/bulk/rule_lock.json'
RULE_SHA='b5a8f0d5f7567a0489530d8a6978baa6eeb34c0f89b800bfe6df23568135c045'
MAIN=ROOT/'artifacts/ood'
MODELS=('mlp11','mlp16','lightgbm','logreg')
VIEWS={'mlp11':'mlp_l2','mlp16':'mlp_l2','lightgbm':'pca_raw','logreg':'pca_raw'}
CORE={'mlp11':('msp_b','mlp_l2_gate8','mahal_mlp','mlp_l2'),'mlp16':('msp_b','mlp_l2_gate8','mahal_mlp','mlp_l2'),
      'logreg':('msp_b','max_logit'),'lightgbm':('msp_b','max_logit','energy','entropy')}
ROOT_ONLY={'mlp11':('msp_b','mlp_l2_gate5','mlp_l2_gate8','mahal_mlp','mlp_l2'),
           'lightgbm':('msp_b','max_logit','energy','entropy','pca_raw_gate5','pca_raw_gate8')}

def guard():
    must(sha(RULE)==RULE_SHA,'Precommitment changed')
    check(read(RULE)['sha256'])
    must(Path(sys.executable).resolve()==(ROOT/'.venv-fit/Scripts/python.exe').resolve(),'CPU environment')
    must(sha(POLICIES)==read(V/'verification.json')['sha256'][POLICIES.relative_to(ROOT).as_posix()],'Policy')
    threadpool_limits(limits=4,user_api='blas')
    return read(POLICIES)

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).view('uint8')).hexdigest()

def bundle(p,*keys):
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in (keys or z.files)}

def packet(p,data):
    p=writable(p)
    part=p.with_name(p.name+'.pending')
    with part.open('wb') as f:
        np.savez_compressed(f,**data)
    with np.load(part,allow_pickle=False) as f:
        must(set(f.files)==set(data),'Incomplete data packet')
        for k,v in data.items():
            a=f[k]
            must(np.array_equal(a,v) and a.dtype==v.dtype and
                 (a.dtype.kind not in 'fc' or np.isfinite(a).all()),'Packet validation: '+k)
    if p.exists():
        must(sha(part)==sha(p),'Output mismatch')
        part.unlink()
    else:part.rename(p)
    return sha(p)

def head11(d,n):
    upstream.N_CLASSES=n
    torch=upstream.configure_cuda(SEED)
    net=upstream.residual_mlp(torch,2000,upstream.CONFIG)
    state={k:torch.from_numpy(d[k]) for k in net.state_dict()}
    must(len(state)==11 and all(v.dtype==torch.float32 for v in state.values()),'11 tensors')
    net.load_state_dict(state,strict=True)
    return net.eval().requires_grad_(False)

def infer11(model,q):
    import torch
    must(not model.training and q.dtype==np.float32,'CPU inference')
    with torch.inference_mode():
        a=[]
        z=[]
        for b in torch.from_numpy(q).split(512):
            h=model.stem(b)
            act=model.head[:-1](model.main(h)+model.skip(h))
            a.append(act)
            z.append(model.head[-1](act))
        return torch.cat(z).numpy(),torch.cat(a).numpy()

def aux_head(m,d):
    if m=='logreg':
        from sklearn.linear_model import LogisticRegression
        clf=LogisticRegression()
        clf.coef_=d['coef']
        clf.intercept_=d['intercept']
        clf.classes_=d['classes']
        clf.n_features_in_=d['coef'].shape[1]
        return clf
    must(m=='lightgbm','Bad head')
    from lightgbm import Booster
    return Booster(model_str=d['booster'].tobytes().decode())

def aux_infer(m,clf,x):
    if m=='logreg':return clf.decision_function(x)
    return clf.predict(x,raw_score=True,num_threads=4)

def readouts(m,z,policy,fields,keys):
    view=VIEWS[m]
    locks=policy['locks'][view]
    msp=locks['0']
    p=probabilities(z,msp['T']).max(axis=1)
    comps=component_scores(dict(logits=z,**fields),msp['T'])
    out={}
    for key in keys:
        if key=='msp_b':
            v,accepted=1.-p,p>=msp['P']
        elif key.startswith(view+'_gate'):
            joint=locks[key[-1]]
            cap,limit=joint['D'],joint['P']
            d=fields[view]
            v=np.maximum((d-cap)/max(cap,1e-12),(limit-p)/max(1-limit,1e-12))
            accepted=(d<=cap)&(p>=limit)
        else:
            v=comps[key] if key in comps else fields[key]
            accepted=v<=policy['limits'][key]
        must(np.isfinite(v).all(),key)
        out[key]=(v,~accepted)
    return out

def old_packet(c,m,o,t,i=-1,extended=False):
    j=f's{o}-t{t}-'+('outer' if i<0 else 'inner'+str(i))
    tr,q=split(c.study,c.label,o,t,i)
    name='mlp' if m=='mlp16' else m
    path=V/'nested'/(j+'.npz') if m=='mlp11' else MAIN/(name+'-'+j+'.npz')
    a=bundle(path,'train','query','classes','logits')
    must(np.array_equal(tr,a['train']) and np.array_equal(q,a['query']) and
         np.array_equal(a['classes'],np.unique(c.label[tr])),'Frozen split')
    tags=[VIEWS[m]]
    if m.startswith('mlp'):tags+=['mahal_mlp']
    if extended:
        tags+=['detected','fraction','mahal_pca']
        if m.startswith('mlp'):tags+=['mlp_raw','pca_l2','pca_raw']
    other=path if m=='mlp11' else DIAG/'ood_cache'/(j+'.npz')
    side=bundle(other,'query',*tags)
    must(np.array_equal(q,side.pop('query')),'Cache row identity')
    return a,side
