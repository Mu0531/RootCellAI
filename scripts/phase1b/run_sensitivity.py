"""Serial label sensitivity fits. Input is restricted to the four archived root studies."""
from locked import *
from rootcellai.cohort import verify,STUDIES as ORIGINAL_STUDIES,LABELS as ORIGINAL_LABELS
from sklearn.decomposition import PCA
import pandas as pd
import gc
import traceback

T=OUT/'sensitivity'
BULK=OUT/'labels/bulk'
HEADS=('mlp11','lightgbm')
ID=T/'identity.json'
STATE=T/'state.json'
ACTIVE=T/'STOP'
HYPER=dict(objective='multiclass',n_estimators=200,learning_rate=.05,num_leaves=31,
           min_child_samples=20,feature_fraction=.8,deterministic=True,force_col_wise=True,
           device_type='cpu',n_jobs=4,verbosity=-1,random_state=SEED)

def jobs():
    for o in range(4):
        yield ('out'+str(o),o,None,-1)
    for o in range(4):
        for t in range(6):
            for i in [v for v in range(4) if v!=o]+[-1]:
                yield (f's{o}-t{t}-'+('outer' if i<0 else 'inner'+str(i)),o,t,i)

def cohort():
    must(STUDIES==ORIGINAL_STUDIES and ORIGINAL_LABELS==CLASSES and len(STUDIES)==4,'Four-study scope')
    z=read(BULK/'eligibility.json')
    must(z['complete'] and z['rule']==RULE_SHA and z['closed']==52384 and z['min_support']>=50,'Label screen')
    check(z['sha256'])
    c=Cohort()
    x=pd.read_csv(OLD/'closed.csv')
    y=pd.read_csv(BULK/'cells.csv',keep_default_na=False)
    y=y[y.population=='closed'].set_index('stable_id')
    must(y.index.is_unique,'Duplicate bulk identifier')
    must(len(x)==len(y)==52384 and set(x.stable_id)==set(y.index),'Population')
    y=y.loc[x.stable_id]
    must(np.array_equal(y.study,x.study) and np.array_equal(y.scPlantDB,x.canonical_label)
         and np.array_equal(np.array(STUDIES)[c.study],x.study) and y.bulk.isin(CLASSES).all(),
         'Exact sample identity')
    c.label=np.asarray([CLASSES.index(k) for k in y.bulk],dtype=np.int64)
    counts=np.bincount(c.study*6+c.label,minlength=24).reshape(4,6)
    must(counts.min()==z['min_support'] and counts.sum()==52384,'Support')
    return c

def indices(c,o,t,i):
    if t is None:
        must(i==-1,'Closed outer only')
        tr,q=np.flatnonzero(c.study!=o),np.flatnonzero(c.study==o)
    else:tr,q=split(c.study,c.label,o,t,i)
    must(len(np.unique(c.study[tr]))==(3 if i<0 else 2) and
         np.all(c.study[q]==(o if i<0 else i)) and not np.any(c.study[tr]==o)
         and not np.intersect1d(c.study[tr],c.study[q]).size,'Leakage')
    if t is not None:must(t not in c.label[tr] and (i==-1 or t not in c.label[q]),'Tissue leak')
    return tr,q

def register(c):
    sources=[CODE/p for p in ('run_sensitivity.py','train_bulk.py','locked.py','local.py')]+[
        OLD/'closed.csv',BULK/'cells.csv',BULK/'rule_lock.json',BULK/'eligibility.json',
        ROOT/'src/rootcellai/cohort.py',ROOT/'src/rootcellai/models.py',ROOT/'src/rootcellai/controls.py',
        ROOT/'src/rootcellai/uncertainty/distance.py',ROOT/'scripts/v121_baseline/original_cpu.py',
        ROOT/'scripts/diagnostics/representations.py',ROOT/'configs/core-cpu.txt',ROOT/'configs/agi_exports.csv',
        OUT/'DEPTH_PLAN_2026-12-28.md',OUT/'LABEL_PLAN_2026-12-28.md']
    plan=[]
    for name,o,t,i in jobs():
        tr,q=indices(c,o,t,i)
        plan.append(dict(name=name,s=o,t=t,i=i,train=digest(tr),query=digest(q),ntrain=len(tr),nquery=len(q)))
    must(len(plan)==100 and len(set(j['name'] for j in plan))==100,'Job list')
    store(ID,dict(studies=STUDIES,classes=CLASSES,heads=HEADS,seed=SEED,device='cpu',workers=1,
                  labels=digest(c.label),code=hashes(sources),folds=plan,tree=HYPER,mlp=upstream.CONFIG,
                  protocol=PROTOCOL,expanded=False,partition='same closed 52384, full bulk relabeling'))

def location(m,name):return T/'heads'/m/(name+'.npz')

def completed(m,name):
    p=location(m,name)
    rec=p.with_suffix('.json')
    if not rec.exists():
        must(not p.exists(),'Unreceipted file, inspect before resuming: '+str(p))
        return False
    v=read(rec)
    must(v['identity']==sha(ID) and v['sha256']==sha(p) and v['reloaded'] and v['model']==m and
         v['fold']==name and v['seed']==SEED,'Checkpoint drift')
    return True

def progress(n,job,status='running',**kw):
    store(STATE,dict(pid=os.getpid(),time=now(),done=n,total=200,status=status,active=job,
                     identity=sha(ID),**kw),True)

def train_head(m,classes,x,y,q,closed):
    k=len(classes)
    must(k==(6 if closed else 5) and np.array_equal(np.unique(y),np.arange(k)),'Class support')
    extras={}
    if m=='mlp11':
        upstream.N_CLASSES=k
        net,weights,meta=upstream.fit_mlp(x,y,SEED,upstream.CONFIG)
        must(len(weights)==11 and meta['parameters']==(579462 if closed else 579333)
             and len(meta['train_loss'])==30 and all(p.device.type=='cpu' for p in net.parameters()),'MLP graph')
        extras.update(**weights,loss=np.asarray(meta['train_loss']))
        z,h=infer11(net,q)
        replay=head11(extras,k)
        z2,h2=infer11(replay,q)
        must(np.array_equal(z,z2) and np.array_equal(h,h2),'Reloaded MLP mismatch')
        if not closed:
            import torch
            with torch.inference_mode():
                acts=[]
                for chunk in torch.from_numpy(x).split(512):
                    stem=net.stem(chunk)
                    acts.append(net.head[:-1](net.main(stem)+net.skip(stem)))
                a=torch.cat(acts).numpy()
            mu,prec=rep.mahal_params(a,classes[y])
            extras.update(mlp_l2=kth_distance(normalize(a),normalize(h),50),mahal_center=mu,
                          mahal_precision=prec,mahal_mlp=rep.mahal_query((mu,prec),h),
                          reference_embedding=a,embedding=h)
    elif m=='lightgbm':
        from lightgbm import LGBMClassifier
        net=LGBMClassifier(num_class=k,**HYPER)
        net.fit(x,y)
        must(net.booster_.num_trees()==k*200 and net.n_features_in_==2000,'LightGBM architecture')
        z=net.booster_.predict(q,raw_score=True,num_threads=4)
        extras['booster']=np.frombuffer(net.booster_.model_to_string().encode(),dtype=np.uint8)
        z2=aux_infer(m,aux_head(m,extras),q)
        must(np.array_equal(z,z2),'Reloaded LightGBM mismatch')
        del net
        if not closed:
            pca=PCA(n_components=50,svd_solver='randomized',random_state=SEED)
            pca.fit(x)
            a,h=pca.transform(x),pca.transform(q)
            extras.update(pca_components=pca.components_,pca_mean=pca.mean_,reference_pca=a,query_pca=h,
                          pca_raw=kth_distance(a,h,50))
    else:raise ValueError('Model outside sensitivity scope')
    must(z.shape==(len(q),k) and np.isfinite(z).all(),'Logit shape')
    return dict(logits=z,**extras)

def execute(pilot=False):
    guard()
    verify()
    must(read(OUT/'depth/state.json')['status']=='complete','Finish depth control first')
    c=cohort()
    register(c)
    stamp=sha(ID)
    done=sum(completed(m,j) for j,*_ in jobs() for m in HEADS)
    progress(done,None,'checking')
    print(now(),'Verified',done,'of 200',stamp,flush=True)
    try:
        for name,o,t,i in jobs():
            todo=[m for m in HEADS if not completed(m,name)]
            if not todo:continue
            if ACTIVE.exists():
                progress(done,None,'paused')
                return
            margins(1.35)
            progress(done,name,stage='prepare')
            started=time.monotonic()
            tr,qr=indices(c,o,t,i)
            classes,y=np.unique(c.label[tr],return_inverse=True)
            y=y.astype(np.int64)
            x,q,prep=c.prepare(tr,qr)
            must(len(prep['genes'])==2000 and x.dtype==q.dtype==np.float32,'Transform')
            fp={'x':digest(x),'q':digest(q),'y':digest(y),'train':digest(tr),'query':digest(qr)}
            sec=time.monotonic()-started
            print(now(),name,'Prepared',len(tr),len(qr),round(sec,3),info(),flush=True)
            for m in todo:
                if ACTIVE.exists():
                    progress(done,None,'paused')
                    return
                margins(.73)
                progress(done,name,model=m,stage='fit')
                began=now()
                tick=time.monotonic()
                payload=train_head(m,classes,x,y,q,t is None)
                must(sha(ID)==stamp and digest(x)==fp['x'] and digest(q)==fp['q'] and digest(y)==fp['y'],
                     'Input or identity mutated')
                pools=[(v['internal_api'],v['num_threads']) for v in threadpool_info()]
                must(all(u<=4 for _,u in pools),pools)
                dest=location(m,name)
                h=packet(dest,dict(train=tr,query=qr,classes=classes,**prep,**payload))
                receipt=dict(model=m,fold=name,seed=SEED,n_classes=len(classes),pid=os.getpid(),ntrain=len(tr),
                       nquery=len(qr),identity=stamp,sha256=h,inputs=fp,started=began,ended=now(),pools=pools,
                       reloaded=True,seconds=time.monotonic()-tick,prepare_seconds=sec,logits=digest(payload['logits']))
                store(dest.with_suffix('.json'),receipt)
                must(completed(m,name),name)
                done+=1
                print(now(),done,name,m,'seconds',round(receipt['seconds'],2),'GiB',info(),flush=True)
                del payload
                gc.collect()
            del x,q,prep
            gc.collect()
            if pilot:
                progress(done,None,'pilot')
                return
        must(done==200,'Incomplete jobs')
        progress(done,None,'complete')
    except BaseException as e:
        progress(done,name,'error',error=repr(e))
        raise

if __name__=='__main__':
    with single('bulk_train',1.6):execute('--pilot' in sys.argv)
