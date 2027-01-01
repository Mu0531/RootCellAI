"""Agreement with named label sources, including missingness and paired strata."""
from locked import *
from train_bulk import HEADS,T,location,ID,jobs,cohort,indices,completed
from rootcellai.uncertainty.selection import acceptance_weights,fit_thresholds
from scoring import detection,quantile
from labels import DEST,reader,kind
import pandas as pd

E=OUT/'agreement'
SAVED=E/'locked_bulk.json'

def mean_if(values,mask):
    return float(values[mask].mean()) if mask.any() else np.nan

def class_metrics(y,pred,k,header,confusions=None,by_class=None):
    n=len(y)
    mat=np.bincount(6*y+pred,minlength=36).reshape(6,6)
    denom=mat.sum(1)+mat.sum(0)
    f=2*mat.diagonal()/np.maximum(1,denom)
    support=mat.sum(1)>0
    must(set(y)<=set(k) and set(pred)<=set(k),'Class mismatch')
    for l in k:
        if by_class is not None:
            by_class.append(dict(**header,tissue=CLASSES[l],support=mat[l].sum(),predicted=mat[:,l].sum(),
                 recall=mat[l,l]/mat[l].sum() if support[l] else np.nan,
                 precision=mat[l,l]/mat[:,l].sum() if mat[:,l].sum() else np.nan,
                 f1=f[l] if support[l] else np.nan))
        if confusions is not None:
            for j in k:
                confusions.append(dict(**header,label=CLASSES[l],predicted=CLASSES[j],n=mat[l,j]))
    return dict(n=n,n_classes=int(support.sum()),macro_f1=f[support].mean() if support.any() else np.nan,
           full_macro_f1=f[list(k)].mean() if support.sum()==len(k) else np.nan,
           agreement=mat.trace()/n if n else np.nan,
           col_to_lrc=mat[0,4]/mat[0].sum() if support[0] and 4 in k else np.nan,
           lrc_to_col=mat[4,0]/mat[4].sum() if support[4] and 0 in k else np.nan)

def points(y,pred,t,score,reject):
    known=y!=t
    match=known&(pred==y)
    n=int(known.sum())
    res=dict(n_known=n,n_unknown=len(y)-n,n_endo=int((known&(y==2)).sum()))
    fields=('auroc','fpr95','fpr95_linear','tpr95_step')
    res.update({k:np.nan for k in fields})
    if n and n<len(y):res.update(detection(score,known))
    for mode in ('matched','deployed'):
        w=acceptance_weights(score,known) if n and mode=='matched' else (~reject).astype('float64')
        cov=mean_if(w,known)
        unk=mean_if(w,~known) if n or mode=='deployed' else np.nan
        risk=(1-w[match].sum()/w[known].sum()) if w[known].sum() else np.nan
        endo=mean_if(w,known&(y==2))
        if n and mode=='matched':must(abs(cov-.9)<1e-12,'Matched target')
        values=dict(coverage=cov,unknown_accept=unk,unknown_reject=1-unk,risk=risk,
                    endo=endo,gap=abs(endo-cov),n_accepted=w[known].sum())
        res.update({mode+'_'+k:v for k,v in values.items()})
    res['deploy_deviation']=abs(res['deployed_coverage']-.9)
    return res

def joined():
    a=reader(DEST/'linked.csv')
    x=reader(OLD/'closed.csv')
    must(a.stable_id.is_unique,'Linked rows')
    d=a.set_index('stable_id',verify_integrity=True).loc[x.stable_id].reset_index()
    must(len(d)==52384 and np.array_equal(x.canonical_label,d.scPlantDB)
         and np.array_equal(x.study,d.study),'Closed IDs')
    return d,read(DEST/'source_list.json')

def labels(d,sources):
    names=sources['sources']
    distinct=sources['distinct']
    for k in names:must(k in d,k)
    mat=np.stack([d[k].map({name:j for j,name in enumerate(CLASSES)}).fillna(-1).to_numpy(dtype='int64')
                  for k in names],axis=1)
    must((mat[:,0]>=0).all() and (mat[:,names.index('bulk')]>=0).all(),'Missing core pair')
    checkcols=mat[:,[names.index(k) for k in distinct]]
    all_match=np.all((checkcols==mat[:,0:1])|(checkcols<0),axis=1)
    comparable=(checkcols>=0).sum(1)>=2
    for j,k in enumerate(names):
        support=mat[:,j]>=0
        if not support.any():continue
        for scope,mask in [('all',support),('concordant',support&comparable&all_match),
                           ('discordant',support&comparable&~all_match)]:
            if mask.any():yield k,scope,mat[:,j],mask
        if k not in ('bulk','scPlantDB'):
            yield 'scPlantDB','on_'+k,mat[:,0],support
            yield 'bulk','on_'+k,mat[:,names.index('bulk')],support
    pair=mat[:,0]==mat[:,names.index('bulk')]
    for k in ('bulk','scPlantDB'):
        for scope,mask in [('core_agree',pair),('core_disagree',~pair)]:
            if mask.any():yield k,scope,mat[:,names.index(k)],mask

def old_closed(o,m,c):
    path=(V/'acceptance'/f'out{o}.npz' if m=='mlp11' else
          ROOT/'artifacts/controls'/f'out{o}-full-lightgbm.npz')
    data=bundle(path,'train','query','logits')
    tr,q=indices(c,o,None,-1)
    must(np.array_equal(data['train'],tr) and np.array_equal(data['query'],q) and
         data['logits'].shape==(len(q),6),'Original closed query')
    return q,data['logits']

def read_bulk(o,t,m,i=-1):
    name='out'+str(o) if t is None else f's{o}-t{t}-'+('outer' if i<0 else 'inner'+str(i))
    must(completed(m,name),'Missing checkpoint')
    fields=() if t is None else (('mahal_mlp','mlp_l2') if m=='mlp11' else ('pca_raw',))
    return bundle(location(m,name),'query','train','classes','logits',*fields)

def calibrate(c):
    """Only training-side inner predictions are used. Checked separately from outer scoring."""
    policies={}
    must(read(T/'state.json')['status']=='complete','Unfinished sensitivity fits')
    for o in range(4):
        for t in range(6):
            expected,outer=indices(c,o,t,-1)
            for m in HEADS:
                parts=[]
                for i in range(4):
                    if i==o:continue
                    p=read_bulk(o,t,m,i)
                    tr,q=indices(c,o,t,i)
                    must(np.array_equal(p['train'],tr) and np.array_equal(q,p['query']) and
                         np.array_equal(p['classes'],np.unique(c.label[tr])),(o,t,m,i))
                    parts.append(p)
                data={k:np.concatenate([v[k] for v in parts]) for k in parts[0] if k not in ('train','classes')}
                rows=data.pop('query')
                must(np.array_equal(np.sort(rows),expected) and not np.intersect1d(rows,outer).size,'OOF')
                group=c.study[rows]
                classes,y=np.unique(c.label[rows],return_inverse=True)
                must(t not in classes and len(classes)==5 and o not in group,'Calibration leakage')
                view=VIEWS[m]
                locks=fit_thresholds(data['logits'],y,data[view],group)
                vals=component_scores(data,locks[0]['T'])
                vals[view]=data[view]
                limits={k:quantile(v,group) for k,v in vals.items()}
                policies[f'{m}-s{o}-t{t}']=dict(locks={view:locks},limits=limits,classes=classes.tolist(),
                      oof_n=len(rows),domain_counts=np.unique(group,return_counts=True)[1].tolist(),
                      oof_indices=digest(rows),oof_logits=digest(data['logits']),
                      oof_distance=digest(data[view]),training=sha(ID))
    must(len(policies)==48,'Policy count')
    store(SAVED,policies)
    return read(SAVED)

def routes(d,sources,header,labels_original,pred,values,dest):
    mask=labels_original==4
    for key,(score,reject) in values.items():
        for mode,w in [('deployed',(~reject).astype(float)),('matched',acceptance_weights(score,~mask))]:
            for which,take in [('all',mask),('to_columella',mask&(pred==0))]:
                tot=w[take].sum()
                for source in sources['sources']:
                    alt=d[source].to_numpy()
                    v=np.where(alt=='','missing',alt)
                    defined=np.isin(v,CLASSES)
                    val=w[take&defined].sum()
                    for label in sorted(set(v[take])|set(CLASSES)):
                        group=take&(v==label)
                        accepted=w[group].sum()
                        dest.append(dict(**header,score=key,mode=mode,route=which,source=source,
                           reassigned=label,n_original_lrc=int(mask.sum()),n_route=int(take.sum()),
                           accepted_total=tot,accepted_six_matched=val,accepted_as_label=accepted,
                           share_total=accepted/tot if tot else np.nan,
                           share_six=accepted/val if val and label in CLASSES else np.nan))

def evaluation(retrain=False):
    frozen=guard()
    data,sources=joined()
    c=cohort() if retrain else Cohort()
    policy=calibrate(c) if retrain else frozen
    run='retrained' if retrain else 'fixed'
    out=E/run
    closed=[]
    conf=[]
    per=[]
    known_perf=[]
    scores=[]
    route=[]
    base=pd.read_csv(V/'score/scores.csv').set_index(['model','study','held','score'])
    verified=0
    orig_cohort=Cohort()
    for o,s in enumerate(STUDIES):
        for m in HEADS:
            if not retrain:q,z=old_closed(o,m,c)
            else:
                pack=read_bulk(o,None,m)
                q,z=pack['query'],pack['logits']
                tr,qq=indices(c,o,None,-1)
                must(np.array_equal(q,qq) and np.array_equal(pack['train'],tr),'Six-class split')
            d=data.iloc[q].reset_index(drop=True)
            must(d.study.eq(s).all(),'Outer cohort mismatch')
            subsets=list(labels(d,sources))
            for src,scope,y,mask in subsets:
                head=dict(study=s,model=m,source=src,subset=scope)
                result=class_metrics(y[mask],z.argmax(1)[mask],np.arange(6),head,conf,per)
                closed.append({**head,**result})
            for t,h in enumerate(CLASSES):
                if retrain:
                    pack=read_bulk(o,t,m)
                    fields={k:pack[k] for k in ('mlp_l2','mahal_mlp','pca_raw') if k in pack}
                else:pack,fields=old_packet(c,m,o,t)
                tr,qq=indices(c,o,t,-1)
                must(np.array_equal(qq,q) and np.array_equal(pack['query'],q) and
                     np.array_equal(pack['train'],tr) and np.array_equal(pack['classes'],np.unique(c.label[tr])),
                     'Held tissue split')
                pol=policy[f'{m}-s{o}-t{t}']
                vals=readouts(m,pack['logits'],pol,fields,ROOT_ONLY[m])
                pred=pack['classes'][pack['logits'].argmax(1)]
                if t==4 and not retrain:
                    routes(d,sources,dict(study=s,model=m),orig_cohort.label[q],pred,vals,route)
                for src,scope,y,mask in subsets:
                    head=dict(study=s,held=h,model=m,source=src,subset=scope)
                    take=mask&(y!=t)
                    known_perf.append({**head,**class_metrics(y[take],pred[take],pack['classes'],head)})
                    for name,(v,r) in vals.items():
                        zpt=points(y[mask],pred[mask],t,v[mask],r[mask])
                        if not retrain and src=='scPlantDB' and scope=='all':
                            ref=base.loc[m,s,h,name]
                            for k,val in zpt.items():
                                if k in ref:
                                    must((pd.isna(val) and pd.isna(ref[k])) or abs(val-ref[k])<1e-10,(k,val,ref[k]))
                            verified+=1
                        scores.append(dict(**head,score=name,**zpt))
        print(now(),run,s,len(scores),flush=True)
    must(retrain or verified==24*sum(len(ROOT_ONLY[m]) for m in HEADS),'Incomplete baseline validation')
    files=[]
    for name,records in [('closed',closed),('class',per),('confusion',conf),
                         ('known',known_perf),('ood',scores),('original_lrc',route)]:
        if not records:continue
        p=out/(name+'.csv')
        table(p,pd.DataFrame(records))
        files.append(p)
    store(out/'audit.json',dict(training=run,closed=len(closed),points=len(scores),old_comparisons=verified,
        sha256=hashes(files+[CODE/'agreement_metrics.py',DEST/'linked.csv',DEST/'source_list.json',
                              SAVED if retrain else POLICIES])))
    print(pd.DataFrame(closed).query("subset=='all'").groupby(['source','model']).macro_f1.mean())

if __name__=='__main__':
    with single('bulk_readout' if '--retrained' in sys.argv else 'old_readout',.8):
        evaluation('--retrained' in sys.argv)
