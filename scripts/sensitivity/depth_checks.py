"""Independent checks on paired depth effects and strata without rerunning classifiers."""
from depth_stats import *
from scipy.stats import rankdata
from labels import DEPTH
from sklearn.metrics import roc_auc_score

DETAIL=OUT/'checks/depth'

def independent_auc(a,b):
    u=rankdata(np.r_[a,b],method='average')[len(a):]
    return (u.sum()-len(b)*(len(b)+1)/2)/(len(b)*len(a))

def analyze_checks():
    guard()
    check(read(D/'audit.json')['sha256'])
    check(read(PLAN)['files'])
    c=Cohort()
    frames=pd.read_csv(D/'folds.csv')
    index=['study','held','model','score','level','scope']
    lookup=frames.set_index(index)
    extra=pd.read_csv(A/'folds.csv')
    extra['level']='TMMp442'
    extra=extra.set_index(index)
    must(lookup.index.is_unique and extra.index.is_unique,'Unique outcome cells')
    validated=0
    detailed=[]
    max_delta=0.
    for o,s in enumerate(STUDIES):
        study=bundle(D/'studies'/(s+'.npz'))
        supplemental=bundle(A/(s+'.npz'))
        q=study['rows']
        must(np.array_equal(q,supplemental['rows']) and np.array_equal(c.total[q],study['total'][0]),'Roster')
        umi=np.vstack([study['total'],supplemental['total']])
        dt=np.vstack([study['detected'],supplemental['detected']])
        # Confirm the stream initialization on raw integer data using an independent record traversal.
        idx=q[:512]
        f=OLD/(s+'.bin')
        arr=np.memmap(f,mode='r',dtype='<i4').reshape(-1,2)
        counts=[arr[c.start[r]:c.start[r]+c.size[r],1] for r in idx]
        v=np.concatenate(counts)
        ptr=np.cumsum([0]+list(map(len,counts)))[:-1]
        for j,p in enumerate([1,.5,.25,.10,2628,450,442]):
            r=np.random.default_rng([20261228,o,j])
            prob=p if j<=3 else np.repeat(np.minimum(1,p/c.total[idx]),c.size[idx])
            drawn=r.binomial(v,prob) if j else v
            must(np.array_equal(np.add.reduceat(drawn,ptr),umi[j,:len(idx)]) and
                 np.array_equal(np.add.reduceat((drawn>0).astype(int),ptr),dt[j,:len(idx)]),'Sampling replay')
        del arr,counts
        repeated=np.zeros(len(q),dtype=int)
        for t,h in enumerate(CLASSES):
            z=bundle(pathjob(o,t))
            r=A/(jobname(o,t)+'.npz')
            e=bundle(r)
            rec=read(r.with_suffix('.json'))
            must(rec['file']==sha(r) and rec['plan']==sha(PLAN),'Secondary receipt')
            known=c.label[q]!=t
            repeated+=known
            must(np.array_equal(z['rows'],q[known]) and np.array_equal(e['rows'],q[known]),'Known IDs')
            before=umi[0,known]
            orig=c.label[q[known]]
            for m,k,key in pairs():
                model=m if key!=k else 'depth'
                allscores=np.vstack([z[key],e[key]])
                allrej=np.vstack([z[key+'_reject'],e[key+'_reject']])
                for j,tag in enumerate((*TAGS,'TMMp442')):
                    valid=dt[j,known]>=200
                    for scope,mask in [('all',np.ones(len(orig),bool)),('retained',valid)]:
                        row=(lookup if j<6 else extra).loc[s,h,model,k,tag,scope]
                        a=allscores[0,mask]
                        b=allscores[j,mask]
                        expected=independent_auc(a,b)
                        actual=allrej[j,mask].mean()
                        md=100*np.subtract(allrej[j,mask].astype(int),allrej[0,mask].astype(int)).mean()
                        delta=max(abs(expected-row.auroc),abs(actual-row.rejection),abs(md-row.drift_pp))
                        max_delta=max(delta,max_delta)
                        must(delta<1e-10 and mask.sum()==row.n,'Independent paired outcome')
                        validated+=1
                    if j not in (3,5,6) or key not in ('mlp11_msp_b','lightgbm_max_logit','lightgbm_msp_b',
                                                        'logreg_msp_b','logreg_max_logit','detected','fraction'):
                        continue
                    bins=[('QC','below',~valid),('QC','retained',valid)]
                    bins+=[('tissue',CLASSES[g],orig==g) for g in range(6) if g!=t]
                    bins+=[('initial_UMI',f'[{lo},{hi})',(before>=lo)&(before<hi))
                            for lo,hi in zip(DEPTH,DEPTH[1:])]
                    for axis,bin_,mask in bins:
                        n=int(mask.sum())
                        if not n:continue
                        diff=allrej[j,mask].astype(int)-allrej[0,mask].astype(int)
                        detailed.append(dict(model=model,score=k,study=s,held=h,level=tag,axis=axis,group=bin_,
                           n=n,paired_baseline=allrej[0,mask].mean(),rejection=allrej[j,mask].mean(),
                           drift_pp=100*diff.mean(),qc_failure=(~valid[mask]).mean(),
                           contribution_pp=100*diff.sum()/len(before),median_initial=np.median(before[mask]),
                           median_final=np.median(umi[j,known][mask])))
        must((repeated==5).all(),'Every cell is known five times')
        print(now(),s,validated,flush=True)
    must(validated==5376,'Missing readouts')
    df=pd.DataFrame(detailed)
    metrics=['paired_baseline','rejection','drift_pp','qc_failure','contribution_pp','median_initial','median_final']
    keys=['model','score','level','axis','group']
    by=df.groupby(keys+['study'])[metrics].mean()
    by['folds']=df.groupby(keys+['study']).size()
    overall=by.reset_index().groupby(keys)[metrics].mean()
    overall['n_studies']=by.reset_index().groupby(keys).size()
    for k,f in [('strata',df),('by_study',by.reset_index()),('summary',overall.reset_index())]:
        table(DETAIL/(k+'.csv'),f)
    store(DETAIL/'audit.json',dict(checked=validated,max_abs=max_delta,repeated_known=5,
               raw_counts_replayed=4*512*7,sha256=hashes([CODE/'depth_checks.py']+list(DETAIL.glob('*.csv')))))

if __name__=='__main__':
    from pooled_depth import A,PLAN
    with single('depth_checks',.8):analyze_checks()
