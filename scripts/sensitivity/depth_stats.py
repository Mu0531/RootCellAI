"""Fold-specific depth effects on retained, paired and unfiltered populations."""
from depth import *
import pandas as pd
from scipy.stats import rankdata

LIBS={'ATML1p':['SRX10136411'],'TMMp':['SRX10136412','SRX10136413','SRX10136414']}
FIELDS=['paired_baseline','unfiltered_baseline','rejection','drift_pp','vs_unfiltered_pp','auroc',
        'auroc_vs_unfiltered','newly_rejected','newly_accepted','lower_depth','qc_failure',
        'original_unknown_rejection','unknown_excess_pp','leaf_rejection','leaf_excess_pp',
        'leaf_minus_thinned_pp','mean_umi','median_umi','median_detected','above_target']

def auc(original,test):
    """Tie-adjusted P(score_test > score_original) using a sorted reference."""
    s=np.sort(original)
    win=np.searchsorted(s,test,side='left')+np.searchsorted(s,test,side='right')
    return float(win.sum(dtype=np.int64))/(2*len(test)*len(original))

def pairs():
    for m,keys in CORE.items():
        for k in keys:
            yield m,k,m+'_'+k
    for k in ['detected','fraction']:yield 'mlp11',k,k

def verify_reference():
    ref=pd.read_csv(V/'positives/s0-t0-outer.csv')
    cells=pd.read_csv(DIAG/'leaf/eligibility/test_only.csv')
    cells=cells[cells.label=='Mesophyll']
    for k,libs in LIBS.items():
        for lib in libs:
            row=ref[(ref.control=='Mesophyll') & (ref.library==lib)].iloc[0]
            v=cells.loc[cells.srx==lib,'umi']
            must(row.umi_median==v.median() and len(v)==row.n,(lib,row.umi_median))
        pooled=cells.loc[cells.srx.isin(libs),'umi']
        must(pooled.median()=={'ATML1p':2628,'TMMp':442}[k],(k,pooled.median()))

def comparators():
    leaf=pd.read_csv(V/'auxiliary/leaf_libraries.csv')
    leaf=leaf[leaf.control=='Mesophyll'].copy()
    leaf['group']=leaf.library.map({v:k for k,a in LIBS.items() for v in a})
    leaf['hits']=leaf.deployed_unknown_reject*leaf.n
    g=leaf.groupby(['study','held','model','score','group'])[['hits','n']].sum()
    must(set(g.n)=={1783,155},'Mesophyll library counts')
    return (g.hits/g.n).to_dict()

def analyze():
    policies=guard()
    must(read(D/'state.json')['status']=='complete','Await complete queue')
    check(read(D/'identity.json')['code'])
    verify_reference()
    c=Cohort()
    roots=pd.read_csv(V/'score/scores.csv').set_index(['study','held','model','score'])
    leaf=comparators()
    stats=[]
    qc=[]
    qc_known=[]
    for o,s in enumerate(STUDIES):
        src=D/'studies'/(s+'.npz')
        must(read(src.with_suffix('.json'))['sha256']==sha(src),'Study receipt')
        v=bundle(src)
        q=v['rows']
        must(np.array_equal(q,np.flatnonzero(c.study==o)),'Study order')
        for tissue in ['all',*CLASSES]:
            mask=np.ones(len(q),bool) if tissue=='all' else c.label[q]==CLASSES.index(tissue)
            for j,tag in enumerate(TAGS):
                target=RATES[j]
                u=v['total'][j,mask]
                g=v['detected'][j,mask]
                a=v['total'][0,mask]
                expected=v['expected'][j,mask]
                prob=expected/a
                sd=np.sqrt(np.sum(expected*(1-prob)))
                z=(u.sum()-expected.sum())/sd if sd>0 else 0.
                must(abs(z)<8 and (g<=u).all(),'Sampling law or support')
                qc.append(dict(study=s,tissue=tissue,level=tag,n=len(u),median_before=np.median(a),
                       n_lower=int((u<a).sum()),frac_unchanged_target=(a<=target).mean() if j>=4 else None,
                       expected_median=np.median(expected),median_umi=np.median(u),mean_umi=u.mean(),
                       zeros=(u==0).sum(),median_detected=np.median(g),failed=(g<200).sum(),
                       retained=(g>=200).sum(),qc_failure=(g<200).mean(),z_total=z))
        for t,h in enumerate(CLASSES):
            must(verify_job(o,t),'Depth fold incomplete')
            z=bundle(pathjob(o,t))
            known=c.label[q]!=t
            must(np.array_equal(z['rows'],q[known]),'Mismatch of paired controls')
            counts=v['total'][:,known]
            detect=v['detected'][:,known]
            must(np.array_equal(-z['detected'],detect) and np.array_equal(-z['fraction'],z['fraction_raw']),
                 'Auxiliary direction')
            for j,tag in enumerate(TAGS):
                qc_known.append(dict(study=s,held=h,level=tag,n=len(z['rows']),
                                     qc_failure=float(np.mean(detect[j]<200)),zeros=int(np.sum(counts[j]==0)),
                                     median_umi=np.median(counts[j]),median_detected=np.median(detect[j])))
            for m,k,key in pairs():
                model='depth' if key==k else m
                score=z[key]
                r=z[key+'_reject']
                original=roots.loc[s,h,m,k]
                must(abs(1-r[0].mean()-original.deployed_coverage)<1e-12 and len(r[0])==original.n_known,
                     ('Archived rate',s,h,key))
                for j,tag in enumerate(TAGS):
                    comp=float(leaf[s,h,m,k,tag]) if tag in LIBS else np.nan
                    for group,sel in [('all',np.ones(len(z['rows']),bool)),('retained',detect[j]>=200)]:
                        before,after=r[0,sel],r[j,sel]
                        adrift=100*(after.mean()-before.mean())
                        au=auc(score[0,sel],score[j,sel])
                        must(len(before)>0 and (j or (au==.5 and adrift==0.)),'Identity control')
                        entry=dict(study=s,held=h,level=tag,scope=group,model=model,score=k,n=len(before),
                                   paired_baseline=before.mean(),unfiltered_baseline=r[0].mean(),
                                   rejection=after.mean(),drift_pp=adrift,vs_unfiltered_pp=100*(after.mean()-r[0].mean()),
                                   auroc=au,auroc_vs_unfiltered=auc(score[0],score[j,sel]),
                                   newly_rejected=(~before&after).mean(),newly_accepted=(before&~after).mean(),
                                   n_accepted_to_rejected=(~before&after).sum(),n_rejected_to_accepted=(before&~after).sum(),
                                   lower_depth=(counts[j,sel]<counts[0,sel]).mean(),qc_failure=(detect[j]<200).mean(),
                                   original_unknown_rejection=original.deployed_unknown_reject,
                                   unknown_excess_pp=100*(original.deployed_unknown_reject-r[0].mean()),
                                   leaf_rejection=comp,leaf_excess_pp=100*(comp-r[0].mean()),
                                   leaf_minus_thinned_pp=100*(comp-after.mean()),mean_umi=counts[j,sel].mean(),
                                   median_umi=np.median(counts[j,sel]),median_detected=np.median(detect[j,sel]),
                                   above_target=(counts[0,sel]>RATES[j]).mean() if j>=4 else np.nan)
                        must(abs(adrift-100*(entry['newly_rejected']-entry['newly_accepted']))<1e-10,
                             'Paired net drift')
                        stats.append(entry)
        print(now(),'Scored',s,flush=True)
    rows=pd.DataFrame(stats)
    must(len(rows)==4608 and not rows.duplicated(['study','held','model','score','level','scope']).any(),'Grid')
    keys=['model','score','scope','level']
    bystudy=rows.groupby(keys+['study'],sort=False)[FIELDS].mean().reset_index()
    summary=bystudy.groupby(keys,sort=False)[FIELDS].mean().reset_index()
    for item in ['drift_pp','rejection','auroc']:
        ag=bystudy.groupby(keys,sort=False)[item]
        summary[item+'_lo']=ag.min().to_numpy()
        summary[item+'_hi']=ag.max().to_numpy()
    for s in STUDIES:
        summary[s+'_drift_pp']=bystudy[bystudy.study==s].set_index(keys).reindex(
            pd.MultiIndex.from_frame(summary[keys])).drift_pp.to_numpy()
    qc=pd.DataFrame(qc)
    overall=[]
    for j,tag in enumerate(TAGS):
        p=qc[(qc.tissue=='all')&(qc.level==tag)]
        total=np.concatenate([bundle(D/'studies'/(s+'.npz'),'total')['total'][j] for s in STUDIES])
        r=dict(level=tag,n=p.n.sum(),failed=p.failed.sum(),retained=p.retained.sum(),zeros=p.zeros.sum(),
               pooled_failure=p.failed.sum()/p.n.sum(),study_equal_failure=p.qc_failure.mean(),
               min_failure=p.qc_failure.min(),max_failure=p.qc_failure.max(),pooled_median=np.median(total))
        overall.append(r)
    tables=dict(folds=rows,by_study=bystudy,summary=summary,qc=qc,known_qc=pd.DataFrame(qc_known),
                unique_qc=pd.DataFrame(overall))
    for name,value in tables.items():table(D/(name+'.csv'),value)
    store(D/'audit.json',dict(rows={n:len(v) for n,v in tables.items()},
        sha256=hashes([D/(n+'.csv') for n in tables]+[CODE/'depth_stats.py',D/'identity.json']),
        training=False,logits_exact=96,sampled_cells=52384))
    print(pd.DataFrame(overall).to_string(index=False))
    print(summary[(summary.scope=='all') & summary.score.isin(['msp_b','max_logit'])][
         ['model','score','level','rejection','drift_pp','auroc']].to_string(index=False))

if __name__=='__main__':
    with single('depth_summary',.5):analyze()
