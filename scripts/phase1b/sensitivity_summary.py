"""Equal-study summaries of label sensitivity with paired and missing folds explicit."""
from agreement_metrics import *
from itertools import product
from collections import Counter
import numpy as np

MEASURES=['matched_unknown_reject','matched_risk','matched_gap','auroc','deployed_coverage',
          'deploy_deviation','deployed_unknown_reject','deployed_risk','deployed_gap']
GROUPS={'six':list(CLASSES),'near':['Columella','LRC'],'four':[s for s in CLASSES if s not in ('Columella','LRC')]}
REFS=[('mlp11','msp_b'),('lightgbm','msp_b'),('mlp11','mlp_l2_gate5'),('mlp11','mlp_l2_gate8'),
      ('mlp11','mahal_mlp'),('lightgbm','max_logit'),('lightgbm','energy'),('lightgbm','entropy'),
      ('lightgbm','pca_raw_gate5'),('lightgbm','pca_raw_gate8')]

def assemble(runs,name):
    return pd.concat([pd.read_csv(E/run/(name+'.csv')).assign(weights=run) for run in runs],ignore_index=True)

def aggregate(df,cols,fields):
    g=df.groupby(cols,sort=False,dropna=False)
    out=g[fields].mean()
    for k in fields:out[k+'_n']=g[k].count()
    return out.reset_index()

def summarize(runs):
    out=E/('summary' if len(runs)==2 else 'fixed_summary')
    for run in runs:check(read(E/run/'audit.json')['sha256'])
    cl=assemble(runs,'closed')
    keys=['weights','source','subset','model']
    closed=aggregate(cl,keys,['macro_f1','full_macro_f1','agreement','col_to_lrc','lrc_to_col'])
    table(out/'closed.csv',closed)
    f1=assemble(runs,'class')
    table(out/'class.csv',aggregate(f1,keys+['tissue'],['f1','recall','precision']))
    known=assemble(runs,'known')
    z=assemble(runs,'ood')
    z['eligible']=(z.n_known>0)&(z.n_unknown>0)
    z=z[z.eligible].copy()
    on=keys+['score']
    obs=[]
    for group,labels in GROUPS.items():
        x=z[z.held.isin(labels)].copy()
        u=aggregate(x,on+['study'],MEASURES)
        u['rotation']=group
        obs.append(u)
    by=pd.concat(obs,ignore_index=True)
    summary=aggregate(by,on+['rotation'],MEASURES)
    table(out/'ood_by_study.csv',by)
    table(out/'ood.csv',summary)
    table(out/'known_by_study.csv',aggregate(known,keys+['study'],['macro_f1','agreement']))
    merged=[]
    for (run,source,subset),frame in z.groupby(['weights','source','subset']):
        control=frame[(frame.model=='mlp11')&(frame.score=='msp_b')].set_index(['study','held'])
        for (m,k),g in frame.groupby(['model','score']):
            if (m,k) not in REFS:continue
            current=g.set_index(['study','held'])
            ref=control.reindex(current.index)
            must(np.array_equal(current.n_known,ref.n_known) and np.array_equal(current.n_unknown,ref.n_unknown),
                 'Unmatched comparison')
            for axis,ts in GROUPS.items():
                sel=current.index.get_level_values('held').isin(ts)
                a=current.loc[sel,MEASURES]
                b=ref.loc[sel,MEASURES]
                if not len(a):continue
                delta=(a-b)*100
                ds=delta.groupby(level='study').mean()
                mean=ds.mean()
                head=dict(weights=run,source=source,subset=subset,model=m,score=k,rotation=axis)
                row={k+'_delta_pp':v for k,v in mean.items()}
                row.update({s+'_reject_delta_pp':ds.matched_unknown_reject.get(s,np.nan) for s in STUDIES})
                row['studies']=len(ds)
                row['rotations']=len(a)
                row['positive_studies']=(ds.matched_unknown_reject>0).sum()
                row['deploy_mad_pp']=100*a.deploy_deviation.groupby(level='study').mean().mean()
                row['risk_folds']=delta.matched_risk.count()
                row['endo_folds']=delta.matched_gap.count()
                merged.append({**head,**row})
    delta=pd.DataFrame(merged)
    table(out/'against_mlp_msp.csv',delta)
    if len(runs)==2:
        use=delta[(delta.subset=='all')&(delta.rotation=='six')&(((delta.source=='scPlantDB')&
               (delta.weights=='fixed'))|((delta.source=='bulk')))]
        must((use.rotations==24).all() and (use.endo_folds==20).all() and (use.studies==4).all(),
             'Complete-reference support')
        table(out/'primary_sensitivity.csv',use)
        print(use[use.score.isin(['mlp_l2_gate5','mlp_l2_gate8','max_logit'])][[
              'weights','source','model','score','matched_unknown_reject_delta_pp','positive_studies',
              'matched_risk_delta_pp','matched_gap_delta_pp','deploy_mad_pp']].to_string(index=False))
    raw=pd.read_csv(E/'fixed/original_lrc.csv')
    records=[]
    for key,df in raw.groupby(['model','score','source','mode','route']):
        bystudy=df.groupby('study').first()
        for label,d in df.groupby('reassigned'):
            records.append(dict(zip(['model','score','source','mode','route'],key))|
                dict(label=label,accepted_total=bystudy.accepted_total.sum(),labeled_total=bystudy.accepted_six_matched.sum(),
                     accepted_label=d.accepted_as_label.sum(),pooled_total_fraction=d.accepted_as_label.sum()/bystudy.accepted_total.sum()
                      if bystudy.accepted_total.sum() else np.nan,study_equal_fraction=d.share_total.mean(),
                     study_equal_known_labels=d.share_six.mean(),n_studies=d.share_six.count()))
    table(out/'lrc_destinations.csv',pd.DataFrame(records))
    print(closed[(closed.subset=='all')][['weights','source','model','macro_f1','macro_f1_n','col_to_lrc','lrc_to_col']].to_string(index=False))

if __name__=='__main__':
    with single('agreement_summary',.6):
        summarize(['fixed','retrained'] if '--both' in sys.argv else ['fixed'])
