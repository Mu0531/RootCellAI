"""Bundle aggregate data into a standalone, offline audit explorer."""
from local import *
import pandas as pd
import numpy as np
import math
from collections import OrderedDict
D=OUT/'depth'
L=OUT/'labels'
E=OUT/'agreement'
PRETTY={'mlp11':'ResidualMLP','mlp16':'Two-layer residual network','lightgbm':'LightGBM','logreg':'LogReg','depth':'',
        'msp_b':'MSP-B','mlp_l2':'MLP L2','mlp_l2_gate8':'8+2','mlp_l2_gate5':'5+5',
        'mahal_mlp':'Mahalanobis','max_logit':'max-logit','pca_raw_gate5':'PCA 5+5','pca_raw_gate8':'PCA 8+2',
        'bulk':'FACS'}
LEVEL={'p100':'100%','p050':'50%','p025':'25%','p010':'10%','ATML1p':'2,628 UMI','TMMp':'450 UMI',
       'TMMp442':'442 UMI'}
def nice(x):
    return PRETTY.get(x,x)
def method(m,k):
    return (nice(m)+' '+nice(k)).strip()
def clean(obj):
    if isinstance(obj,list):return [clean(v) for v in obj]
    if isinstance(obj,dict):return {k:clean(v) for k,v in obj.items()}
    if isinstance(obj,(float,np.floating)):
        return round(float(obj),10) if np.isfinite(obj) else None
    if isinstance(obj,np.integer):return int(obj)
    return obj
def depth():
    data=[]
    for summary in [True,False]:
        p=pd.read_csv(D/('summary.csv' if summary else 'by_study.csv'))
        b=pd.read_csv(D/'pooled442'/('summary.csv' if summary else 'study.csv'))
        b['level']='TMMp442'
        if summary:p['study']=b['study']='all'
        fail=pd.read_csv(D/'pooled442/qc.csv').set_index('study').failure
        b['qc_failure']=fail.mean() if summary else b.study.map(fail)
        for r in pd.concat([p,b]).itertuples():
            data.append(dict(s=r.study,m=method(r.model,r.score),f=r.scope,t=LEVEL[r.level],
                             a=r.paired_baseline,b=r.rejection,c=r.drift_pp,u=r.auroc,q=r.qc_failure))
    return data
def agreement():
    folder=L/'comparisons'
    df=pd.read_csv(folder/'agreement.csv')
    raw=pd.read_csv(folder/'matrix.csv')
    result=[]
    for row in df.itertuples():
        if row.scope not in ('six','extended','cap_pair'):continue
        c=raw[(raw.study==row.study)&(raw.left==row.left)&(raw.right==row.right)&(raw.scope==row.scope)]
        grid=c.pivot(index='left_label',columns='right_label',values='count')
        must(int(np.sum(grid.to_numpy()))==row.n,'Matrix denominator')
        result.append(dict(s=row.study,p=nice(row.left)+' / '+nice(row.right),f=row.scope,n=row.n,
                       a=row.agreement,k=row.kappa,l=grid.index.tolist(),v=grid.to_numpy().tolist()))
    return result
def build(both=True):
    mode=['fixed','retrained'] if both else ['fixed']
    folder=E/('summary' if both else 'fixed_summary')
    closed=[]
    ood=[]
    for w in mode:
        raw=pd.read_csv(E/w/'closed.csv')
        raw['weights']=w
        raw['macro_f1_n']=1
        for r in raw.itertuples():
            closed.append(dict(w=w,s=r.study,f=r.subset,a=nice(r.source),m=nice(r.model),n=r.macro_f1_n,
                      f1=r.macro_f1,acc=r.agreement,cl=r.col_to_lrc,lc=r.lrc_to_col))
    for r in pd.read_csv(folder/'closed.csv').itertuples():
        closed.append(dict(w=r.weights,s='all',f=r.subset,a=nice(r.source),m=nice(r.model),n=r.macro_f1_n,
                  f1=r.macro_f1,acc=r.agreement,cl=r.col_to_lrc,lc=r.lrc_to_col))
    for p in ['ood.csv','ood_by_study.csv']:
        for r in pd.read_csv(folder/p).itertuples():
            ood.append(dict(s=getattr(r,'study','all'),w=r.weights,a=r.source,f=r.subset,g=r.rotation,
                m=method(r.model,r.score),r=r.matched_unknown_reject,k=r.matched_risk,e=r.matched_gap,
                b=r.deployed_unknown_reject,c=r.deployed_coverage,mad=r.deploy_deviation,br=r.deployed_risk,
                be=r.deployed_gap,u=r.auroc))
    depths=depth()
    models=['LightGBM max-logit','LightGBM MSP-B','ResidualMLP MSP-B','LogReg MSP-B']
    models+=sorted(set(r['m'] for r in depths)-set(models))
    agree=agreement()
    pairs=sorted(set(r['p'] for r in agree),key=lambda p:(p!='scPlantDB / FACS',p))
    must(len(depths)==16*7*2*5 and len(pairs)==6,'Table coverage')
    return clean(dict(studies=list(STUDIES),depth=depths,agree=agree,closed=closed,ood=ood,models=models,pairs=pairs))
def main():
    doc=build()
    template=(OUT/'templates/explorer.html').read_text('utf8')
    raw=json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    uri=OUT/'EXPLORER.html'
    put(uri,template.replace('__LOCAL_JSON__',raw))
    print({k:len(v) for k,v in doc.items()},uri.stat().st_size)

if __name__=='__main__':
    with single('explorer',.5):main()
