"""Populate the local diagnostic report from machine-readable aggregate results."""
from explorer import *

def fmt(x,n=2,scale=1,sign=False):
    return '—' if pd.isna(x) else format(scale*x,('+' if sign else '')+f'.{n}f')
def percent(x):return fmt(x,scale=100)
def prob(x):return fmt(x,3)
def delta(x):return fmt(x,sign=True)
def integer(x):return format(int(x),',')
def md(columns,rows):
    def line(seq):return '| '+' | '.join(str(v) for v in seq)+' |'
    must(all(len(r)==len(columns) for r in rows),'Table width')
    return '\n'.join([line(columns),line([':---']+['---:']*(len(columns)-1))]+[line(r) for r in rows])
def r(p):return pd.read_csv(p)
def grid(keys,rows,val):
    return [[name]+[val(source,tag) for tag in keys] for name,source in rows]

def first():
    d=r(D/'summary.csv')
    keys=['p100','p050','p025','p010','ATML1p','TMMp']
    dy=d.set_index(['model','score','scope','level'])
    methods=list(dict.fromkeys((z.model,z.score) for z in d.itertuples()))
    which=[('lightgbm','max_logit'),('lightgbm','msp_b'),('mlp11','msp_b'),('logreg','msp_b'),('logreg','max_logit')]
    mk=lambda pairs:[(method(*k),k) for k in pairs]
    cols=['Method']+[LEVEL[t] for t in keys]
    def cell(key,tag,scope='all',mode='paired'):
        z=dy.loc[(*key,scope,tag)]
        if mode=='paired':return percent(z.rejection)+' ('+delta(z.drift_pp)+')'
        if mode=='auc':return prob(z.auroc)
        return percent(z.rejection)+' / '+prob(z.auroc)
    out={
        'DEPTH_MAIN':md(cols,grid(keys,mk(which),cell)),
        'DEPTH_QC':md(cols,grid(keys,mk(which),lambda a,b:cell(a,b,'retained'))),
        'AUROC':md(cols,grid(keys,mk(which),lambda a,b:cell(a,b,mode='auc'))),
        'DEPTH_ALL':md(cols,grid(keys,mk(methods),lambda a,b:cell(a,b,mode='both')))}
    q=r(D/'unique_qc.csv')
    out['QC']=md(['Level','Median UMI','Failed','Retained','Failed %','Study mean %','Range %'],
      [[LEVEL[z.level],fmt(z.pooled_median,1),integer(z.failed),integer(z.retained),percent(z.pooled_failure),
        percent(z.study_equal_failure),percent(z.min_failure)+'–'+percent(z.max_failure)] for z in q.itertuples()])
    rows=[]
    for k in which+[('depth','detected'),('depth','fraction')]:
        a=dy.loc[(*k,'all','ATML1p')]
        b=dy.loc[(*k,'all','TMMp')]
        rows.append([method(*k),percent(a.paired_baseline),percent(a.rejection),percent(a.leaf_rejection),
                     percent(b.rejection),percent(b.leaf_rejection),fmt(b.leaf_minus_thinned_pp)])
    out['LEAF']=md(['Method','Root %','2,628 %','ATML1p %','450 %','TMMp %','TMMp − 450 pp'],rows)
    g=r(L/'author_matrix_libraries.csv')
    out['GEO']=md(['Study','Library','Matrix','Current','Shared','Matrix %','Current %'],
        [[z.study,z.library,integer(z.matrix),integer(z.target),integer(z.matched),
          percent(z.matrix_retention),percent(z.cohort_retention)] for z in g.itertuples()])
    g=r(L/'shahan_retention.csv')
    out['REUSE']=md(['GSM','Atlas','Current','Shared','Both six','Atlas %','Current %','UMI ρ'],
       [[z.GSM,integer(z.atlas_n),integer(z.current_n),integer(z.shared),integer(z.exact_six),
         percent(z.retained_atlas),percent(z.retained_current),fmt(z.rho_umi,5)] for z in g.itertuples()])
    g=r(L/'bulk/support.csv')
    out['SUPPORT']=md(list(g.columns),[[row[0]]+list(map(integer,row[1:])) for row in g.itertuples(index=False,name=None)])
    g=r(L/'comparisons/agreement.csv')
    g=g[g.scope=='six']
    out['PAIR']=md(['Source A','Source B','Shared n','Col→LRC %','LRC→Col %','Agreement %','κ'],
          [[nice(z.left),nice(z.right),integer(z.n),percent(z.col_to_lrc),percent(z.lrc_to_col),percent(z.agreement),
            prob(z.kappa)] for z in g[g.study=='all'].itertuples()])
    out['STUDY_KAPPA']=md(['Study','Source A','Source B','Shared n','Agreement %','κ','Col→LRC %','LRC→Col %'],
          [[z.study,nice(z.left),nice(z.right),integer(z.n),percent(z.agreement),prob(z.kappa),
            percent(z.col_to_lrc),percent(z.lrc_to_col)] for z in g[g.study!='all'].itertuples()])
    return out

def second():
    folder=E/'summary'
    df=r(folder/'closed.csv')
    key=['weights','source','subset','model']
    g=df.set_index(key)
    cases=[('fixed','scPlantDB','all'),('fixed','CellBlaster','all'),('fixed','scPlantDB','on_Shahan'),
           ('fixed','Shahan','all'),('fixed','bulk','all'),('retrained','bulk','all'),('retrained','scPlantDB','all')]
    out={}
    def closed(items):
        rows=[]
        for w,src,s in items:
            a,b=[g.loc[w,src,s,m] for m in ('mlp11','lightgbm')]
            rows.append([w,nice(src),s,integer(a.macro_f1_n),prob(a.macro_f1),prob(b.macro_f1),
                percent(a.col_to_lrc)+' / '+percent(a.lrc_to_col),percent(b.col_to_lrc)+' / '+percent(b.lrc_to_col)])
        return md(['Weights','Label','Subset','K','MLP F1','LGB F1','MLP C→L / L→C %','LGB C→L / L→C %'],rows)
    out['CLOSED']=closed(cases)
    out['SUBSET']=closed([(w,src,s) for w,src in [('fixed','scPlantDB'),('fixed','bulk'),('retrained','bulk')]
                           for s in ['concordant','discordant']])
    lk=r(folder/'lrc_destinations.csv').set_index(['model','score','mode','route','source','label'])
    rows=[]
    for m,k in [('mlp11','msp_b'),('mlp11','mlp_l2_gate8'),('lightgbm','msp_b'),('lightgbm','max_logit')]:
        a,b,c,d=[lk.loc[m,k,'deployed','all',src,label] for src in ('bulk','Shahan') for label in ('Columella','LRC')]
        rows.append([method(m,k),integer(a.accepted_total),percent(a.pooled_total_fraction),percent(b.pooled_total_fraction),
           integer(c.labeled_total),percent(c.accepted_label/c.labeled_total),percent(d.accepted_label/d.labeled_total)])
    out['ROUTES']=md(['Method','Accepted','FACS C %','FACS L %','Atlas six n','Atlas C %','Atlas L %'],rows)
    stats=r(folder/'ood.csv')
    stats=stats[(stats.rotation=='six')&(stats.subset=='all')].set_index(['weights','source','model','score'])
    data=r(folder/'against_mlp_msp.csv')
    d=data[(data.rotation=='six')&(data.subset=='all')].set_index(['weights','source','model','score'])
    rows=[]
    for w,src in [('fixed','scPlantDB'),('fixed','CellBlaster'),('fixed','Shahan'),('fixed','bulk'),('retrained','bulk')]:
        for m,k in [('mlp11','msp_b'),('mlp11','mlp_l2_gate5'),('mlp11','mlp_l2_gate8'),('mlp11','mahal_mlp'),
                    ('lightgbm','msp_b'),('lightgbm','max_logit')]:
            z=stats.loc[w,src,m,k]
            v=d.loc[w,src,m,k]
            rows.append([w,nice(src),method(m,k),percent(z.matched_unknown_reject),
               delta(v.matched_unknown_reject_delta_pp),str(int(v.positive_studies))+'/'+str(int(v.studies)),
               delta(v.matched_risk_delta_pp),delta(v.matched_gap_delta_pp),percent(z.deployed_coverage),
               percent(z.deployed_unknown_reject),fmt(v.deploy_mad_pp)])
    out['OOD']=md(['Weights','Label','Method','R90 %','ΔR pp','ΔR>0','Δrisk pp','Δgap pp','Adep %','Rdep %','MAD pp'],rows)
    return out

def main():
    z={**first(),**second(),'CONCLUSION':(OUT/'templates/conclusion.md').read_text('utf8').strip()}
    body=(OUT/'templates/diagnostic.md').read_text('utf8')
    for key,repl in z.items():
        must(body.count('@@'+key+'@@')==1,key)
        body=body.replace('@@'+key+'@@',repl)
    must('@@' not in body,'Incomplete report')
    put(OUT/'FINDINGS.md',body)
    print('Tables',len(z)-1,'bytes',len(body.encode()))

if __name__=='__main__':
    with single('report_tables',.3):main()
