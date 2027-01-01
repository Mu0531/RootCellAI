"""Freeze the available independent-source intersections and bias denominators."""
from crosswalk import *
from shahan import AT,MAPPING

def main():
    check(read(AT/'audit.json')['outputs'])
    x=reader(DEST/'core_cells.csv')
    a=reader(AT/'reuse.csv')
    must(len(a)==14328 and a.stable_id.is_unique and a.label.map(MAPPING).eq(a.canonical).all(),'Atlas keys')
    x=x.merge(a[['study','stable_id','SRX','GSM','label','canonical','umi','detected','atlas_id']].rename(
            columns={'GSM':'library','label':'Shahan_raw','canonical':'Shahan','umi':'atlas_umi',
                     'detected':'atlas_detected'}),how='left',on=['study','stable_id','SRX','library'],validate='1:1')
    x=x.fillna({'Shahan':'','Shahan_raw':'','atlas_id':''})
    hits=x.Shahan!=''
    covered=x.library.isin(a.GSM)
    must((~hits|covered).all() and len(x)==60324,'Atlas scope')
    x['source_distinct_n']=np.stack([x[k].isin(CLASSES) for k in ['scPlantDB','bulk','Shahan']]).sum(0)
    x['source_distinct_labels']=x[['scPlantDB','bulk','Shahan']].where(
        x[['scPlantDB','bulk','Shahan']].isin(CLASSES)).nunique(axis=1)
    x['all_agree']=(x.source_distinct_labels==1)&(x.source_distinct_n>=2)
    table(DEST/'linked.csv',x)
    names=['scPlantDB','Shahan','CellBlaster','bulk']
    store(DEST/'source_list.json',dict(sources=names,distinct=['scPlantDB','Shahan','bulk'],
          caveat='Different annotations, not statistically independent. Shahan used sorted reference data.',
          linked=sha(DEST/'linked.csv')))
    ext=reader(DEST/'ontology_base.csv')
    add=[]
    for label,code in MAPPING.items():
        add.append(dict(source='Shahan',study='all',raw=label,label=code,kind=kind(code)))
    for label in CLASSES:
        add.append(dict(source='bulk',study='all',raw=label,label=label,kind=kind(label)))
    table(DEST/'ontology.csv',pd.concat([ext,pd.DataFrame(add)],ignore_index=True))
    compare(x,names,DEST/'comparisons')
    keep=[]
    for key in ['CellBlaster','Shahan','bulk']:
        keep.append(coverage_bias(x,key,x[key]!=''))
    keep.append(coverage_bias(x[covered],'Shahan_reused_libraries',hits[covered]))
    table(DEST/'source_retention.csv',pd.concat(keep,ignore_index=True))
    g=x[hits].copy()
    cap=[]
    for key,s in [('all',g),*g.groupby('library')]:
        here=a if key=='all' else a[a.GSM==key]
        denom=x[covered] if key=='all' else x[x.library==key]
        cap.append(dict(GSM=key,atlas_n=len(here),current_n=len(denom),shared=len(s),closed=(s.population=='closed').sum(),
                    exact_six=((s.population=='closed')&s.Shahan.isin(CLASSES)).sum(),
                    retained_atlas=len(s)/len(here),retained_current=len(s)/len(denom),
                    rho_umi=s.agi_umi.corr(s.atlas_umi,method='spearman'),
                    rho_detected=s.agi_n.corr(s.atlas_detected,method='spearman'),
                    median_umi_matched=s.agi_umi.median(),median_umi_missed=denom[denom.Shahan==''].agi_umi.median()))
    tab=pd.DataFrame(cap)
    must((tab.rho_umi>.6).all(),'Investigate library identifier mismatch')
    table(DEST/'shahan_retention.csv',tab)
    print(tab.to_string(index=False))
    labels=a.copy()
    labels['agi_umi']=labels.umi
    labels['scPlantDB']=labels.canonical
    labels['population']='atlas'
    labels['library']=labels.GSM
    table(DEST/'shahan_reverse_retention.csv',coverage_bias(labels,'in_current',labels.stable_id.isin(x.stable_id)))
    raw=reader(DEST/'author_matrix_hit.csv')
    both=x[covered].merge(raw,on=['study','stable_id'],validate='1:1')
    table(DEST/'shahan_geo_overlap.csv',both.groupby(['study','library','scPlantDB','in_author_matrix',
            both.Shahan.ne('').rename('in_shahan')]).size().reset_index(name='n'))
    cap_rows=x[x.scPlantDB=='Root cap']
    cap_summary=cap_rows.groupby(['study','library','bulk','Shahan'],dropna=False).size().reset_index(name='n')
    table(DEST/'cap_by_source.csv',cap_summary)
    z=x[x.population=='closed']
    table(DEST/'agreement_support.csv',z.groupby(['study','scPlantDB','source_distinct_n','all_agree']).size().reset_index(name='n'))
    print('Closed',z.groupby(['study','all_agree']).size())
    print(x[(x.scPlantDB=='LRC')&covered].groupby(['study','library']).Shahan.agg(
        ['size',lambda g:(g!='').sum()]))
if __name__=='__main__':
    with single('source_intersections',.5):main()
