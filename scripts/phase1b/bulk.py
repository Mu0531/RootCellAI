"""Reporter-based reference labels with no access to classifier outputs."""
from labels import *
from appendix_io import Sheets
from scipy.sparse import csr_matrix

B=DEST/'bulk'
S4=LABEL/'appendix/NIHMS1780093-supplement-3.xlsx'
ENA=LABEL/'ena/PRJNA323955.tsv'
ATH=GEO/'GSE7631_family.soft.gz'
LOCK=B/'rule_lock.json'
PANEL=B/'genes.csv'
REFS=B/'samples.csv'
MAP={'PET111':'Columella','CORTEX':'Cortex','CO2':'Cortex','E30':'Endodermis','GL2':'Epidermis',
     'COBL9':'Epidermis','WER':'LRC','WOX5':'excluded_QC','SCR':'excluded_QC',
     **{m:'Stele' for m in ['WOL','APL','S17','S18','S32','S4']}}
CONTRAST={**{'GSM'+str(i):'LRC_E4722' for i in range(184476,184479)},
          **{'GSM'+str(i):'Epi_Cortex_E1001' for i in range(184485,184488)},
          **{'GSM'+str(i):'Stele_WOL' for i in range(184522,184525)}}

def arrays():
    ann={}
    val={}
    names={}
    with gzip.open(ATH,'rt',encoding='latin1') as f:
        for line in f:
            if line.startswith('!platform_table_begin'):
                header=next(f).rstrip('\n').split('\t')
                j=header.index('AGI')
                for l in f:
                    if l.startswith('!platform_table_end'):break
                    row=l.rstrip('\n').split('\t')
                    gene=row[j].strip().upper()
                    if re.fullmatch('AT[1-5CM]G[0-9]{5}',gene):
                        ann[row[0]]=gene
            if line.startswith('^SAMPLE'):gsm=line.strip().split()[-1]
            if line.startswith('!Sample_title') and gsm in CONTRAST:
                name=line.strip().split(' = ')[1]
                must('2hr KCl control' in name and name.startswith(
                     {'LRC':'Lateral Root Cap','Epi':'Epidermis&Cortex','Stele':'Stele'}[CONTRAST[gsm].split('_')[0]]),name)
                names[gsm]=name
            if line.startswith('!sample_table_begin') and gsm in CONTRAST:
                must(next(f).strip().split('\t')[:2]==['ID_REF','VALUE'],gsm)
                series={}
                for l in f:
                    if l.startswith('!sample_table_end'):break
                    row=l.strip().split('\t')
                    if row[0] in ann and len(row)>1 and row[1] not in ('null','NA'):
                        series[row[0]]=float(row[1])
                val[gsm]=series
    must(set(val)==set(names)==set(CONTRAST),'Missing array')
    x=pd.DataFrame(val)
    med={}
    for group in sorted(set(CONTRAST.values())):
        sub=x[[g for g,v in CONTRAST.items() if v==group]]
        data=pd.concat([sub[k].dropna() for k in sub])
        med[group]=data.groupby(data.index.map(ann)).median()
    return pd.DataFrame(med),names

def design():
    w=Sheets(S4)
    a=w.rows('A) RNAseq_counts')
    header=next(a)
    meta=w.rows('B) ici_metadata')
    next(meta)
    labels=next(meta)
    run=reader(ENA,sep='\t').set_index('run_accession')
    must(run.index.is_unique,'ENA')
    spec=[]
    for r in meta:
        if r[0]!='Li et al. 2016':continue
        z=run.loc[r[4]]
        must(r[3]==z.study_accession=='PRJNA323955' and z.secondary_study_accession=='SRP076525'
             and header.count(r[5])==1 and r[4]+'_counts.txt'==r[5] and r[7] in MAP and
             z.library_name.split('_')[0]==('COR' if r[7]=='CORTEX' else r[7]),r)
        spec.append(dict(platform='Li2016 RNAseq',study=r[3],sample=r[4],library=z.library_name,
                         file=r[5],description=r[6],marker=r[7],role=MAP[r[7]]))
    must(len(spec)==45 and len(set(z['sample'] for z in spec))==45 and
         set(z['marker'] for z in spec)==set(MAP),'Li sample identity')
    for marker in MAP:
        must(sum(z['marker']==marker for z in spec)==3,marker)
    med,names=arrays()
    for gsm,k in CONTRAST.items():
        spec.append(dict(platform='Gifford2008 ATH1',study='GSE7631',sample=gsm,library=gsm,file=ATH.name,
                         description=names[gsm],marker=k.split('_')[-1],role='LRC_screen_'+k))
    return pd.DataFrame(spec).sort_values(['study','sample']),med

def plan():
    samples,med=design()
    must(len(med)>1000,'Unmapped platform')
    table(REFS,samples)
    table(B/'ath1.csv',med.rename_axis('AGI').reset_index())
    print('Samples',samples.groupby('role').size(),len(med))
    targets=[CODE/x for x in ('bulk.py','local.py','labels.py','appendix_io.py')]
    targets+=[OUT/'LABEL_PLAN_2026-12-28.md',OUT/'DEPTH_PLAN_2026-12-28.md',S4,ENA,ATH,REFS,B/'ath1.csv',
              CFG/'agi_features.csv',CFG/'agi_exports.csv',CFG/'scplantdb_libraries.csv',CFG/'cell_ontology_map.csv',
              OLD/'dispositions.csv',OLD/'closed.csv']
    if LOCK.exists():
        check(read(LOCK)['sha256'])
    else:
        store(LOCK,dict(locked=now(),sha256=hashes(targets),studies=STUDIES,labels=CLASSES))
    print('Rules SHA-256',sha(LOCK))

def profiles():
    check(read(LOCK)['sha256'])
    sample=reader(REFS).query('role in @CLASSES')
    w=Sheets(S4)
    it=w.rows('A) RNAseq_counts')
    header=next(it)
    gene_order=reader(CFG/'agi_features.csv')
    must(len(gene_order)==32241 and gene_order.h5ad_id.is_unique,'AGI')
    agi=set(gene_order.h5ad_id)
    cols=[header.index(k) for k in sample.file]
    raw=[]
    genes=[]
    total=0
    for row in it:
        if not row or not row[0]:continue
        total+=1
        if row[0] in agi:
            raw.append([int(row[j]) for j in cols])
            genes.append(row[0])
    x=pd.DataFrame(raw,columns=sample['sample'],index=genes).groupby(level=0).sum()
    must(len(x)>15000 and (x.values>=0).all() and (x.sum(0)>0).all(),'Counts')
    log=np.log1p(x/x.sum(0)*1e6)
    high=pd.DataFrame({m:log[g['sample']].mean(axis=1) for m,g in sample.groupby('marker')})
    med=reader(B/'ath1.csv',na_values=['']).set_index('AGI').reindex(x.index)
    lrc=(med.LRC_E4722>med.Epi_Cortex_E1001)&(med.LRC_E4722>med.Stele_WOL)
    refs={}
    chosen=[]
    available={}
    for c in CLASSES:
        sel=[k for k in high if MAP[k]==c]
        other=[k for k in high if MAP[k]!=c]
        refs[c]=high[sel].mean(axis=1)
        best=high[sel].max(axis=1)
        diff=best-high[other].max(axis=1)
        keep=(diff>0)&(best>=np.log1p(5.))
        if c=='LRC':keep &= lrc
        top=diff[keep].sort_values(ascending=False,kind='stable')
        must(len(top)>0,'No markers: '+c)
        available[c]=len(top)
        for gene,v in top.iloc[:200].items():
            chosen.append(dict(AGI=gene,target=c,contrast=v,max_marker=high.loc[gene,sel].idxmax(),
                               E4722_pass=bool(lrc.loc[gene])))
    panel=pd.DataFrame(chosen)
    must(panel.AGI.is_unique,'Marker tie')
    ref=pd.DataFrame(refs)
    ref=ref.subtract(ref.mean(axis=1),axis=0)
    table(PANEL,panel)
    table(B/'profiles.csv',ref.rename_axis('AGI').reset_index())
    table(B/'counts_by_sample.csv',x.rename_axis('AGI').reset_index())
    table(B/'log_by_marker.csv',high.rename_axis('AGI').reset_index())
    store(B/'features.json',dict(genes=len(ref),lines=total,available=available,selected=len(panel),rule=sha(LOCK)))
    print('Reference',len(ref),available,len(panel))
    return ref,panel

def cell_blocks(s,x):
    """Read keyed archived data, including retained upper-level cap cells."""
    src=ROOT/'data/raw'/(s+'.h5ad')
    rule=reader(CFG/'scplantdb_sources.csv').set_index('study').loc[s]
    must(sha(src)==rule.h5ad_sha256,'Source drift')
    with h5py.File(src,'r') as f:
        names=pd.Index(f['obs/_index'].asstr()[:])
        offsets=f['raw/X/indptr'][:].astype('int64')
        features=reader(CFG/'agi_features.csv')
        vocab=f['raw/var/_index'].asstr()[:]
        must(np.array_equal(vocab[features.h5ad_col0],features.h5ad_id),'Columns')
        remap=np.full(len(vocab),-1,np.int32)
        remap[features.h5ad_col0]=np.arange(32241)
        q=names.get_indexer(x.Cell)
        must((q>=0).all() and names.is_unique,'Key failure')
        for i in range(0,len(names),512):
            end=min(i+512,len(names))
            rows=np.flatnonzero((q>=i)&(q<end))
            if not len(rows):continue
            sl=slice(offsets[i],offsets[end])
            col=remap[f['raw/X/indices'][sl]]
            data=f['raw/X/data'][sl].astype('float64')
            must(np.array_equal(data,np.floor(data)) and (data>0).all(),'UMIs')
            data[col<0]=0
            col[col<0]=0
            raw=csr_matrix((data,col,offsets[i:end+1]-offsets[i]),shape=(end-i,32241))
            raw.eliminate_zeros()
            values=raw[q[rows]-i]
            umi=values.sum(axis=1).A1
            must(np.array_equal(umi,x.agi_umi.to_numpy()[rows]) and
                 np.array_equal(values.getnnz(axis=1),x.agi_n.to_numpy()[rows]),'Keyed raw count identity')
            values.data=np.log1p(values.data*np.repeat(1e4/umi,np.diff(values.indptr)))
            yield rows,values

def pearson(x,ref):
    y=ref-ref.mean(axis=0)
    y=y/np.linalg.norm(y,axis=0)
    n2=x.multiply(x).sum(1).A1-x.sum(1).A1**2/x.shape[1]
    corr=x@y/np.sqrt(np.where(n2>0,n2,np.nan))[:,None]
    return corr

def assign():
    ref,panel=profiles()
    order=pd.Index(reader(CFG/'agi_features.csv').h5ad_id)
    genes=order.get_indexer(panel.AGI)
    allgenes=order.get_indexer(ref.index)
    sub=ref.loc[panel.AGI].to_numpy()
    allref=ref.to_numpy()
    must(genes.min()>=0 and allgenes.min()>=0,'Panel gene')
    result=[]
    r=roster()
    for s in STUDIES:
        x=r[(r.study==s)&((r.population=='closed')|(r.scPlantDB=='Root cap'))].copy().reset_index(drop=True)
        score=np.full((len(x),6),np.nan)
        fallback=np.zeros(len(x),bool)
        for rows,counts in cell_blocks(s,x):
            score[rows]=pearson(counts[:,genes],sub)
            bad=~np.isfinite(score[rows]).all(1)
            if bad.any():
                fallback[rows[bad]]=True
                score[rows[bad]]=pearson(counts[bad][:,allgenes],allref)
        must(np.isfinite(score).all() and abs(score).max()<=1+1e-12,'Missing or invalid Pearson')
        idx=np.argsort(-score,axis=1,kind='stable')
        v=np.take_along_axis(score,idx,axis=1)
        y=x[['stable_id','study','Cell','population','scPlantDB','agi_n','agi_umi']].copy()
        y['bulk']=np.array(CLASSES)[idx[:,0]]
        y['runner_up']=np.array(CLASSES)[idx[:,1]]
        y['rho']=v[:,0]
        y['margin']=v[:,0]-v[:,1]
        y['fallback']=fallback
        for j,label in enumerate(CLASSES):y['r_'+label]=score[:,j]
        result.append(y)
    f=pd.concat(result,ignore_index=True)
    must(len(f)==53295 and f.stable_id.is_unique,'Coverage')
    count=f[f.population=='closed'].groupby(['study','bulk']).size().unstack(fill_value=0).reindex(columns=CLASSES,fill_value=0)
    table(B/'cells.csv',f)
    table(B/'support.csv',count.reset_index())
    store(B/'eligibility.json',dict(labels=len(f),closed=int(count.values.sum()),cap=911,
           complete=bool(count.shape==(4,6) and count.values.min()>=50),min_support=int(count.values.min()),
           fallback=int(f.fallback.sum()),ties=int((f.margin==0).sum()),rule=sha(LOCK),sha256=hashes(
            [B/k for k in ('cells.csv','support.csv','features.json','profiles.csv','counts_by_sample.csv',
                           'genes.csv','log_by_marker.csv')])))
    print(count)
    print('Fallback',f.fallback.sum(),'ties',(f.margin==0).sum())

if __name__=='__main__':
    with single('bulk_'+sys.argv[1],.7):
        {'lock':plan,'assign':assign}[sys.argv[1]]()
