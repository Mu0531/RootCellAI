"""Study and library aware joins against the frozen cell disposition register."""
from local import *
import gzip
import re
import io
import tarfile
import h5py
import numpy as np
import pandas as pd

DEST=OUT/'labels'
CFG=ROOT/'configs'
LEGACY=Path(__file__).resolve().parents[2]
GEO=LABEL/'geo'
DEPTH=[0,450,1000,2628,5000,10000,20000,np.inf]
RENAME={'Columella root cap':'Columella','Lateral root cap':'LRC','Root cortex':'Cortex',
        'Root endodermis':'Endodermis','Root epidermis':'Epidermis','Root stele':'Stele',
        'Companion cell':'Companion','Phloem pole pericycle':'PPP','Root procambium':'Procambium',
        'Xylem pole pericycle':'XPP'}
CBMAP={**{k:k for k in CLASSES},'Root hair':'Epidermis','Non-hair':'Epidermis',
       **{k:'Stele' for k in ['Pericycle','Companion','Xylem','Phloem','Protoxylem','Metaxylem',
                               'XPP','PPP','Procambium','Phloem parenchyma','Sieve element']},
       'Root cap':'Root cap','Stem cell niche':'Other niche'}
def reader(p,**kw):
    return pd.read_csv(p,keep_default_na=False,**kw)

def kind(v):
    if v in CLASSES:return 'six'
    if v=='Root cap':return 'parent'
    if v in ('Cycle','Transition'):return 'state'
    if not v:return 'missing'
    return 'unmapped'

def classify_sc(row):
    if row.canonical_label:return row.canonical_label
    name=row.Celltype
    if name.endswith(' phase'):return 'Cycle'
    return {'Root cap':'Root cap','Meristematic cell':'Transition','Stem cell niche':'Other niche',
            'Unknow':'Unmapped'}[name]

def roster():
    x=reader(OLD/'dispositions.csv')
    x=x[x.population.isin(['closed','outside_closed_set'])].copy()
    must(len(x)==60324 and x.stable_id.is_unique and (x.population=='closed').sum()==52384,'Roster')
    parts=x.stable_id.str.split('|',expand=True,regex=False)
    x['SRX'],x['library'],x['barcode']=parts[1],parts[2],parts[3]
    x['agi_n']=x.agi_n.astype(int)
    x['agi_umi']=x.agi_umi.astype(int)
    must(x.study.eq(parts[0]).all() and x.Cell.str.split('@@_').str[1].eq(x.barcode).all()
         and x.barcode.str.fullmatch('[ACGT]{16}-[0-9]+').all(),'Identifier identity')
    x['scPlantDB']=[classify_sc(r) for r in x.itertuples()]
    must((x.scPlantDB=='Root cap').sum()==911,'Parent count')
    return x.sort_values('stable_id').reset_index(drop=True)

def cb_join(x):
    target=reader(LEGACY/'results/cohort_audit/focus/id_check.csv').set_index('study')
    all_obs=reader(OLD/'dispositions.csv')
    cfg=read(LEGACY/'configs/datasets.yaml')
    matched=[]
    audit=[]
    mapping=[]
    pairs=[]
    for s in STUDIES:
        p=LABEL/'cellblaster'/(s+'.Celltype.txt')
        spec=next(f for g in cfg['studies'] if g['study']==s for f in g['files'] if f['group']=='labels')
        must(sha(p,'md5')==spec['published_md5'] and sha(p)==read(str(p)+'.receipt.json')['sha256'],s)
        cb=reader(p,sep='\t').rename(columns={'Celltype':'CBraw'})
        cb['study']=s
        must(cb.Cell.is_unique and set(cb.CBraw)<=set(CBMAP),s)
        cb['CellBlaster']=cb.CBraw.map(CBMAP)
        with h5py.File(ROOT/'data/raw'/(s+'.h5ad'),'r') as f:
            obs=pd.DataFrame({'Cell':f['obs/_index'].asstr()[:],'obs':f['obs/Celltype'].asstr()[:],
                              'raw_total':f['obs/nCount_RNA'][:].astype('int64'),'study':s})
        df=all_obs[all_obs.study==s].merge(obs,on=['study','Cell'],validate='1:1')
        must(df.Celltype.eq(df.obs).all() and len(df)==len(obs)==int(target.loc[s,'sc_rows']),s)
        a=cb.merge(df,on=['study','Cell'],validate='1:1')
        must(len(a)==len(cb)==int(target.loc[s,'exact_ID_hits']),s)
        a['sc_alias']=a.obs.replace(RENAME)
        grouped=a.groupby(['study','obs','sc_alias','CBraw']).size().reset_index(name='n')
        pairs.append(grouped)
        z=a.groupby('stable_id').agg(cb_variants=('CBraw','nunique'),cb_rows=('Cell','size'),
                                     exact_cb=('CBraw','first'),label=('CellBlaster','first')).reset_index()
        y=x[x.study==s].merge(z,on='stable_id',how='left',validate='1:1')
        y=y.merge(a[['study','stable_id','Cell','CBraw','raw_total']],on=['study','stable_id','Cell'],
                  how='left',validate='1:1')
        y['direct_copy_hit']=y.CBraw.notna()
        y['CBraw']=y.exact_cb.where(y.cb_variants==1,'').fillna('')
        y['CellBlaster']=y.label.where(y.cb_variants==1,'').fillna('')
        must(len(y)==sum(x.study==s),s)
        matched.append(y.drop(columns=['label','exact_cb']))
        for raw in sorted(set(cb.CBraw)):
            mapping.append(dict(study=s,source='CellBlaster',raw=raw,label=CBMAP[raw],kind=kind(CBMAP[raw])))
        for raw,g in y.groupby('Celltype'):
            label=g.scPlantDB.unique()
            must(len(label)==1,raw)
            mapping.append(dict(study=s,source='scPlantDB',raw=raw,label=label[0],kind=kind(label[0])))
        audit.append(dict(study=s,obs=len(obs),cb_rows=len(cb),exact_obs=len(a),
                          raw_agree=(a.obs==a.CBraw).sum(),alias_agree=(a.sc_alias==a.CBraw).sum(),
                          all_physical_conflicts=int((z.cb_variants>1).sum()),
                          target=len(y),exact_copy_hit=y.direct_copy_hit.sum(),physical_hit=(y.CBraw!='').sum(),
                          target_conflicts=int((y.cb_variants>1).sum()),published_md5=spec['published_md5'],
                          sha256=sha(p)))
    table(DEST/'cb_obs_all.csv',pd.concat(pairs,ignore_index=True))
    table(DEST/'cb_provenance.csv',pd.DataFrame(audit))
    table(DEST/'ontology_base.csv',pd.DataFrame(mapping))
    return pd.concat(matched,ignore_index=True)

def coverage_bias(frame,source,hit):
    """Absolute retention and both sides of the UMI distribution by stratum."""
    f=frame.copy()
    f['hit']=hit
    f['depth_bin']=pd.cut(f.agi_umi,DEPTH,right=False).astype(str)
    result=[]
    for keys in (['study'],['study','library'],['study','population'],['study','scPlantDB'],
                 ['study','depth_bin'],['study','scPlantDB','depth_bin'],['study','library','scPlantDB'],
                 ['study','library','scPlantDB','depth_bin']):
        for name,g in f.groupby(keys,observed=True):
            m=g.hit.to_numpy(dtype=bool)
            u=g.agi_umi.to_numpy()
            rec=dict(source=source,study='all',library='all',population='all',scPlantDB='all',depth_bin='all')
            rec.update(dict(zip(keys,name)))
            rec.update(n=len(g),matched=int(m.sum()),retention=float(m.mean()),missed=int((~m).sum()),
                       median_umi_hit=np.median(u[m]) if m.any() else np.nan,
                       median_umi_miss=np.median(u[~m]) if (~m).any() else np.nan)
            result.append(rec)
    return pd.DataFrame(result)

def stable(lib,barcode):
    must(bool(re.fullmatch('[ACGT]{16}-[0-9]+',barcode)),barcode)
    return '|'.join((lib.study,lib.SRX,lib.physical_library,barcode))

def libraries():
    z=reader(CFG/'scplantdb_libraries.csv').drop_duplicates('SRX')
    return {r.sample:r for r in z.itertuples() if r.study in STUDIES and r.role!='exclude'}

def base():
    x=cb_join(roster())
    table(DEST/'base_cells.csv',x)
    table(DEST/'cb_retention.csv',coverage_bias(x,'CellBlaster',x.CellBlaster!=''))
    print(x.groupby(['study','population']).apply(lambda g:pd.Series({'all':len(g),
           'cb':(g.CellBlaster!='').sum(),'agree':(g.scPlantDB==g.CellBlaster).sum()})))

if __name__=='__main__':
    with single('cb_join',.7):
        base()
