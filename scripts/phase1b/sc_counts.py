"""Count-layer audit for published plant H5AD objects. No model or feature fitting."""
from intake_metadata import *
import numpy as np
import h5py
from scipy.sparse import csr_matrix
import gc
import struct

BASE=NEW/'scplantdb'
DATA=INT/'counts'
AGI=pd.read_csv(ROOT/'configs/agi_features.csv').h5ad_id
INDEX=pd.Index(AGI)
must(len(INDEX)==32241 and INDEX.is_unique,'Canonical AGI list')

def fingerprints(x):
    x.sum_duplicates()
    x.sort_indices()
    out=np.column_stack((x.indices,x.data)).astype('<i4',copy=False)
    return [hashlib.sha256(out[lo:hi].view('u1')).hexdigest() for lo,hi in zip(x.indptr,x.indptr[1:])]

def fetch_column(o,key):
    item=o[key]
    if isinstance(item,h5py.Group):
        categories=item['categories'].asstr()[:]
        codes=item['codes'][:]
        return np.where(codes>=0,categories[codes],'')
    if item.dtype.kind in 'OSU':return item.asstr()[:]
    return item[:]

@contextlib.contextmanager
def archive(s):
    p=BASE/(s+'.h5ad.gz')
    receipt=read(str(p)+'.receipt.json')
    must(sha(p)==receipt['sha256'] and p.stat().st_size==receipt['bytes'],'Archive identity')
    tmp=writable(OUT/'tmp'/(s+'.intake.h5ad'))
    must(not tmp.exists(),'Existing temp file')
    h=hashlib.sha256()
    size=0
    try:
        with gzip.open(p,'rb') as src,tmp.open('xb') as f:
            while b:=src.read(4*2**20):
                must(shutil.disk_usage(ROOT).free>15*G+8*2**20,'Storage reserve')
                h.update(b)
                f.write(b)
                size+=len(b)
        print(now(),'H5AD',s,size,h.hexdigest(),flush=True)
        store(DATA/(s+'_extraction.json'),dict(source=sha(p),size=size,h5ad_sha256=h.hexdigest(),gzip_crc=True))
        with h5py.File(tmp,'r') as f:yield f
    finally:
        if tmp.exists() and tmp.parent==OUT/'tmp' and tmp.name==s+'.intake.h5ad':
            tmp.unlink()

def counts(f,s):
    obs=f['obs']
    raw=f['raw/X']
    genes=f['raw/var/_index'].asstr()[:]
    match=INDEX.get_indexer(genes)
    keep=match>=0
    must(tuple(raw.attrs['shape'])==(len(obs['_index']),len(genes)) and
         raw.attrs['encoding-type']=='csr_matrix','CSR layer')
    keys=['_index','Orig.ident','Celltype','Genotype','Condition','Tissue','Organ','Dataset',
          'nCount_RNA','nFeature_RNA']
    print('Columns',s,list(obs.keys())[:30],flush=True)
    meta=pd.DataFrame({k:fetch_column(obs,k) for k in keys if k in obs})
    meta=meta.rename(columns={'_index':'cell','Orig.ident':'ident','Celltype':'source_label'})
    print('Shape',s,len(meta),len(genes),int(keep.sum()),meta.cell.iloc[0],meta.cell.iloc[-1],flush=True)
    must(meta.cell.is_unique and meta.Dataset.eq(s).all(),'Dataset or cell identifier')
    cols=['ident','Genotype','Condition','Tissue','Organ']
    groups=meta.groupby(cols,dropna=False).size().reset_index(name='n')
    print(groups.to_string(index=False)[:2400],flush=True)
    table(DATA/(s+'_obs.csv'),groups)
    data=raw['data']
    ix=raw['indices']
    starts=raw['indptr'][:].astype('int64')
    must(starts[0]==0 and starts[-1]==len(data)==len(ix) and (np.diff(starts)>0).all(),'CSR structure')
    n=np.zeros(len(meta),dtype='int32')
    total=np.zeros(len(meta),dtype='int64')
    sums=np.zeros(len(meta),dtype='int64')
    sig=[]
    maxcount=0
    for i in range(0,len(meta),512):
        e=min(i+512,len(meta))
        sl=slice(starts[i],starts[e])
        ptr=starts[i:e+1]-starts[i]
        vals=data[sl]
        js=ix[sl]
        must(js.min()>=0 and js.max()<len(genes) and (vals>0).all() and vals.max()<2**31 and
             np.array_equal(vals,vals.astype('int32')),'Noninteger or invalid count')
        maxcount=max(maxcount,int(vals.max()))
        sums[i:e]=np.add.reduceat(vals,ptr[:-1],dtype=np.int64)
        a=match[js].astype('int32')
        v=vals.astype('int32')
        v[a<0]=0
        a[a<0]=0
        x=csr_matrix((v,a,ptr),shape=(e-i,32241))
        x.eliminate_zeros()
        sig.extend(fingerprints(x))
        n[i:e]=x.getnnz(axis=1)
        total[i:e]=x.sum(axis=1,dtype=np.int64).A1
        if i and i%32768==0:print(now(),s,i,'of',len(meta),info(),flush=True)
    must(np.array_equal(sums,meta.nCount_RNA) and np.array_equal(np.diff(starts),meta.nFeature_RNA),
         'Raw matrix does not agree with its metadata')
    meta['agi_n'],meta['agi_umi'],meta['profile_sha256']=n,total,sig
    meta['qc']=(n>=200)&(total>0)
    stats=dict(study=s,n=len(meta),raw_entries=len(data),raw_n_genes=len(genes),agi_matched=int(keep.sum()),
         unique_agi=int(len(set(match[keep]))),agi_row_fraction=keep.mean(),
         agi_coverage=len(set(match[keep]))/32241,total_umi=sums.sum(),agi_umi=total.sum(),
         agi_umi_fraction=total.sum()/sums.sum(),nonnegative_integer=True,raw_max=maxcount,
         names_sha256=hashlib.sha256('\n'.join(genes).encode()).hexdigest(),
         profile_duplicates=meta.profile_sha256.duplicated().sum(),qc=int(meta.qc.sum()),
         raw_source='raw/X',obs_summary_verified=True)
    return meta,stats

def run(s):
    must(s not in STUDIES,'Old cohort excluded from intake')
    path=DATA/(s+'_audit.json')
    if path.exists():
        check(read(path)['sha256'])
        print('Verified',s)
        return
    with archive(s) as f:
        frame,stats=counts(f,s)
    rows=DATA/(s+'_cells.csv')
    table(rows,frame)
    stats['sha256']=hashes([rows,DATA/(s+'_obs.csv'),DATA/(s+'_extraction.json'),BASE/(s+'.h5ad.gz'),
                            ROOT/'configs/agi_features.csv',CODE/'sc_counts.py'])
    store(path,stats)
    print({k:v for k,v in stats.items() if k!='sha256'},flush=True)
    gc.collect()

if __name__=='__main__':
    with single('sc_counts',.5):
        for s in sys.argv[1:]:run(s)
