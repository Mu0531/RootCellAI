"""Read the public sparse R matrix without fitting, projecting or normalizing cells."""
from sc_counts import *
from contextlib import ExitStack
import zlib

P=NEW/'geo/GSE225118_Arabidopsis_Cells_Nuclei_expression_Matrix_raw_counts.RData.gz'
META=NEW/'geo/GSE225118_Meta_data_Arabidopsis_Cells_Nuclei.csv.gz'
GU=INT/'Guillotin'
MAP={'0_Young_Columella':'Columella','14_Columella':'Columella',
     '6_LRC':'LRC','7_Young_LRC':'LRC','20_Cortex':'Cortex','21_endodermis':'Endodermis',
     '5_Atrichoblast':'Epidermis','13_Trichoblast':'Epidermis','10_Pericycle':'Stele','17_Stele':'Stele'}
OTHER={'11_18_Endocortex':'ambiguous','16_Undertermided':'unmapped','1_3_G2MphaseCells':'cycle',
       '2_12_15_19_Initials_Epidermis':'initial','4_To_determined':'unmapped','8_Initials_QC':'niche',
       '9_Columella_LRC_Indertermined':'parent'}

class Stream:
    def __init__(self,reader):
        self.f=reader
    def need(self,n):
        d=self.f.read(n)
        must(len(d)==n,('Short read',n,len(d)))
        return d
    def num(self):
        return struct.unpack('>i',self.need(4))[0]
    def char(self):
        flag=self.num()
        n=self.num()
        must((flag&255)==9 and 0<=n<=10000,('Expected character',flag,n))
        return self.need(n).decode('utf8')
    def slot(self,key):
        tag=self.num()
        symbol=self.num()
        must(tag==1026 and symbol==1,(key,tag,symbol))
        must(self.char()==key,'Wrong key '+key)
    def array(self,k):
        tp,n=self.num(),self.num()
        must((tp&255)==k and 0<=n<1000000000,('Expected type',k,tp,n))
        if k==16:return [self.char() for _ in range(n)]
        return np.frombuffer(self.need(n*4),dtype='>i4')
    def matrix(self):
        self.slot('i')
        i=self.array(13)
        self.slot('p')
        p=self.array(13).astype('int64')
        self.slot('Dim')
        dim=self.array(13)
        self.slot('Dimnames')
        t,n=self.num(),self.num()
        must((t&255)==19 and n==2,(t,n))
        rn,cn=self.array(16),self.array(16)
        must(len(rn)==dim[0] and len(cn)==dim[1]==len(p)-1 and int(p[-1])==len(i) and
             p[0]==0 and (np.diff(p)>0).all() and min(dim)>0 and len(cn)==len(set(cn)),dim)
        self.slot('x')
        t,n=self.num(),self.num()
        must(t==14 and n==len(i),('Real matrix',t,n))
        return i,p,rn,cn

def read_counts(r,s):
    i,p,genes,cells=r.matrix()
    print(now(),s,len(i),len(genes),len(cells),genes[:3],cells[:1],flush=True)
    loc=INDEX.get_indexer(genes)
    matched=loc>=0
    must(len(set(loc[matched]))>1000,'No AGI alignment')
    full=[]
    sig=[]
    sums=[]
    detect=[]
    maxcount=0
    for lo in range(0,len(cells),128):
        hi=min(len(cells),lo+128)
        a,b=int(p[lo]),int(p[hi])
        data=np.frombuffer(r.need((b-a)*8),dtype='>f8')
        must(np.isfinite(data).all() and np.all(data>0) and np.max(data)<2**31 and
             np.array_equal(data,data.astype('int32')),'Non-UMI')
        maxcount=max(maxcount,int(data.max()))
        ptr=p[lo:hi+1]-a
        idx=i[a:b]
        must(idx.min()>=0 and idx.max()<len(genes),'Gene indices')
        full.extend(np.add.reduceat(data,ptr[:-1],dtype='int64'))
        col=loc[idx].astype('int32')
        v=data.astype('int32')
        v[col<0]=0
        col[col<0]=0
        x=csr_matrix((v,col,ptr),shape=(hi-lo,len(INDEX)))
        x.eliminate_zeros()
        sig.extend(fingerprints(x))
        sums.extend(x.sum(1,dtype=np.int64).A1)
        detect.extend(x.getnnz(1))
    f=pd.DataFrame(dict(cell=cells,profile_sha256=sig,agi_n=detect,agi_umi=sums,
                          matrix_umi=full,matrix_n=np.diff(p)))
    summary=dict(nonzeros=len(i),integer=True,feature_n=len(genes),n_agi=int(matched.sum()),
           agi_fraction=matched.mean(),canonical_agi=len(set(loc[matched])),agi_coverage=len(set(loc[matched]))/32241,
           n_cells=len(cells),max_umi=maxcount,umi_fraction=int(f.agi_umi.sum())/int(f.matrix_umi.sum()))
    return f,summary,genes

def main():
    for source in [P,META]:must(sha(source)==read(str(source)+'.receipt.json')['sha256'],'Source receipt')
    with gzip.open(P,'rb') as outer,gzip.GzipFile(fileobj=outer,mode='rb') as stream:
        r=Stream(stream)
        must(r.need(7)==b'RDX3\nX\n','R serialized format')
        must(r.num()==3,'Version')
        r.need(8)
        enc=r.need(r.num())
        r.slot('Arabidopsis_Cells_Nuclei_expression_Matrix_raw_counts')
        must(r.num()==0x10319,'S4 matrix')
        frame,stats,genes=read_counts(r,'GSE225118')
        tail=stream.read()
        must(b'dgCMatrix' in tail and len(tail)<1e5,'Matrix class')
    y=pd.read_csv(META,keep_default_na=False).rename(columns={'Unnamed: 0':'cell',
                    'orig.ident':'library','orig.ident2':'modality','Annotation':'source_label'})
    must(set(frame.cell)==set(y.cell) and len(y)==33875,'GEO column identity')
    z=frame.merge(y,on='cell',validate='1:1')
    must(z.nCount_RNA.eq(z.matrix_umi).all() and z.nFeature_RNA.eq(z.matrix_n).all(),'Raw verification')
    must(set(z.source_label)==set(MAP)|set(OTHER),'Annotation vocabulary')
    z['tissue']=z.source_label.map(MAP).fillna('')
    z['category']=z.source_label.map(OTHER).fillna('six')
    z['qc']=(z.agi_n>=200)&(z.agi_umi>0)
    z['suffix']=z.cell.str.split('_').str[-1]
    z['barcode']=z.cell.str.extract(r'([ACGT]{16}(?:_[123])?)_[0-9]+$',expand=False)
    for j in (1,2,3):
        g=z[z.library==f'Nuclei_{j}']
        must(g.cell.str.fullmatch('[ACGT]{16}_'+str(j)+'_'+str(8+j)).all(),'Nuclear suffix')
    must(z.barcode.notna().all() and z.cell.is_unique,'Full barcode')
    z['cell_key']='SRP422815|'+z.library+'|'+z.cell
    z['core']=z.barcode.str[:16]
    z['duplicated_profile']=z.duplicated(['library','barcode','profile_sha256'],keep=False)
    group=z.groupby(['library','barcode','profile_sha256'])
    z['conflict']=group.source_label.transform('nunique')>1
    z['technical_copy']=z.cell!=group.cell.transform('min')
    z['after_dedup']=~(z.conflict|z.technical_copy)
    table(GU/'cells.csv',z)
    report=z.groupby(['modality','library','suffix']).agg(n=('cell','size'),qc=('qc','sum'),
                supported=('tissue',lambda g:(g!='').sum()),duplicated_profile=('duplicated_profile','sum'),
                conflict=('conflict','sum'),after_dedup=('after_dedup','sum'),umi=('matrix_umi','median'),
                agi_umi=('agi_umi','median'),median_agi_n=('agi_n','median')).reset_index()
    print(report.to_string(index=False))
    table(GU/'libraries.csv',report)
    allrows=[]
    for modality,g in z.groupby('modality'):
        for step,take in [('as_posted',g.qc),('dedup',g.qc&g.after_dedup),
                          ('unambiguous_libraries',g.qc&~g.library.isin(['ctr1','ical1']))]:
            u=g[take]
            allrows.append(dict(modality=modality,scope=step,n=len(u),n_six=(u.tissue!='').sum(),
                **{k:(u.tissue==k).sum() for k in CLASSES},ambiguous=(u.tissue=='').sum()))
    print(pd.DataFrame(allrows).to_string(index=False))
    table(GU/'support.csv',pd.DataFrame(allrows))
    table(GU/'ontology.csv',z[['source_label','category','tissue']].drop_duplicates().sort_values('source_label'))
    table(GU/'genes.csv',pd.DataFrame({'source':genes,'matched':INDEX.get_indexer(genes)>=0}))
    store(GU/'counts_audit.json',dict(**stats,sha256=hashes([P,META,CODE/'guillotin.py',
                   CODE/'sc_counts.py',*GU.glob('*.csv')]),independent_link='complete matrix column identifier',
                   paired_authorized=False,modality_comparison=False))
    print(stats)

if __name__=='__main__':
    with single('guillotin_counts',1.2):main()
