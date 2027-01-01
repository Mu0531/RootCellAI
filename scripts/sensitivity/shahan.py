"""Independent extraction and published-table checks for the reused atlas libraries."""
from atlas_stream import interval,double
from xdr_frame import XDR,values,locations
from labels import *
from appendix_io import Sheets
from biff import Workbook
from itertools import islice
import gc

AT=DEST/'atlas'
S2=LABEL/'appendix/NIHMS1780093-supplement-1.xlsx'
S3=LABEL/'appendix/NIHMS1780093-supplement-2.xls'
REUSED={'pp1':'GSM3490689','dc1':'GSM3511858','dc2':'GSM3511859'}
MAPPING={'Columella':'Columella','Lateral Root Cap':'LRC','Atrichoblast':'Epidermis',
         'Trichoblast':'Epidermis','Quiescent Center':'Other niche','Cortex':'Cortex','Endodermis':'Endodermis',
         **{k:'Stele' for k in ['Metaphloem & Companion Cell','Protophloem','Procambium',
                                'Xylem Pole Pericycle','Phloem Pole Pericycle','Protoxylem','Metaxylem']}}

def get_frame():
    rec=read(OUT/'ranges/atlas_meta_section.json')
    check(rec['parts'])
    p=OUT/'tmp/atlas_meta_section.bin'
    if not p.is_file():
        with p.open('wb') as f:
            for b in double(interval(96,164)):f.write(b)
    must(rec['sha256']==sha(p),'Section drift')
    b=p.read_bytes()
    pts=locations(b,110427)
    must(len(pts)==1 and pts[0]==b.index(b'meta.data')+9,'Metadata slot')
    dec=XDR(b,pts[0])
    data,names=dec.frame()
    section=b[pts[0]:dec.pos]
    must(len(data)==96 and len(names)==len(set(names))==110427 and b[dec.pos+16:dec.pos+28]==b'active.assay',
         'Seurat frame end')
    col=data['celltype.anno']
    must(any(t==16 and v==names for t,v,o in col[2].values()),'Factor name alignment')
    frame=pd.DataFrame({'atlas_id':names,'library':[str(k) for k in values(data['orig.ident'])],
              'label':values(col),'umi':values(data['nCount_RNA']),'detected':values(data['nFeature_RNA'])})
    must(set(frame.label)==set(MAPPING),'Unknown tissue')
    frame['canonical']=frame.label.map(MAPPING)
    must(np.all(frame.umi.astype('int64')==frame.umi),'Integer atlas counts')
    frame['umi']=frame.umi.astype('int64')
    meta=dict(rows=len(frame),fields=len(data),section_length=len(section),field_names=list(data),
              metadata_sha256=hashlib.sha256(section).hexdigest(),decoded_start=pts[0],decoded_end=dec.pos)
    del data,col,b,dec
    gc.collect()
    # Decode with a different interior synchronization point, then compare the entire frame.
    buf=b''.join(double(interval(96,164),skip=512*1024))
    alt=buf.index(b'meta.data')+9
    must(buf[alt:alt+len(section)]==section,'Independent extraction drift')
    meta['second_sync_frame_identical']=True
    return frame,meta

def validate_atlas(df):
    raw=df.atlas_id.str.extract(r'^([ACGT]{16})_([0-9]+)$')
    must(not raw.isna().any().any(),'Atlas ID format')
    df['umi_barcode']=raw[0]
    df['suffix']=raw[1]
    code=df[['library','suffix']].drop_duplicates()
    must(code.library.is_unique and code.suffix.is_unique and len(code)==16,'Library suffix bijection')
    must(not df.duplicated(['library','umi_barcode']).any(),'Duplicate barcode')
    table(AT/'library_suffix.csv',code)
    stats=Sheets(S2)
    matrix=list(stats.rows('D) # cells per cell type'))
    published=pd.DataFrame([r[1:] for r in matrix[2:]],index=[r[0] for r in matrix[2:]],
                           columns=matrix[1][1:]).replace('',0).astype(int)
    actual=pd.crosstab(df.library,df.label)
    expected=published.loc[actual.index,actual.columns]
    must(actual.shape==expected.shape==(16,14) and np.array_equal(actual,expected),'S2D sample-by-tissue counts')
    table(AT/'s2d_checked.csv',actual.reset_index())
    workbook=Workbook(S3)
    records=workbook.rows('A) atlas_meta_data')
    next(records)
    columns=next(records)
    idx=[columns.index(k) for k in ('cell_barcode_id','orig.ident','celltype.anno','nCount_RNA','nFeature_RNA')]
    values_xls=pd.DataFrame([[r[i] for i in idx] for r in records],columns=['atlas_id','library','label','umi','detected'])
    x=values_xls.merge(df,on=['atlas_id','library'],validate='1:1',suffixes=('_xls','_geo'))
    must(len(x)==len(values_xls)==65534 and not (set(REUSED)&set(values_xls.library)),'XLS truncation')
    match={k:int((x[k+'_xls']==x[k+'_geo']).sum()) for k in ('label','umi','detected')}
    print('GEO vs XLS keyed cross-check',match,flush=True)
    mismatch=x[x.label_xls!=x.label_geo]
    table(AT/'s3_discrepancies.csv',mismatch)
    print('Discordant S3 label(s)',mismatch[['library','label_xls','label_geo']].to_dict('records'))
    must(match=={'label':65533,'umi':65534,'detected':65534} and
         len(mismatch)==1 and not set(mismatch.library)&set(REUSED),'Unexpected S3 disagreement')
    return match

def key_frame(df):
    geo=gzip.open(GEO/'GSE152766_family.soft.gz','rt',encoding='latin1').read()
    base=reader(DEST/'core_cells.csv')
    rows=[]
    for sample,gsm in REUSED.items():
        lib=libraries()[gsm]
        must(gsm+', WT Arabidopsis root cells - '+sample in geo and
             'Reanalysis of: '+gsm in geo,'GEO provenance')
        original=base[(base.study==lib.study)&(base.SRX==lib.SRX)&(base.library==lib.physical_library)]
        must(len(original)>0 and original.barcode.str.fullmatch('[ACGT]{16}-1').all(),'Unknown local GEM')
        sub=df.loc[df.library==sample].copy()
        sub['stable_id']=[stable(lib,x+'-1') for x in sub.umi_barcode]
        sub['GSM']=gsm
        sub['SRX']=lib.SRX
        sub['study']=lib.study
        runs=reader(LABEL/('ena/'+lib.study+'.tsv'),sep='\t')
        ids=runs[runs.experiment_accession==lib.SRX]
        must(len(ids)>0 and ids.experiment_title.str.contains(gsm).all(),'Old identifiers')
        sub['runs']='|'.join(sorted(ids.run_accession))
        rows.append(sub)
    return pd.concat(rows,ignore_index=True)

def main():
    z,meta=get_frame()
    print(now(),'Metadata retrieved',meta['rows'],flush=True)
    meta['keyed_xls_matches']=validate_atlas(z)
    meta['s2d_groups_verified']=224
    reuse=key_frame(z)
    must(reuse.stable_id.is_unique and len(reuse)==14328,'Reuse scope')
    table(AT/'metadata.csv',z)
    table(AT/'reuse.csv',reuse)
    meta.update(reuse=len(reuse),inputs=hashes([CODE/'shahan.py',CODE/'xdr_frame.py',CODE/'atlas_stream.py',
           CODE/'gzip_sections.py',CODE/'biff.py',S2,S3,OUT/'ranges/atlas_meta_section.json',
           GEO/'GSE152766_family.soft.gz',LABEL/'ena/PRJNA640389.tsv']),
           outputs=hashes([AT/k for k in ('metadata.csv','library_suffix.csv','reuse.csv','s2d_checked.csv',
                                          's3_discrepancies.csv')]))
    store(AT/'audit.json',meta)
    print(reuse.groupby(['study','library','GSM']).size())

if __name__=='__main__':
    with single('shahan_extract',1.8):main()
