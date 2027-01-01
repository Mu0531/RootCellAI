"""Read sparse counts and metadata slots only from large public supplementary objects."""
from geo_ranges import *
from atlas_stream import interval,double
from xdr_frame import XDR,values
from intake_metadata import INT
import numpy as np
import pandas as pd
import struct
import io

RANGES=NEW/'ranges'
RES=INT/'reserves'
FILES={'GSE300264':'GSE300264_merged_seurat.rds','GSE198394':'GSE198394_col_final.rds.gz',
       'GSE262840':'GSE262840_rc.integrated_18S_WT_cell_cycle_seu4_all_genes_20230907.rds.gz'}

def findslots(paths,series,save=False,skip=0):
    terms=[b'meta.data',b'active.assay',b'orig.ident',b'seurat_clusters',b'reductions',b'celltype',
           b'graphs',b'active.ident',b'counts',b'Dimnames',b'var.features',b'meta.features',b'genotype',
           b'Genotype',b'Souporcell',b'Col-0',b'sc_215',b'Trichoblast',b'Endodermis',b'Columella',b'doublet']
    marks={}
    tail=b''
    offset=0
    first=b''
    prev=b''
    tags=[]
    payload=writable(OUT/'tmp'/(series+'_extract.bin'))
    with (payload.open('wb') if save else contextlib.nullcontext()) as target:
        for raw in double(paths,skip=skip,nested=series!='GSE300264'):
            if not first:first=raw[:40]
            z=tail+raw
            for t in terms:
                if t.decode() not in marks and t in z:marks[t.decode()]=offset-len(tail)+z.index(t)
            if len(tags)<6:
                s=re.findall(br'\x04\x00\x09\x00\x00\x00[\x03-\x3f]([a-zA-Z_0-9.:-]{3,60})',raw)
                if s:tags.append((offset,s[0],s[-1]))
            if target:
                must(offset<900*M and shutil.disk_usage(ROOT).free>15*G+100*M,'Scratch budget')
                target.write(raw)
            offset+=len(raw)
            tail=raw[-96:]
            prev=raw[:80]
    print(series,'raw bytes',offset,'tokens',marks,'labels',str(tags)[:290],'first',first.hex()[:32],flush=True)
    return marks

def diagnose(series,near,far):
    path=part(FILES[series],near*M,(far-near)*M,RANGES)
    try:
        ret=findslots([path],series)
        store(RES/(series+f'_{near}-{far}.json'),dict(first=near,last=far,tokens=ret,path=hashes([path])))
    except ValueError as e:
        if 'suffix' in str(e) or 'interior' in str(e):print('Longer range required',series,near,far,e,flush=True)
        else:raise

def extract(series,near,far):
    paths=interval(near,far,FILES[series],RANGES)
    slots=findslots(paths,series,True)
    b=(OUT/'tmp'/(series+'_extract.bin')).read_bytes()
    must('meta.data' in slots,'Missing metadata slot')
    pos=slots['meta.data']+9
    r=XDR(b,pos)
    try:
        frame,ids=r.frame()
    except Exception as e:
        print(repr(e),r.pos,b[r.pos-18:r.pos+54])
        raise
    print(series,len(frame),len(ids),list(frame)[:115],flush=True)
    k=[c for c,v in frame.items() if len(v[1])==len(ids)]
    print('Simple columns',len(k),'of',len(frame))
    sample=pd.DataFrame({'cell':ids})
    for c in k:
        if c=='cell':col='cell_meta'
        else:col=c
        try:sample[col]=values(frame[c])
        except (ValueError,TypeError) as e:print('Excluded',c,str(e))
    meta_file=RES/(series+'_meta.csv')
    table(meta_file,sample)
    print(sample.iloc[:1,:9].to_string(index=False))
    store(RES/(series+'_meta.json'),dict(series=series,rows=len(ids),fields=list(frame),
       at=pos,end=r.pos,source=hashes(paths),frame_sha256=hashlib.sha256(b[pos:r.pos]).hexdigest(),
       processed=hashes([meta_file]),near=near,far=far))

if __name__=='__main__':
    with single('reserve_slots',1.1):
        for s in sys.argv[1:]:
            a,near,far,*output=s.split(':')
            if output:extract(a,int(near),int(far))
            else:diagnose(a,int(near),int(far))
