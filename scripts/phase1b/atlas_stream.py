"""Inspect publicly downloadable RDS metadata, retaining only requested intervals."""
from geo_ranges import *
from gzip_sections import chunks
import struct
import hashlib
import os
import numpy as np

def paths_for(name=ATLAS,folder=DIR):
    intervals=[]
    for rec in folder.glob(name+'.*.bin.receipt.json'):
        d=read(rec)
        if not d['first']:continue
        p=ROOT/d['file']
        must(sha(p)==d['sha256'],'Transfer mismatch')
        intervals.append((d['source_bytes']-1-d['last'],d['source_bytes']-d['first'],p))
    return sorted(intervals)

def interval(near,far,name=ATLAS,folder=DIR):
    paths=[]
    offset=near*M
    for start,end,p in paths_for(name,folder):
        if start==offset and end<=far*M:
            paths.insert(0,p)
            offset=end
        if offset==far*M:break
    must(offset==far*M and paths,('Missing intervals',offset,far*M))
    return paths

def double(paths,skip=0,nested=True):
    if not nested:
        yield from chunks(paths,skip=skip)
        return
    tmp=writable(OUT/'tmp'/('atlas-'+str(os.getpid())+'.inner'))
    try:
        with tmp.open('wb') as f:
            for raw in chunks(paths,skip=skip):
                f.write(raw)
                must(shutil.disk_usage(ROOT).free>15*G+2*M,'Disk budget')
        yield from chunks([tmp],skip=skip)
    finally:
        if tmp.exists():tmp.unlink()

def strings(x):
    return re.findall(br'[\x00\x04]\x00\x09\x00\x00\x00[\x02-\x50]([a-zA-Z_0-9.:/ \-\[\]]{2,80})',x)

TOKENS=(b'meta.data',b'orig.ident',b'celltype.anno',b'Rad.cor',b'active.assay',b'active.ident',
        b'graphs',b'neighbors',b'reductions',b'project.name',b'commands',b'tools',b'images',
        b'RNA_snn',b'SCT_snn',b'meta.features',b'scale.data',b'var.features',b'integrated_snn',
        b'sc_12',b'pp1',b'dc1',b'dc2',b'Endodermis')
def describe(paths,outfile=None,skip=0,nested=True):
    offset=0
    tokens={}
    head=b''
    tail=b''
    ids=[]
    examples=[]
    target=writable(outfile).open('wb') if outfile else None
    h=hashlib.sha256()
    try:
        for i,raw in enumerate(double(paths,skip,nested)):
            if not raw:continue
            if not head:head=raw[:48]
            x=tail+raw
            for k in TOKENS:
                if k.decode() not in tokens:
                    pos=x.find(k)
                    if pos>=0:tokens[k.decode()]=offset-len(tail)+pos
            if len(ids)<6:
                z=strings(raw)
                if z:ids.append((offset,z[:3],z[-2:]))
            if len(examples)<12 and (not examples or offset-examples[-1][0]>8*M):
                examples.append((offset,raw[:20].hex(),raw.count(0)/len(raw)))
            if target:
                must(offset<2*G and shutil.disk_usage(ROOT).free>15*G+10*M,'Section size limit')
                target.write(raw)
            h.update(raw)
            offset+=len(raw)
            tail=raw[-128:]
    finally:
        if target:target.close()
    print('Decoded from',paths[0].name,'to',paths[-1].name,offset,'B',head.hex(),tail[-32:].hex())
    print('Tokens',tokens)
    print('Strings',str(ids)[:580])
    print('Checks',examples[:8])
    return dict(bytes=offset,sha256=h.hexdigest(),tokens=tokens,parts=hashes(paths),skip=skip)

def scan(near,far,name=ATLAS,folder=DIR):
    q=part(name,near*M,(far-near)*M,folder)
    meta=describe([q])
    store(OUT/'ranges'/(q.name+'.json'),meta)

if __name__=='__main__':
    with single('atlas_stream',.5):
        for pair in sys.argv[1:]:
            near,far=map(int,pair.split('-'))
            scan(near,far)
