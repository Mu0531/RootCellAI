"""Locate RDS data frame boundaries; no estimation on any scientific data."""
from atlas_stream import *
import re

def inspect_range(a,b):
    raw=part(ATLAS,a*M,(b-a)*M)
    parts=[]
    for x in double([raw]):
        parts.append(x)
        if len(parts)>160:break
    x=b''.join(parts)
    del parts
    ident=re.findall(b'[ACGT]{16}_[0-9]+',x)
    tags={k.decode():x.find(k) for k in TOKENS if x.find(k)>=0 and (len(k)>4 or x.count(k)>2)}
    strings=re.findall(b'\x04\x00\x09\x00\x00\x00[\x03-\x20]([A-Za-z0-9._-]{3,40})',x)
    n_rds=x.count(struct.pack('>i',110427))
    dtype='other'
    quantiles=[]
    if len(x)>64:
        for off in range(8):
            v=np.frombuffer(x,dtype='>f8',offset=off,count=min(10000,(len(x)-off)//8))
            if np.mean((abs(v)>1e-7)&(abs(v)<1e7))>.95:
                dtype='double'
                quantiles=[round(float(i),4) for i in np.quantile(v,[.01,.5,.99])]
                break
    print(now(),a,b,len(x),tags,'ids',len(ident),'n',n_rds,'txt',str(strings[:2]+strings[-2:])[:125],
          'zero',round(x.count(0)/len(x),3),dtype,quantiles,flush=True)
    return len(ident),n_rds,tags

if __name__=='__main__':
    with single('atlas_locate',.6):
        for spec in sys.argv[1:]:
            a,b=map(int,spec.split('-'))
            try:
                inspect_range(a,b)
            except ValueError as exc:
                if 'suffix' in str(exc) or 'interior' in str(exc):
                    print('Need larger window for',a,b,str(exc))
                else:raise
