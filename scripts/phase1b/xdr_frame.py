"""Decode ordinary R XDR data-frame columns and stored row names. No R code evaluation."""
from local import must
import numpy as np
import struct
import re

class XDR:
    def __init__(self,buf,start):
        self.buf=buf
        self.pos=start
    def integer(self):
        self.pos+=4
        return struct.unpack_from('>i',self.buf,self.pos-4)[0]
    def peek(self):return struct.unpack_from('>I',self.buf,self.pos)[0]
    def char(self):
        flag=self.integer()
        must(flag&255==9,('CHARSXP',self.pos,hex(flag)))
        n=self.integer()
        if n==-1:return None
        must(0<=n<500000,'String length')
        self.pos+=n
        return self.buf[self.pos-n:self.pos].decode('utf8')
    def symbol(self):
        k=self.integer()
        if k&255==255:return '#'+str(k>>8 if k>>8 else self.integer())
        must(k&255==1,('Symbol',self.pos,k))
        return self.char()
    def attrs(self,depth):
        out={}
        for _ in range(512):
            tag=self.integer()
            if tag==254:return out
            must(tag&255==2 and tag&1024,('Pairlist',self.pos,tag))
            key=self.symbol()
            out[key]=self.obj(depth+1)
        raise ValueError('Too many attributes')
    def obj(self,depth=0):
        must(depth<24,('Depth',depth))
        val=self.integer()
        k=val&255
        if k==254:return (k,None,{})
        if k in (1,255):
            self.pos-=4
            return k,self.symbol(),{}
        if k==2:
            if val&512:self.attrs(depth)
            if val&1024:self.symbol()
            a=self.obj(depth+1)
            b=self.obj(depth+1)
            return k,(a,b),{}
        if k==238:
            info=self.obj(depth+1)
            state=self.obj(depth+1)
            attrs=self.attrs(depth)
            must(info[0]==2 and state[0]==2,('ALTREP',self.pos,info[0],state[0]))
            tag,raw,inner=state[1][0]
            return tag,raw,{**inner,**attrs}
        n=self.integer()
        must(k in [10,13,14,16,19,24] and 0<=n<5000000,('XDR type or length',self.pos,val,k,n))
        if k in [10,13,14,24]:
            typ={10:'>i4',13:'>i4',14:'>f8',24:'u1'}[k]
            a=np.frombuffer(self.buf,typ,n,self.pos)
            self.pos+=a.nbytes
        elif k==16:
            a=[self.char() for _ in range(n)]
        else:
            a=[self.obj(depth+1) for _ in range(n)]
        attrs=self.attrs(depth) if val&512 else {}
        return k,a,attrs
    def frame(self):
        k,x,attr=self.obj()
        must(k==19 and len(x)>0,'Expected data frame')
        n=len(x[0][1])
        fields=[v for t,v,_ in attr.values() if t==16 and len(v)==len(x)]
        idx=[v for t,v,_ in attr.values() if t==16 and len(v)==n]
        must(len(fields)==len(idx)==1 and len(set(idx[0]))==n and len(set(fields[0]))==len(x),
             ('Row names or field names',n,[(k,t,len(v)) for k,(t,v,_) in attr.items()]))
        return dict(zip(fields[0],x)),idx[0]

def values(column):
    k,x,attr=column
    if k==13 and any(t==16 and 'factor' in v for t,v,_ in attr.values()):
        vals=[v for t,v,_ in attr.values() if t==16 and 'factor' not in v and len(v)!=len(x)]
        must(len(vals)==1 and all(i==-2147483648 or 0<i<=len(vals[0]) for i in x),'Invalid levels')
        return [vals[0][i-1] if i>0 else None for i in x]
    if isinstance(x,np.ndarray):return x.astype(x.dtype.newbyteorder('='))
    return x

def locations(buf,n):
    return [p.start() for p in re.finditer(b'\x00\x00\x03\x13....\x00..[\x0a\x0d\x0e\x10]'+
                re.escape(struct.pack('>i',n)),buf,re.DOTALL)]

if __name__=='__main__':
    from local import OUT
    import sys
    from collections import Counter
    p=OUT/'tmp'/'atlas_meta_section.bin'
    buf=p.read_bytes()
    print('Data frames',locations(buf,110427)[:15])
    for key in (b'meta.data',b'celltype.anno',b'orig.ident',b'active.assay',b'active.ident'):
        pos=buf.find(key)
        print(key,pos,buf[max(0,pos-28):pos+68] if pos>=0 else None)
    for pos in locations(buf,110427)[:3]:
        dec=XDR(buf,pos)
        data,names=dec.frame()
        print('Fields',list(data),'ID',names[:2],names[-2:],'end',dec.pos)
        for key in ['orig.ident','celltype.anno']:
            print(key,Counter(values(data[key])))
        del data
