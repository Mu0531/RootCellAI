"""Read ordinary BIFF8 worksheet values from the public atlas supplement only."""
import struct
from itertools import groupby
from local import must

def u16(b,i=0):
    return struct.unpack_from('<H',b,i)[0]

def u32(b,i=0):
    return struct.unpack_from('<I',b,i)[0]

def payload(path):
    b=path.read_bytes()
    must(b[:8].hex()=='d0cf11e0a1b11ae1' and u16(b,30)==9,'Expected compound document v3')
    def sector(k):
        must(0<=k<len(b)//512-1,'Sector bounds')
        return b[(k+1)*512:(k+2)*512]
    fat=list(struct.unpack_from('<109I',b,76))
    k=u32(b,68)
    for _ in range(u32(b,72)):
        fields=struct.unpack('<128I',sector(k))
        k=fields[-1]
        fat.extend(fields[:-1])
    links=[]
    for k in fat[:u32(b,44)]:
        links.extend(struct.unpack('<128I',sector(k)))
    def chain(k):
        seen=set()
        while k!=0xfffffffe:
            must(k not in seen and k<len(links),'Circular chain')
            seen.add(k)
            yield sector(k)
            k=links[k]
    directory=b''.join(chain(u32(b,48)))
    for i in range(0,len(directory),128):
        name=directory[i:i+u16(directory,i+64)].decode('utf-16-le').rstrip('\0')
        if name=='Workbook':
            size=u32(directory,i+120)
            must(size>=4096,'Small streams unsupported')
            body=b''.join(chain(u32(directory,i+116)))[:size]
            must(len(body)==size,'Workbook size')
            return body
    raise ValueError('Missing workbook')

def packets(b,start=0):
    i=start
    while i+4<=len(b):
        op,n=struct.unpack_from('<HH',b,i)
        must(i+4+n<=len(b),'Bad BIFF length')
        yield op,b[i+4:i+4+n]
        if op==0x0a:break
        i+=4+n

def strings(records):
    it=iter(records)
    b=next(it)
    count=u32(b,4)
    pos=8
    def read(n):
        nonlocal pos,b
        res=b''
        while n:
            if pos==len(b):b,pos=next(it),0
            take=min(n,len(b)-pos)
            res+=b[pos:pos+take]
            n-=take
            pos+=take
        return res
    for _ in range(count):
        n,flags=struct.unpack('<HB',read(3))
        runs=u16(read(2)) if flags&8 else 0
        ext=u32(read(4)) if flags&4 else 0
        s=''
        while n:
            if pos==len(b):
                b=next(it)
                flags=b[0]
                pos=1
            w=1+(flags&1)
            take=min(n,(len(b)-pos)//w)
            must(take>0,'String continuation')
            s+=read(w*take).decode('utf-16-le' if w==2 else 'latin-1')
            n-=take
        read(4*runs+ext)
        yield s

def rk(v):
    x=(struct.unpack('<i',struct.pack('<I',v))[0]>>2 if v&2 else
       struct.unpack('<d',struct.pack('<II',0,v&0xfffffffc))[0])
    return x/100 if v&1 else x

class Workbook:
    def __init__(self,p):
        self.b=payload(p)
        self.sheets={}
        self.ss=[]
        pk=list(packets(self.b))
        for i,(op,a) in enumerate(pk):
            if op==0x85:
                name=a[8:8+a[6]*(1+(a[7]&1))].decode('utf-16-le' if a[7]&1 else 'latin1')
                self.sheets[name]=u32(a)
            elif op==0xfc:
                blocks=[a]
                for j in range(i+1,len(pk)):
                    if pk[j][0]!=0x3c:break
                    blocks.append(pk[j][1])
                self.ss=list(strings(blocks))
                must(len(self.ss)==u32(a,4),'Shared string count')
    def cells(self,name):
        for op,a in packets(self.b,self.sheets[name]):
            if op==0xfd:yield u16(a),u16(a,2),self.ss[u32(a,6)]
            elif op==0x203:yield u16(a),u16(a,2),struct.unpack_from('<d',a,6)[0]
            elif op==0x27e:yield u16(a),u16(a,2),rk(u32(a,6))
            elif op==0xBD:
                for i in range((len(a)-6)//6):
                    yield u16(a),u16(a,2)+i,rk(u32(a,6+i*6))
            elif op in (0x6,0x204,0xd6):raise ValueError('Formula or inline label')
    def rows(self,name):
        last=-1
        for row,cells in groupby(self.cells(name),key=lambda t:t[0]):
            must(row>last,'Unordered row')
            last=row
            fields={j:v for _,j,v in cells}
            yield [fields.get(i,'') for i in range(max(fields)+1)]

if __name__=='__main__':
    from local import LABEL
    from itertools import islice
    w=Workbook(LABEL/'appendix/NIHMS1780093-supplement-2.xls')
    print(len(w.ss),w.sheets)
    for k in w.sheets:
        print(k,str(list(islice(w.rows(k),3)))[:1900])
