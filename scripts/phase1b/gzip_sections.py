"""Bounded extraction of complete records inside downloaded public gzip byte ranges."""
import functools
import gzip
import io
from pathlib import Path
import struct
import zlib
from local import must

# A prefix of empty fixed-Huffman blocks aligns an interior block with its
# original bit position, including byte alignment at later stored blocks.
@functools.lru_cache(None)
def alignment(shift):
    bits=''
    if shift&1:
        # A fixed Huffman block holding the single byte 144 and an end marker.
        bits='010'+'110010000'+'0000000'
    while len(bits)%8!=shift:
        bits+='010'+'0000000'
    return int(bits[::-1] or '0',2),len(bits)//8

def begin(byte,shift):
    n,width=alignment(shift)
    return (n | ((byte>>shift)<<shift<< (8*width))).to_bytes(width+1,'little')

def locate(data,start=0):
    """Find a complete DEFLATE block, with later streams agreeing on a long suffix."""
    view=memoryview(data)
    stop=min(len(view)-131072,start+524288)
    must(stop>start,'Range too small')
    z0=bytes(32768)
    z1=b'\xff'*32768
    def candidates():
        # Stored blocks include a byte-aligned length and its complement.
        for i in range(start+1,min(stop+1,start+70000)):
            if (data[i]^data[i+2])==255 and (data[i+1]^data[i+3])==255:
                yield i-1,0
        for i in range(start,stop):
            h=data[i]+(data[i+1]<<8)+(data[i+2]<<16)
            for shift in range(8):
                header=h>>shift
                # Non-final dynamic Huffman block with valid alphabet lengths.
                if (header&7)==4 and (header>>3)&31<=29 and (header>>8)&31<=29:
                    yield i,shift
    for i,shift in candidates():
        try:
            def test(zdict):
                z=zlib.decompressobj(-15,zdict=zdict)
                out=z.decompress(begin(data[i],shift))+z.decompress(view[i+1:i+1+196608],524288)
                if z.eof or len(out)<65536:return None
                return out
            a=test(z0)
            if a is None:continue
            b=test(z1)
            # A valid boundary may still have long-distance backreferences.
            # The reader below withholds output until the full history matches.
            if b is not None and len(a)==len(b) and sum(
                    x==y for x,y in zip(a[-32768:],b[-32768:]))>=16384:
                return i,shift
        except zlib.error:continue
    raise ValueError('No interior DEFLATE block located')

def chunks(parts,skip=0,size=65536):
    """Start only after the full 32 KiB history is independent of unknown bytes."""
    seed=next(iter(parts))
    with Path(seed).open('rb') as f:
        f.seek(skip)
        first=f.read(1024*1024)
    offset,bits=locate(first)
    dec=[zlib.decompressobj(-15,zdict=bytes([k])*32768) for k in (0,255)]
    history=[b'',b'']
    for i,path in enumerate(parts):
        with Path(path).open('rb') as f:
            prefix=b''
            if i==0:
                f.seek(skip+offset+1)
                prefix=begin(first[offset],bits)
            while True:
                block=prefix+f.read(size)
                prefix=b''
                if not block:break
                values=[z.decompress(block) for z in dec]
                if len(dec)==2:
                    must(len(values[0])==len(values[1]),'Different block lengths')
                    history=[(h+v)[-32768:] for h,v in zip(history,values)]
                    if len(history[0])==32768 and history[0]==history[1]:
                        dec.pop()
                    continue
                yield values[0]
                if dec[0].eof:return
    must(len(dec)==1,'Insufficient matching suffix')

def probe(path):
    for k in range(8):
        prefix=begin(0,k)
        a=zlib.decompressobj(-15)
        must(a.decompress(prefix)==(b'\x90' if k&1 else b''),k)
    return next(chunks([path]))

if __name__=='__main__':
    import sys
    print(probe(sys.argv[1])[:140])
