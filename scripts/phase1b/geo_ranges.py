"""HTTP byte-range reads for large, openly served GEO supplementary files."""
from fetch import *
import zlib
M=1<<20
DIR=LABEL/'ranges'
ATLAS='GSE152766_Root_Atlas.rds.gz'
def transfer(name,start,end,folder=DIR):
    must(re.fullmatch(r'GSE[0-9]+_[A-Za-z0-9_.-]+',name) and 0<=start<=end and end-start<600*M,name)
    url=geo(name.split('_')[0])+name
    target=writable(folder/(name+f'.{start}-{end}.bin'))
    rec=target.with_name(target.name+'.receipt.json')
    if rec.exists():
        m=read(rec)
        must(m['sha256']==sha(target) and m['url']==url and target.stat().st_size==end-start+1,'Range receipt')
        return target
    host=urlsplit(url).hostname
    must(not stopped(host) and host=='ftp.ncbi.nlm.nih.gov','Unavailable data service')
    tmp=target.with_name(target.name+'.partial')
    must(not tmp.exists() and not target.exists(),'Incomplete transfer')
    request=ur.Request(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
    e=dict(url=url,host=host,start=now(),file=target.relative_to(ROOT).as_posix(),
           first=start,last=end,bytes=0,status='range_requested')
    try:
        with ur.build_opener(Direct()).open(request,timeout=120) as r:
            e.update(http=r.status,mime=r.headers.get('Content-Type'),etag=r.headers.get('ETag'),
                     modified=r.headers.get('Last-Modified'),final_url=r.geturl())
            if 'text/html' in str(e['mime']).lower():
                content=r.read(32768).lower()
                if re.search(br'(captcha|checking your browser|verify you are human|access denied|cf-chl-|paywall)',content):
                    e.update(status='source_stopped',error='Challenge',end=now())
                    audit(BLOCKED,e)
                raise ValueError('Unexpected HTML')
            header=r.headers.get('Content-Range') or ''
            e['content_range']=header
            match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',header)
            must(r.status==206 and match and [int(match[1]),int(match[2])]==[start,end],
                 'Public server did not return exact partial content')
            e['source_bytes']=int(match[3])
            with tmp.open('xb') as f:
                while b:=r.read(M):
                    margins()
                    f.write(b)
                    e['bytes']+=len(b)
            must(e['bytes']==end-start+1,'Short range response')
            e.update(status='saved_range',sha256=sha(tmp),md5=sha(tmp,'md5'),end=now())
            tmp.rename(target)
            store(rec,e)
            return target
    except ue.HTTPError as err:
        e.update(http=err.code,status='http_error',error=str(err),end=now())
        if err.code in {401,402,403,407,429,451} or re.search(br'captcha|paywall|checking your browser',err.read(32768).lower()):
            e['status']='source_stopped'
            audit(BLOCKED,e)
        raise
    except Exception as exc:
        e.update(error=repr(exc))
        if e['status']!='source_stopped':e.update(status='failed')
        raise
    finally:
        e.setdefault('end',now())
        if tmp.exists():e.update(partial_bytes=tmp.stat().st_size,partial_sha256=sha(tmp))
        audit(LOG,e)

def first(name=ATLAS,folder=DIR):
    p=transfer(name,0,65535,folder)
    b=p.read_bytes()
    meta=read(str(p)+'.receipt.json')
    print('Size',meta['source_bytes'],'Head',b[:48])
    while b.startswith(b'\x1f\x8b'):
        b=zlib.decompressobj(31).decompress(b,M)
        print('Inner head',b[:144])
    return meta

def part(name,offset,length,folder=DIR):
    """Offsets are measured from EOF. Keep source file identity across all slices."""
    p=transfer(name,0,65535,folder)
    meta=read(str(p)+'.receipt.json')
    n=meta['source_bytes']
    q=transfer(name,n-offset-length,n-offset-1,folder)
    current=read(str(q)+'.receipt.json')
    must(all(meta[k]==current[k] for k in ['url','etag','modified','source_bytes']),'File version mismatch')
    return q

if __name__=='__main__':
    with single('shahan_metadata'):
        if len(sys.argv)==1:first()
        else:part(ATLAS,int(sys.argv[1])*M,int(sys.argv[2])*M)
