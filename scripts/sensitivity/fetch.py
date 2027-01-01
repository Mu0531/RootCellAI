"""Receipt-based, serial GETs to public data distribution services only."""
from local import *
import re
import urllib.request as ur
import urllib.error as ue
from urllib.parse import urlsplit
import gzip

BLOCKED = OUT/'inaccessible.jsonl'
LOG = OUT/'transfers.jsonl'
GEO = 'https://ftp.ncbi.nlm.nih.gov/geo/'
HOSTS = {'ftp.ncbi.nlm.nih.gov','zenodo.org','www.ebi.ac.uk','biobigdata.nju.edu.cn','bar.utoronto.ca'}
def audit(path,entry):
    with writable(path).open('a',encoding='utf8') as f:
        f.write(json.dumps(entry,ensure_ascii=False)+'\n')
        f.flush()
    print(now(),entry.get('file'),entry.get('status'),entry.get('bytes'),entry.get('error',''),flush=True)

def stopped(host):
    return (host=='www.ncbi.nlm.nih.gov' or
            (BLOCKED.exists() and any(json.loads(line)['host']==host for line in BLOCKED.read_text('utf8').splitlines())))

def geo(acc,section='suppl',file=''):
    return GEO+'series/'+acc[:-3]+'nnn/'+acc+'/'+section+'/'+file

def ena(srp,fields='study_accession,secondary_study_accession,sample_accession,experiment_accession,run_accession,experiment_title,sample_title,library_name,library_strategy,library_layout,instrument_model'):
    return 'https://www.ebi.ac.uk/ena/portal/api/filereport?accession='+srp+'&result=read_run&fields='+fields+'&format=tsv'

class Direct(ur.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,hdr,new):
        p=urlsplit(new)
        must(p.scheme=='https' and p.hostname==urlsplit(req.full_url).hostname,'Non-direct redirect')
        return super().redirect_request(req,fp,code,msg,hdr,new)

def get(rel,url,md5=None,folder=LABEL,cap=3*G):
    p=writable(folder/rel)
    receipt=p.with_name(p.name+'.receipt.json')
    if receipt.exists():
        meta=read(receipt)
        must(meta['url']==url and meta['bytes']==p.stat().st_size and meta['sha256']==sha(p)
             and (md5 is None or meta['md5']==md5),'Existing item mismatch '+rel)
        return p
    host=urlsplit(url).hostname
    must(host in HOSTS and urlsplit(url).scheme=='https',url)
    if host=='www.ebi.ac.uk':
        must('/ena/portal/api/' in url,'ENA only')
    if host=='zenodo.org':
        must('/files/' in url,'Zenodo files only')
    e={'url':url,'host':host,'file':p.relative_to(ROOT).as_posix(),'start':now(),
       'official_md5':md5,'bytes':0,'status':'starting'}
    if stopped(host):
        e.update(status='source_stopped',end=now())
        audit(LOG,e)
        return
    must(not p.exists(),rel)
    tmp=p.with_name(p.name+'.partial')
    must(not tmp.exists(),str(tmp))
    h=hashlib.sha256()
    m=hashlib.md5()
    def block(msg):
        e.update(status='source_stopped',error=msg,end=now())
        audit(BLOCKED,e)
    def challenge(b):
        return re.search(br'(?:captcha|checking your browser|verify you are human|prove you are human|access denied|unusual traffic|cf-chl-|just a moment\.\.\.|paywall|automated requests)',b.lower())
    try:
        with ur.build_opener(Direct()).open(url,timeout=95) as r:
            e.update(final_url=r.geturl(),http=r.status,mime=r.headers.get('Content-Type'),
                     etag=r.headers.get('ETag'),modified=r.headers.get('Last-Modified'))
            size=int(r.headers.get('Content-Length') or -1)
            must(r.status==200 and size<=cap and shutil.disk_usage(ROOT).free-max(size,0)>15*G,'Size limit or non-200 response')
            b=r.read(32768)
            if challenge(b):
                block('Challenge or access control')
                return
            if b.lstrip().lower().startswith((b'<!doctype html',b'<html')) and not rel.endswith(('.html','.htm')):
                raise ValueError('Unexpected HTML')
            with tmp.open('xb') as f:
                while b:
                    must(shutil.disk_usage(ROOT).free>15*G+4*1024**2 and e['bytes']+len(b)<=cap,'Size limit')
                    f.write(b)
                    h.update(b)
                    m.update(b)
                    e['bytes']+=len(b)
                    b=r.read(2**20)
            must(e['bytes']>0 and (size<0 or size==e['bytes']),'Incomplete transfer')
            if md5:
                must(m.hexdigest()==md5,'Published MD5 mismatch')
            if rel.endswith('.gz'):
                with gzip.open(tmp,'rb') as f:
                    while f.read(2**20):
                        pass
            e.update(status='saved',sha256=h.hexdigest(),md5=m.hexdigest(),end=now())
            tmp.rename(p)
            store(receipt,e)
            return p
    except ue.HTTPError as err:
        b=err.read(32768)
        e.update(http=err.code,status='http_error',error=str(err))
        if err.code in {401,402,403,407,429,451} or challenge(b):
            block(str(err))
    except Exception as err:
        e.update(status='failed',error=repr(err))
    finally:
        if tmp.exists():
            e.update(partial_sha256=sha(tmp),partial_bytes=tmp.stat().st_size)
        e.setdefault('end',now())
        audit(LOG,e)

def primary():
    cfg=read((ROOT/'configs/datasets.yaml'))
    for study in cfg['studies']:
        if study['study'] in STUDIES:
            spec=next(y for y in study['files'] if y['group']=='labels')
            get(spec['path'],spec['url'],spec['published_md5'])
            time.sleep(1.0)
    for acc in ['GSE89340','GSE8934','GSE123013','GSE123818','GSE141730','GSE152766']:
        get('geo/'+acc+'.html',geo(acc))
        get('geo/'+acc+'_family.soft.gz',geo(acc,'soft',acc+'_family.soft.gz'))
    for study in [*STUDIES,'PRJNA640389']:
        get('ena/'+study+'.tsv',ena(study))

if __name__=='__main__':
    with single('intake_labels'):
        primary()
