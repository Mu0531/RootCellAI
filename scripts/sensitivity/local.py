"""Resource bounds, immutable inputs and local outputs for the root audit."""
import contextlib
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time
import psutil

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]
OUT = ROOT / 'artifacts/sensitivity'
LABEL = ROOT / 'data/label_audit'
NEW = ROOT / 'data/expansion_intake'
V = ROOT / 'artifacts/v121_baseline'
DIAG = ROOT / 'artifacts/diagnostics'
OLD = ROOT / 'data/processed'
G = 2**30
STUDIES = ('SRP171040', 'SRP173393', 'SRP182008', 'SRP235541')
CLASSES = ('Columella','Cortex','Endodermis','Epidermis','LRC','Stele')
sys.path[:0] = [str(ROOT/'src'), str(CODE.parent)]
PROTOCOL = '0eb38daa9a62e61efa1d1a1983d8f2b04351c38663b05650196ec0f042942625'
INPUTS = {ROOT/'artifacts/registration/four-study.txt':PROTOCOL,
          V/'original_files.json':'cf30de77ab684457d6c381ed1433e7a9aa6c9478108bb398695358e1faaa39dd',
          V/'verification.json':'d2d1c7c13b8f10551493a4c8df8a1b802857c5811e3afb2a64a9cb147750be5b',
          DIAG/'report/verification.json':'67de32881bea6a548f9479100b4aa691fedb9e2e7b511e29a17549677a22e1dc',
          OLD/'closed.csv':'8f39090de6ba07e09db8f9769a4ce678e6f476e9f4e39ce08cb3bec349881d92',
          OLD/'dispositions.csv':'31e251df6575cd5b2725c5a6ab62aa2fbed00883de1abefe123983c493d74c6a'}
def must(ok, why):
    if not ok:
        raise ValueError(why)

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')

def sha(p, algo='sha256'):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,algo).hexdigest()

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def env():
    must(sys.dont_write_bytecode, 'Use -B')
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', OMP_DYNAMIC='FALSE',
                      MKL_NUM_THREADS='4', MKL_DYNAMIC='FALSE', OPENBLAS_NUM_THREADS='1',
                      NUMEXPR_NUM_THREADS='1', NUMBA_NUM_THREADS='4', BLIS_NUM_THREADS='1',
                      OMP_MAX_ACTIVE_LEVELS='1', PYTHONDONTWRITEBYTECODE='1',
                      TMP=str(OUT/'tmp'),TEMP=str(OUT/'tmp'))
    (OUT/'tmp').mkdir(exist_ok=True)
    import tempfile
    tempfile.tempdir=str(OUT/'tmp')

env()

def writable(p):
    q=Path(p).resolve()
    must(any(q.is_relative_to(d.resolve()) for d in (OUT,LABEL,NEW)),q)
    q.parent.mkdir(parents=True,exist_ok=True)
    return q

def put(p,b,change=False):
    p=writable(p)
    if isinstance(b,str):
        b=b.encode('utf8')
    if p.exists() and not change:
        must(p.read_bytes()==b, 'Immutable: '+str(p))
    else:
        tmp=p.with_name(p.name+'.pending')
        tmp.write_bytes(b)
        for i in range(6):
            try:
                tmp.replace(p)
                break
            except PermissionError:
                if i==5: raise
                time.sleep(.12)
    return sha(p)

def store(p,data,change=False):
    return put(p,json.dumps(data,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False,
                            default=lambda x:x.item())+'\n',change)

def table(p,df):
    return put(p,df.to_csv(index=False,lineterminator='\n'))

def hashes(paths):
    return {Path(p).relative_to(ROOT).as_posix():sha(p) for p in sorted(set(paths))}

def check(mapping):
    for k,h in mapping.items():
        must(sha(ROOT/k)==h,'Hash mismatch: '+str(k))

def info():
    return psutil.Process().memory_info().rss/G, psutil.virtual_memory().available/G, shutil.disk_usage(ROOT).free/G

def margins(extra=0):
    rss,free,disk=info()
    must(rss+extra<4 and free>2+extra and disk>15,('Resources',rss,free,disk,extra))

@contextlib.contextmanager
def single(name,extra=0):
    import msvcrt
    with writable(OUT/'work.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        check(INPUTS)
        margins(extra)
        stats={'pid':os.getpid(),'name':name,'started':now(),'peak_RSS_GiB':0,
               'minimum_free_GiB':100,'minimum_disk_GiB':1000}
        path=OUT/'logs'/(datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'-'+name+'.json')
        stop=threading.Event()
        def sample():
            while True:
                r,m,d=info()
                for k,v in [('peak_RSS_GiB',r),('minimum_free_GiB',m),('minimum_disk_GiB',d)]:
                    stats[k]=(max if k.startswith('peak') else min)(stats[k],round(v,4))
                if r>=4 or m<2 or d<15:
                    stats.update(failure='resource pause',ended=now())
                    store(path,stats,True)
                    os._exit(42)
                if stop.wait(.5):
                    return
        thread=threading.Thread(target=sample,daemon=True)
        print(now(), 'Starting', name, os.getpid(), 'GiB', info(),flush=True)
        store(path,stats)
        thread.start()
        try:
            yield
        except BaseException as e:
            stats.update(failure=repr(e))
            raise
        finally:
            stop.set()
            thread.join()
            stats.update(ended=now())
            store(path,stats,True)
            print(stats,flush=True)
