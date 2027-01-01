import os as _network_os
if _network_os.environ.get("ROOTCELL_ALLOW_NETWORK") != "1":
    raise SystemExit("Network utility disabled. See the replay notes.")
from pathlib import Path
import urllib.request as u,concurrent.futures as cf,hashlib,subprocess,os,zipfile
x=Path(__file__).resolve().parents[2]/"artifacts/exploratory_v1"
os.environ['TEMP']=os.environ['TMP']=str(x/'tmp')
out=x/"tmp"
endpoints={"R-4.6.2-win.exe":"https://cloud.r-project.org/bin/windows/base/R-4.6.2-win.exe",
 "R.md5":"https://cran.r-project.org/bin/windows/base/md5sum.R-4.6.2.txt",
 "cran46":"https://cloud.r-project.org/bin/windows/contrib/4.6/PACKAGES.gz",
 "inno.zip":"https://github.com/dscharrer/innoextract/releases/download/1.9/innoextract-1.9-windows.zip"}
for i,host in enumerate(["https://bioconductor.org","https://bioconductor.posit.co","https://bioconductor.statistik.tu-dortmund.de","https://bioconductor.uib.no","https://mirrors.ustc.edu.cn/bioc","https://mirrors.tuna.tsinghua.edu.cn/bioconductor"]):
    endpoints["bioc46_"+str(i)]=host+"/packages/3.24/bioc/bin/windows/contrib/4.6/PACKAGES.gz"
def fetch(k):
    try:
        with u.urlopen(endpoints[k],timeout=38) as r:
            b=r.read()
            (out/k).write_bytes(b)
            print(k,r.status,r.url,len(b),hashlib.sha256(b).hexdigest(),flush=True)
    except Exception as e: print(k,repr(e),flush=True)
with cf.ThreadPoolExecutor(12) as pool:list(pool.map(fetch,endpoints))
