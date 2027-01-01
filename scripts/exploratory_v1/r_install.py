import os as _network_os
if _network_os.environ.get("ROOTCELL_ALLOW_NETWORK") != "1":
    raise SystemExit("Network utility disabled. See the replay notes.")
"""Extract CRAN/Bioconductor win.binary builds into the portable R library."""
import gzip,re,urllib.request as u,concurrent.futures,hashlib,zipfile,pathlib,sys,os
x=pathlib.Path(__file__).resolve().parents[2]/"artifacts/exploratory_v1"
lib=x/"env/R/app/library"
cache=x/"tmp/winbinary"
cache.mkdir(exist_ok=True)
indexes={"cran46":["https://mirrors.ustc.edu.cn/CRAN","https://mirrors.tuna.tsinghua.edu.cn/CRAN","https://cloud.r-project.org","https://cran.r-project.org"],
 "bioc46_4":["https://mirrors.ustc.edu.cn/bioc/packages/3.24/bioc","https://mirrors.tuna.tsinghua.edu.cn/bioconductor/packages/3.24/bioc","https://bioconductor.uib.no/packages/3.24/bioc","https://bioconductor.statistik.tu-dortmund.de/packages/3.24/bioc"]}
idx={}
for source in indexes:
    for block in gzip.open(x/"tmp"/source,"rt",encoding="utf8",errors="replace").read().split("\n\n"):
        meta=dict(re.findall(r"^(\w+): (.*)$",re.sub(r"\n[ \t]+"," ",block),re.M))
        if "Package" in meta:idx[meta["Package"]]=(meta,source)
todo={}
def resolve(p):
    if not p or p=="R" or p in todo: return
    if p not in idx:
        if not (lib/p/"DESCRIPTION").exists(): print("MISSING",p,flush=True)
        return
    meta,src=idx[p]
    todo[p]=(meta,src)
    for key in ("Depends","Imports","LinkingTo"):
        for part in meta.get(key,"").split(","):
            resolve(part.split("(")[0].strip())
for p in ("SingleR","Seurat","rhdf5","HDF5Array","scuttle","scran","bluster","BiocSingular","matrixStats","BiocNeighbors","RhpcBLASctl",*sys.argv[1:]):
    resolve(p)
print("packages",len(todo),todo["SingleR"],flush=True)
def install(p):
    meta,src=todo[p]
    f=meta.get("File",p+"_"+meta["Version"]+".zip")
    dest=cache/f
    if (lib/p/"DESCRIPTION").exists() and not dest.exists():return True
    for i,url in enumerate(indexes[src]):
        try:
            if not dest.exists():
                with u.urlopen(url+"/bin/windows/contrib/4.6/"+f,timeout=40) as r:
                    b=r.read()
                    if not b.startswith(b"PK"):raise ValueError("not a ZIP")
                    dest.write_bytes(b)
            with zipfile.ZipFile(dest) as z:
                assert p+"/DESCRIPTION" in z.namelist() and all(n.startswith(p+"/") and ".." not in n.split("/") for n in z.namelist())
                if not (lib/p/"Meta/package.rds").exists(): z.extractall(lib)
            print("OK",p,meta["Version"],i,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
            return True
        except Exception as e:
            if dest.exists():dest.unlink()
            print("ERROR",p,i,str(e),flush=True)
    return False
with concurrent.futures.ThreadPoolExecutor(14) as pool:
    missing=[p for p,ok in zip(todo,pool.map(install,todo)) if not ok]
print("unavailable",missing,flush=True)
