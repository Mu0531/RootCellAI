"""Capture both Python runtimes and portable R without changing them."""
import sys,os,json,platform,importlib.metadata as md,subprocess as sp
from pathlib import Path
from monitor import root,x,ct,r,env,here,logs
def runtime():
    from threadpoolctl import threadpool_info
    import numpy,scipy.linalg,h5py,sklearn
    print(json.dumps(dict(executable=sys.executable,version=sys.version,platform=platform.platform(),
              packages=sorted([dict(name=d.metadata.get("Name"),version=d.version) for d in md.distributions()],key=lambda d:str(d["name"]).lower()),
              blas=threadpool_info(),hdf5=h5py.version.hdf5_version),ensure_ascii=False))
def main():
    from evaluator import E,sha,load,put,TAG,now
    inventory=dict(analysis=TAG,recorded_at=now())
    def run(cmd):
        p=sp.run(cmd,cwd=root,env=env(6),capture_output=True,encoding="utf8",errors="replace",creationflags=sp.CREATE_NO_WINDOW)
        print(p.stderr,flush=True)
        p.check_returncode()
        return p.stdout
    for executable,key in ((sys.executable,"formal_readonly"),(ct,"celltypist")):
        inventory[key]=json.loads(run([executable,"-B",__file__,"runtime"]))
    inventory["os"]=platform.platform()
    inventory["formal_lightgbm_native_runtime"]=dict(version="4.7.0",path=E.rel(E.NATIVE),
        sha256={p.name:sha(p) for p in E.NATIVE.rglob("*.dll")})
    inventory["celltypist_check"]=run([ct,"-B","-m","pip","--disable-pip-version-check","check"]).strip()
    inventory["r_session"]=run([r,"--vanilla",here/"environment.R"])
    from evaluator import summary,table
    summary("R_packages.csv",[{k:v for k,v in row.items() if k!="analysis"} for row in table(x/"summary/R_packages.csv")])
    inventory["r_distribution"]=dict(installer_sha256=sha(x/"tmp/R-4.6.2-win.exe"),Bioconductor="3.24",CRAN="4.6 Windows binaries",
                   zip_sha256={p.name:sha(p) for p in sorted((x/"tmp/winbinary").glob("*.zip"))})
    inventory["openssl"]=run(["openssl","version"]).strip()
    inventory["processor"]=platform.processor()
    inventory["physical_bytes"]=E.psutil.virtual_memory().total
    inventory["logical_processors"]=os.cpu_count()
    put(x/"environment.json",inventory)
    print("PASS runtime inventory")
if __name__=="__main__":
    if len(sys.argv)>1:runtime()
    else:main()
