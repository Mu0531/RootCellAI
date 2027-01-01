"""One target preflight. Benchmark runs in a fresh interpreter before any population access."""
from common import *
import ctypes
import subprocess
import platform
import winreg
import statistics
from importlib.metadata import version
from concurrent.futures import ThreadPoolExecutor

def host():
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
    require("Ryzen 9 8940HX" in cpu,"CPU model")
    import torch
    return dict(host=platform.node(),os=platform.platform(),cpu=cpu,cores=psutil.cpu_count(logical=False),
        logical=psutil.cpu_count(),affinity=sorted(PROC.cpu_affinity()),ram=psutil.virtual_memory().total,
        python=platform.python_version(),exe_sha256=sha(sys.executable),device="cuda:0",
        gpu=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability(0)),
        vram=torch.cuda.get_device_properties(0).total_memory,cuda=torch.version.cuda,arches=torch.cuda.get_arch_list(),
        driver=subprocess.check_output([os.path.join(os.environ["WINDIR"],"System32","nvidia-smi.exe"),
            "--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
        libs={p:version(p) for p in "torch numpy scipy scikit-learn scikit-misc lightgbm h5py threadpoolctl psutil pytest".split()},
        hash_seed=os.environ["PYTHONHASHSEED"],priority="AboveNormal",sleep_inhibit="ES_CONTINUOUS|ES_SYSTEM_REQUIRED",
        disk_floor=10*GIB,ram_floor=3*GIB,peak_wset_limit=5*GIB,omp_wait_policy=os.environ["OMP_WAIT_POLICY"],native_sha256=sha(NATIVE_R),sparse64=sha(OUT/'native/sparse64.cubin'),csr_sha256=sha(OUT/"native/csr_rows.dll"),workspace=str(ROOT),seed=SEED,env={k:os.environ[k] for k in ENV_KEYS})

def power():
    raw = ctypes.create_string_buffer(12)
    require(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(raw)),"Power status")
    return dict(ac=raw.raw[0],battery_percent=raw.raw[2],battery_saver=raw.raw[3],
                free_ram=psutil.virtual_memory().available,free_disk=shutil.disk_usage(OUT).free)

def probe():
    import torch, numpy as np
    from cpu_fit import make_net,update,weights,DEVICE
    report = {}
    def single(k):
        net=make_net(k)
        opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
        x=torch.randn((512,2000),device=DEVICE)
        y=torch.arange(512,device=DEVICE)%k
        z,loss=update(net,opt,x,y)
        with torch.no_grad():
            after=net.eval()(x)
        torch.cuda.synchronize()
        a=dict(weights(net),logits=z.cpu().numpy(),after=after.cpu().numpy())
        require(all(np.isfinite(v).all() for v in a.values()),"Non-finite probe")
        return a
    for k in (5,6):
        a,b=single(k),single(k)
        require(a.keys()==b.keys() and all(a[t].tobytes()==b[t].tobytes() for t in a),"CUDA probe mismatch")
        report[str(k)]=dict(tensors=len(a)-2,parameters=sum(v.size for t,v in a.items() if t not in ("logits","after")),
            digests={t:hashlib.sha256(v.tobytes()).hexdigest() for t,v in a.items()},bitwise_equal=True)
    require(torch.are_deterministic_algorithms_enabled(),"Deterministic algorithms")
    torch.cuda.empty_cache()
    return dict(models=report,device=DEVICE,bitwise_equal=True,seed=SEED,
        CUBLAS_WORKSPACE_CONFIG=os.environ["CUBLAS_WORKSPACE_CONFIG"],fp32_precision=torch.backends.fp32_precision,
        cuda_matmul_fp32_precision=torch.backends.cuda.matmul.fp32_precision,
        cudnn_benchmark=torch.backends.cudnn.benchmark,use_deterministic_algorithms=True)

def lock_profile():
    from trees import native_scratch
    native_scratch()
    tests=load(LOG/"gpu_tests.json")
    check(tests["files"])
    require(tests["passed"],"GPU reference tests")
    trials={k:load(LOG/("tree_"+k+".json")) for k in ("baseline","active","rowtest","zen")}
    choices=[(v["estimated"],k,v["n"]) for k,t in trials.items() for v in t["times"]]
    best=min(choices)
    require(best[1:]==("baseline",8) and trials["baseline"]["dll"]==sha(NATIVE/"lightgbm/lib/lib_lightgbm.dll"),
            "Chosen CPU runtime")
    original=load(BASELINE/"timing_host.json")
    locks=dict(preprocess=original["locked"]["preprocess"],lightgbm=8,pca=original["locked"]["pca"],
        logreg=1,knn=1)
    return dict(locked=locks,seed=SEED,input="blind AB training side only for tree performance; no query or task scores",
        cpu_threads="logreg and knn values are CPU orchestration threads; calculations on cuda:0",
        previous_synthetic=sha(BASELINE/"timing_host.json"),gpu_tests=tests,tree_trials=trials,
        trial_design="14 timed booster updates for kernel profiling. Median of rounds 3-14, 200 per final fit.",
        inherited_unchanged=("preprocess","pca"),engines=dict(logreg="fixed-order FP64 sparse CUDA",
        knn="certified ranking, FP64 verification",mlp11="cuda:0",lightgbm="cpu",pca="cpu",preprocess="cpu"))

def timing():
    t=load(TIMING)
    require(canon(t)==canon(lock_profile()),"Timing evidence drift")
    return t["locked"]

def migration():
    mig=load(MIG)
    rows=mig["files"]
    require(len(rows)==len({r["rel_path"] for r in rows})==mig["summary"]["total_files"]==737,"File inventory")
    def verify(r):
        p=(ROOT/r["rel_path"]).resolve()
        require(p.is_relative_to(ROOT) and p.stat().st_size==r["size_bytes"] and sha(p)==r["sha256"],
                "Migration drift "+r["rel_path"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(verify,rows))
    m=validate_anchor()
    verify0=ROOT/"artifacts/sensitivity_cohort/verification.json"
    sig=load(verify0)["sha256"]
    require(len(sig)==93,"Cohort verification")
    check(sig)
    sums=prereg()
    require(m["K9_rotations"]==52 and m["n_new_six"]==208755,"Population")
    return dict(files=737,verified=737,migration_sha256=sha(MIG),cohort_verified=93,
        cohort_index=sha(verify0),manifest=MAN_SHA,overlap=OVER_SHA,ordered_cells=ROW_SHA,
        prereg=sums,sha256sums=sha(PUB/"SHA256SUMS"))

def validate_host():
    from cpu_fit import torch
    e=load(ENV)
    native=load(NATIVE_R)
    check(native["files"])
    check(native["worker_sources"])
    require(native["verified"] and os.environ["OMP_WAIT_POLICY"]=="PASSIVE", "Native engine")
    require(e["host"]==host() and e["timing_sha256"]==sha(TIMING) and e["threads"]==timing()
        and e["cuda_probe"]["bitwise_equal"] and e["migration"]["migration_sha256"]==sha(MIG)
        and e["migration"]["prereg"]==prereg() and e["preflight_source"]==sha(__file__),"Host lock changed")
    return e["threads"]

def main():
    execution()
    with exclusive():
        if ENV.exists():
            validate_host()
            return
        mon=Monitor(LOG)
        before=power()
        with mon.step("migration"):
            mig=migration()
        with mon.step("cuda"):
            cuda=probe()
            h=host()
        with mon.step("profile"):
            sealed(TIMING,lock_profile())
            locks=timing()
        sealed(ENV,dict(host=h,migration=mig,cuda_probe=cuda,threads=locks,timing_sha256=sha(TIMING),
            preflight_source=sha(__file__),power_start=before,power_end=power(),resources=mon.close(),ended=now()))
        validate_host()

if __name__=="__main__":
    main()
