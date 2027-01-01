"""Numerical smoke test on synthetic matrices, including the 200,000-row sampling boundary."""
from common import *
import subprocess
import numpy as np

def worker(mode,out):
    if mode=="wheel":
        sys.path.remove(str(NATIVE))
    import lightgbm as lgb
    require(Path(lgb.__file__).resolve().is_relative_to(NATIVE)==(mode!="wheel"),"LightGBM origin")
    if mode!="stream":
        os.environ.pop("ROOTCELL_DENSE_STREAM",None)
    rng=np.random.default_rng(SEED)
    result={}
    for n,d in [(16384,192),(200017,64)]:
        x=rng.standard_normal((n,d),dtype=np.float32)
        a=x[:,::2]
        a[a<1.1]=np.float32(-.25)
        b=x[:,1::3]
        b[b>-.6]=0.
        x[:,0]=0.
        y=rng.integers(0,5,size=n,dtype=np.int64)
        config=dict(objective="multiclass",num_class=5,learning_rate=.05,num_leaves=31,min_child_samples=20,
            feature_fraction=.8,deterministic=True,force_col_wise=True,device_type="cpu",
            n_jobs=12,verbosity=-1,random_state=SEED,metric="None",bin_construct_sample_cnt=200000)
        data=lgb.Dataset(x,label=y,params=config,free_raw_data=False).construct()
        dest=out/(mode+str(n)+".bin")
        data.save_binary(str(dest))
        bins=[data.feature_num_bin(i) for i in range(d)]
        model=lgb.train(config,data,num_boost_round=12)
        z=model.predict(x[:4096],raw_score=True,num_threads=12)
        leaves=model.predict(x[:4096],pred_leaf=True,num_threads=12)
        np.savez(out/(mode+str(n)+".npz"),z=z,leaves=leaves)
        result[str(n)]=dict(bins=digest(bins),binary=sha(dest),leaves=hashlib.sha256(leaves.tobytes()).hexdigest(),
                            peak=PROC.memory_info().peak_wset,columns=d)
        dest.unlink()
    dump(out/(mode+".json"),result)

def main():
    execution()
    out=LOG/("binqa_"+str(time.time_ns()))
    out.mkdir()
    results={}
    for m in ("wheel","stock","stream"):
        subprocess.run([sys.executable,"-B",__file__,m,str(out)],check=True)
        results[m]=load(out/(m+".json"))
    for n,item in results["stream"].items():
        for m in ("stock","wheel"):
            ref=results[m][n]
            with np.load(out/(m+n+".npz")) as old,np.load(out/("stream"+n+".npz")) as new:
                delta=float(np.max(np.abs(old["z"]-new["z"])))
            note("bin_check",reference=m,n=n,raw_delta=delta,binary_equal=item["binary"]==ref["binary"],
                 count_equal=item["bins"]==ref["bins"],leaves_equal=item["leaves"]==ref["leaves"])
            require(item["bins"]==ref["bins"] and item["leaves"]==ref["leaves"] and delta<1e-11,"Bin prediction parity "+m)
            if m=="stock":
                require(item["binary"]==ref["binary"] and delta==0.,"Stock/stream mismatch")
            item[m+"_max_abs_delta"]=delta
    base=OUT/"native"
    native_files=[base/"edits.json",base/"lightgbm-4.7.0.tar.gz",base/"w64devkit.json",
                 *[base/"lightgbm-4.7.0"/k for k in load(base/"edits.json")],
                 *[p for p in NATIVE.rglob("*") if p.is_file()]]
    sealed(NATIVE_R,dict(verified=True,version="4.7.0",source="PyPI 4.7.0 sdist",build="GCC 16.2.0, -ffp-contract=off, static OpenMP",
        input="synthetic",data_files_opened=0,results=results,files=hashes(native_files),
        worker_sources=hashes([HERE/"native_bins.py",HERE/"verify_bins.py"])))

if __name__=="__main__":
    if len(sys.argv)==1:
        main()
    else:
        worker(sys.argv[1],Path(sys.argv[2]))
