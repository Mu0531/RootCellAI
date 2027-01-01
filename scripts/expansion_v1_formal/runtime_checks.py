"""Isolated synthetic math checks and formal storage transition with blind gate packets."""
from common import *
import tempfile
import numpy as np

def math_checks(locks):
    import splits
    from scipy.sparse import csr_matrix
    from cpu_fit import threads
    from gpu64 import exact_knn
    from raw_counts import logged,fit_scale,standardize
    from sklearn.preprocessing import StandardScaler,normalize
    from unittest.mock import patch
    rng=np.random.default_rng(SEED)
    x=rng.integers(0,20,size=(1650,2401),dtype=np.int32)
    x[x<16]=0
    z=csr_matrix(x)
    z.resize(1650,32241)
    total=np.asarray(z.sum(axis=1)).ravel().astype(np.int32)
    a=dict(indptr=z.indptr,indices=z.indices,data=z.data,agi_umi=total)
    rows=np.arange(13,1650,dtype=np.int32)
    g=np.sort(rng.choice(2401,2000,replace=False)).astype(np.int32)
    with patch.object(splits,"arrays",lambda:a):
        result=splits.transform(rows,g,locks["preprocess"])
    expected=logged(z[rows],g,total[rows])
    require(result.tobytes()==expected.tobytes(),"CSR feature bytes")
    state=fit_scale(result,locks["preprocess"])
    ref=StandardScaler()
    for j in range(0,len(expected),512):
        ref.partial_fit(expected[j:j+512])
    require(np.array_equal(ref.mean_,state["mean"]) and np.array_equal(ref.scale_,state["scale"]),
            "Scaler parity")
    errs={}
    with threads(locks["knn"]):
        for width in (50,128):
            train=rng.standard_normal((2189,width),dtype=np.float32)
            q=rng.standard_normal((1089,width),dtype=np.float32)
            got=exact_knn(train,q,width==128)
            if width==128:
                train,q=normalize(train),normalize(q)
            train=train.astype(np.float64)
            q=q.astype(np.float64)
            norm=np.einsum("ij,ij->i",train,train)
            values=[]
            for j in range(0,len(q),128):
                b=q[j:j+128]
                sq=b@train.T
                sq*=-2
                sq+=np.einsum("ij,ij->i",b,b)[:,None]
                sq+=norm[None,:]
                np.maximum(sq,0,out=sq)
                sq.partition(49,axis=1)
                values.append(np.sqrt(sq[:,49]))
            errs[str(width)]=float(np.max(np.abs(np.concatenate(values)-got)))
    require(max(errs.values())<1e-11,"KNN arithmetic")
    return dict(csr_bitwise=True,scaler_bitwise=True,knn_max_abs_delta=errs)

def transition(locks):
    from retention import commit,read_bundle,validate_permanent
    from storage_contract import MODEL_FIELDS,PCA,DIST,PRESERVE
    from gate import validate_gate
    proof=validate_gate()
    base=ROOT/proof["worker_folder"]/"AB"
    with tempfile.TemporaryDirectory(dir=LOG) as tmp:
        for model in MODEL_FIELDS:
            old=load(base/(model+".json"))
            data=read_bundle(base/(model+".npz"),model,1)
            fields=("schema","stage","job_id","held","outer","inner","seed","priority","processes","device","threads",
                    "thread_lock","manifest_sha256","roster_sha256","protocol_sha256","storage_sha256","agi_sha256",
                    "label_sha256","training_features_sha256","query_features_sha256","environment_sha256","recipe_sha256",
                    "code_sha256","hyperparameters","cache_sha256","identity_sha256")
            meta={k:old[k] for k in fields}
            meta.update(blind_gate=False,stage="storage_test")
            views={A:data["query"][:20631],B:data["query"][20631:]}
            shutil.copyfile(base/(model+".npz"),Path(tmp)/(model+".npz.pending"))
            r=commit(Path(tmp),model,data,old["transient_original"],None,meta,locks,views)
            require(r["replay_views"] is None and r["full_cache_receipts"]=={} and r["npz_reload_bitwise_equal"]
                and r["arrays"]==old["arrays"] and r["array_views"]==old["array_views"],"Formal receipt")
            validate_permanent(model,data,1,r["full_cache_receipts"],r)

def compare_archive():
    # No tissue labels or task scores. Only numerical state, distance and weight differences.
    from storage_contract import bitwise,MODEL_FIELDS,PCA
    result={}
    now=ROOT/load(GATE)["worker_folder"]/"AB"
    old=ROOT/load(BASELINE/"bitwise_receipt_host.json")["worker_folder"]/"AB"
    for name in MODEL_FIELDS:
        with np.load(now/(name+".npz"),allow_pickle=False) as a,np.load(old/(name+".npz"),allow_pickle=False) as b:
            exact=[k for k in a.files if bitwise(a[k],b[k])]
            delta={k:float(np.max(np.abs(a[k].astype(float)-b[k].astype(float)))) for k in
                    (("mlp_l2","mahal_mlp") if name=="mlp11" else ("pca_raw",))}
            require(all(k in exact for k in ("mean","scale","genes","train","query","classes")),"Preprocessor drift")
            if name=="mlp11":
                require("logits" in exact and set(MODEL_FIELDS[name]).issubset(exact),"MLP weight drift")
            if name=="lightgbm":
                require("logits" in exact,"Tree drift")
            if name=="logreg":
                require(set(PCA).issubset(exact),"PCA drift")
            require(max(delta.values())<1e-10,"Reference kNN or Mahalanobis")
            result[name]=dict(identical=exact,distance_error=delta)
            if name=="logreg":
                result[name]["max_weight_change"]=float(np.max(np.abs(a["coef"]-b["coef"])))
    return result

def main():
    execution()
    with exclusive():
        mon=Monitor(LOG)
        from preflight import validate_host
        from queue_main import sources
        from gate import validate_gate
        import qa
        locks=validate_host()
        validate_gate()
        tests=math_checks(locks)
        transition(locks)
        tests["vs_previous"]=compare_archive()
        qa.run()
        sealed(OUT/"runtime_checks.json",dict(passed=True,formal_receipt=True,gate=sha(GATE),sources=sources(),
            synthetic_closed=True,synthetic_aggregate=True,unblinded=False,resources=mon.close(),**tests))
if __name__=="__main__":
    main()
