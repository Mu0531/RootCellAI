"""One fold at a time, CPU and GPU execute independent learners concurrently. All model and array checks are shared by gate and queue."""
from common import *
import gc
from cache import verify_cache
from cpu_fit import threads,train_net,embedding,restore_net,weights,train_logreg,linear_logits,torch,DEVICE
from raw_counts import fit_scale,standardize
from trees import fit_tree,native,params,tree_logits,restore
from distances import fit_pca_inplace,project_pca,kth,mahal_fit,mahal_query
from storage_contract import *
from retention import stage,commit,validate_permanent,read_bundle,by_view
from splits import Split,genes,transform,job
from concurrent.futures import ThreadPoolExecutor
from gpu64 import exact_knn,train_gpu,BINARY
from cpu_fit import block_objective,LR_BLOCK

CORE=("gpu64","common","cache","cpu_fit","raw_counts","trees","distances","storage_contract","retention","splits","preflight","fit","gate")

def core_sources():
    return hashes([HERE/(k+".py") for k in CORE]+[PORT,HERE/"sparse64.cu",BINARY,HERE/"csr_rows.cpp",OUT/"native/csr_rows.dll",NATIVE_R,REUSE,HERE/"native_bins.py",NATIVE/"lightgbm/lib/lib_lightgbm.dll"])

def recipe(locks,k):
    return dict(seed=SEED,classes=k,threads=locks,preprocess=dict(normalization="full AGI log1p CP10K, clip +/-10",
        hvg=2000,loess=.3,batch=512),mlp11=dict(epochs=30,optimizer="AdamW",lr=.001,weight_decay=.0001,
        dropout=.2,widths=[256,128],batch=512,device=DEVICE,dtype="float32",evaluation_batch=8192,generator="cpu",activation="SiLU"),
        lightgbm=dict(params(locks["lightgbm"],k),n_estimators=200,dataset_construct="one_shot_parallel",native_signature=sha(NATIVE_R)),
        logreg=dict(C=1,solver="L-BFGS-B",max_iter=1000,gtol=.0001,objective="float64 implicit affine CSR + CSC on CUDA",optimizer_device="cpu"),
        distances=None if k==6 else dict(k=50,query=512,exact="IEEE screen + double distance + full fallback",pca="randomized 50 + 10 LU 7 float32 tiles 2048",
                                         mahal="n-5 symmetric pinv 1e-12"))

class Runner:
    def __init__(self,locks,mon,callback=None):
        self.l=locks
        self.mon=mon
        self.callback=callback
        self.pools={}
    @contextlib.contextmanager
    def step(self,name,cpu=None):
        if self.callback:
            self.callback(name)
        with self.mon.step(name),contextlib.ExitStack() as stack:
            if cpu:
                self.pools[cpu]=stack.enter_context(threads(self.l[cpu]))
            yield

    def features(self,rows,state=None,g=None):
        n=self.l["preprocess"]
        x=transform(rows,g if state is None else state["genes"],n)
        if state is None:
            state=dict(genes=g,**fit_scale(x,n))
        return standardize(x,state,n),state

    def forward(self,data,out,prev=None,expected=None,blind=False):
        """A separate call for replay, retaining no objects from the original model fit."""
        l=self.l
        k=len(data.classes)
        closed=k==6
        do_fit=prev is None
        prefix="" if do_fit else "replay_"
        def step(name,cpu=None):
            return self.step(prefix+name,cpu)
        if do_fit:
            with step("hvg","preprocess"):
                g=genes(data,l["preprocess"])
            state=None
        else:
            nn,tr,lr=(prev[m] for m in MODEL_FIELDS)
            for a in (tr,lr):
                require(all(bitwise(nn[key],a[key]) for key in ("genes","mean","scale","train","query","classes")),
                        "Shared state")
            require(all(bitwise(nn[key],getattr(data,key)) for key in ("train","query","classes")),"Replay rows")
            if not closed:
                require(all(bitwise(tr[key],lr[key]) for key in PCA),"Shared PCA")
            state=nn
            g=state["genes"]
        if do_fit or not closed:
            with step("train_raw_scale","preprocess"):
                x,state=self.features(data.train,state,g)
                xs=array_sha(x)
                if not do_fit:
                    require(xs==expected[0],"Rebuilt training features")
        with step("query_raw","preprocess"):
            q,_=self.features(data.query,state)
            qs=array_sha(q)
            if not do_fit:
                require(qs==expected[1],"Rebuilt query features")
        def cpu_tree():
            t0=time.perf_counter()
            if do_fit:
                tree=fit_tree(x,data.y,l["lightgbm"],k)
                payload=dict(booster=native(tree))
            else:
                payload=tr
                tree=restore(tr["booster"])
            t1=time.perf_counter()
            logits=tree_logits(tree,q,l["lightgbm"])
            return payload,logits,t1-t0,time.perf_counter()-t1
        parts={}
        # The input arrays are read only until future.result(). LightGBM owns
        # a private, statically linked OpenMP runtime with an explicit n_jobs.
        with step("overlap","logreg"),ThreadPoolExecutor(max_workers=1) as pool:
            torch.cuda.reset_peak_memory_stats()
            future=pool.submit(cpu_tree)
            def mark(label):
                guard()
                if self.callback:
                    self.callback(prefix+label)
                note("concurrent_stage",name=prefix+label)
                return time.perf_counter()
            start=mark("tree_and_mlp")
            if do_fit:
                net,gpu=train_net(x,data.y,k)
                nn=weights(net)
            else:
                net=restore_net(nn)
                gpu=torch.from_numpy(x).to(DEVICE)
            if not closed:
                ref,_=embedding(net,gpu)
            h,z=embedding(net,torch.from_numpy(q).to(DEVICE),query=True)
            del net
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            parts["mlp11"]=time.perf_counter()-start
            start=mark("tree_and_logreg")
            if do_fit:
                lr=train_gpu(gpu,data.y,k)
            del gpu
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            lz=linear_logits(lr,q)
            parts["logreg"]=time.perf_counter()-start
            if not closed:
                start=mark("tree_and_knn")
                d=exact_knn(ref,h,True)
                torch.cuda.empty_cache()
                parts["knn_embedding"]=time.perf_counter()-start
            mark("finish_tree")
            tr,tz,parts["lightgbm"],parts["lightgbm_predict"]=future.result()
            self.pools["lightgbm"]=[("native_OpenMP",l["lightgbm"])]
            self.pools["knn"]=[("cuda_host",l["knn"])]
            note("concurrent_elapsed",path=prefix,seconds=parts,peak_gpu=torch.cuda.max_memory_allocated())
            if do_fit:
                self.concurrent=parts
        if do_fit and blind:
            with step("gate_train_objective","preprocess"):
                theta=np.vstack((lr["coef"].T,lr["intercept"])).ravel()
                val,grad=block_objective(x,data.y,l["preprocess"],k,np.empty((LR_BLOCK,2000)))(theta)
                self.lr_check=dict(gradient_inf=float(np.max(np.abs(grad))),
                    loss_delta=abs(float(val)-train_gpu.final_loss),
                    gradient_delta=float(np.max(np.abs(grad-train_gpu.final_gradient))))
                require(self.lr_check["loss_delta"]<1e-11 and self.lr_check["gradient_delta"]<1e-11
                        and self.lr_check["gradient_inf"]<=1.0000001e-4,"Training-only CPU verification")
        gc.collect()
        results=dict(mlp11=dict(logits=z),lightgbm=dict(logits=tz),logreg=dict(logits=lz))
        if do_fit:
            require(xs==array_sha(x) and qs==array_sha(q),"Inputs modified")
        if not closed:
            with step("pca","pca"):
                if do_fit:
                    pc,rp=fit_pca_inplace(x)
                else:
                    pc=tr
                    rp=project_pca(x,tr)
                qp=project_pca(q,pc)
                del x,q
                gc.collect()
            with step("mahal","pca"):
                mah=mahal_fit(ref,data.y) if do_fit else nn
                md=mahal_query(mah,h)
            with step("knn_pca","knn"):
                p=exact_knn(rp,qp,False)
                torch.cuda.empty_cache()
            results["mlp11"].update(reference_embedding=ref,embedding=h,mlp_l2=d,mahal_mlp=md)
            for m in ("lightgbm","logreg"):
                results[m].update(reference_pca=rp,query_pca=qp,pca_raw=p)
            if do_fit:
                nn.update(mah)
                tr.update(pc)
                lr.update(pc)
        if not do_fit:
            return results
        with step("validate_reload"):
            disk={}
            missing={}
            common=dict(state,classes=data.classes,train=data.train,query=data.query)
            for name,model in zip(MODEL_FIELDS,(nn,tr,lr)):
                packet=dict(common,**model,**results[name])
                disk[name],missing[name]=stage(out,name,packet,data.key[-1])
        return disk,missing,(xs,qs)

    def run(self,key,dest,blind=False,binding=None):
        start=time.perf_counter()
        mode,i,j,t=key
        with self.step("cache_sha256"):
            verify_cache()
        with self.step("split"):
            data=Split(key,blind)
            cfg=recipe(self.l,len(data.classes))
            folder=dest.with_name(dest.name+f".{os.getpid()}.{time.time_ns()}.pending")
            folder.mkdir(parents=True)
            require(not dest.exists(),"Committed split exists")
        disk,missing,inputs=self.forward(data,folder,blind=blind)
        gc.collect()
        replay=None
        if blind:
            with self.step("replay_split"):
                data=Split(key,True)
            replay=self.forward(data,folder,disk,inputs)
        else:
            require(binding==sha(IDENT) and load(GATE)["bitwise_equal"],"Missing formal gate")
        with self.step("commit"):
            for name in MODEL_FIELDS:
                meta=dict(schema=SCHEMA,stage=mode,job_id=job(key)+"-"+name,held=t,outer=ORDER[i],
                    inner=ORDER[j] if j is not None else None,seed=SEED,priority="AboveNormal",processes=1,
                    device=DEVICE if name in ("mlp11","logreg") else "cpu",threads=self.l.get(name),thread_lock=self.l,
                    manifest_sha256=MAN_SHA,roster_sha256=ROW_SHA,protocol_sha256=PROTO,storage_sha256=SPEC,
                    agi_sha256=sha(ROOT/"configs/agi_features.csv"),label_sha256=array_sha(data.y),
                    training_features_sha256=inputs[0],query_features_sha256=inputs[1],
                    environment_sha256=sha(ENV),recipe_sha256=digest(cfg),code_sha256=digest(core_sources()),
                    hyperparameters=cfg[name],cache_sha256=sha(CACHE_R),identity_sha256=binding,blind_gate=blind)
                commit(folder,name,disk[name],missing[name],replay[name] if blind else None,meta,self.l,data.views)
            files={p.name:sha(p) for p in folder.iterdir()}
            require(len(files)==6,"Model inventory")
            summary=dict(key=list(key),files=files,identity_sha256=binding,blind_gate=blind,
                train=spec(data.train),query=spec(data.query),views=specs(data.views),pools=self.pools,
                recipe=cfg,concurrent_s=self.concurrent,lr_verification=getattr(self,"lr_check",None),replay_performed=blind,phase_seconds=dict(self.mon.durations),elapsed_s=time.perf_counter()-start,bitwise_equal=True,timestamp=now())
            guard()
            sealed(folder/"commit.json",summary)
            folder.rename(dest)
        return summary

def audit(folder,key,binding,blind=False,deep=False):
    s=load(folder/"commit.json")
    require(s["key"]==list(key) and s["identity_sha256"]==binding and s["blind_gate"]==blind and s["bitwise_equal"]
            and set(s["files"])=={m+ext for m in MODEL_FIELDS for ext in (".npz",".json")},"Completion")
    for name,sig in s["files"].items():
        require(sha(folder/name)==sig,"Head or receipt drift "+name)
    packs,meta={},{}
    for m in MODEL_FIELDS:
        r=meta[m]=load(folder/(m+".json"))
        validate_runtime(m,r,load(ENV)["threads"])
        require(r["sha256"]==s["files"][m+".npz"] and r["bitwise_equal"] and r["identity_sha256"]==binding
                and r["logits_sha256"]==r["reload_logits_sha256"] and r["npz_reload_bitwise_equal"]
                and r["blind_gate"]==blind==r["replay_performed"] and s["replay_performed"]==blind
                and (r["array_views"]==r["replay_views"] if blind else r["replay_views"] is None)
                and r["protocol_sha256"]==PROTO and r["recipe_sha256"]==digest(s["recipe"])
                and r["environment_sha256"]==sha(ENV) and r["cache_sha256"]==sha(CACHE_R)
                and r["code_sha256"]==digest(core_sources()) and r["arrays"]["train"]==s["train"]
                and r["arrays"]["query"]==s["query"] and r["held"]==key[-1],"Model proof")
        if deep:
            a=packs[m]=read_bundle(folder/(m+".npz"),m,key[-1])
            validate_permanent(m,a,key[-1],r["full_cache_receipts"],r)
            require(r["arrays"]==specs(a),"Retained arrays")
    return s,packs,meta
