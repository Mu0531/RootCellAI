"""Synthetic equivalence checks and calibration of the speed measurement, no cohort inputs."""
from common import *
from cpu_fit import threads,block_objective,LR_BLOCK,torch,DEVICE,solve
import gpu64
import numpy as np
from distances import kth

def main():
    execution()
    mon=Monitor(LOG)
    rng=np.random.default_rng(SEED)
    result={}
    with threads(8):
        for k,label in ((5,"reference5"),(6,"reference6"),(5,"scaled_sparse5"),(6,"scaled_sparse6")):
            n=4096
            x=rng.standard_normal((n,2000),dtype=np.float32)
            if label.startswith("scaled"):
                from raw_counts import standardize,fit_scale
                x[x<1.35]=0.
                x=standardize(x,fit_scale(x,8),8)
            y=rng.integers(0,k,size=n,dtype=np.int64)
            fn=gpu64.objective(torch.from_numpy(x).to(DEVICE),y,k)
            cpu=block_objective(x,y,8,k,np.empty((LR_BLOCK,2000)))
            w=rng.normal(0,.021,size=k*2001)
            a,b=cpu(w)
            c,d=fn(w)
            sol=solve(fn,k)
            other=solve(cpu,k)
            errors=dict(loss=float(abs(a-c)),grad=float(np.abs(b-d).max()),
                        parameters=float(np.abs(sol.x-other.x).max()),optimum=float(abs(sol.fun-other.fun)))
            note("lr_test",errs=errors,nit=[int(sol.nit),int(other.nit)])
            require(sol.success and other.success and max(errors.values())<1.e-11,"FP64 validation "+str(errors))
            result["logreg_"+label]=errors
            del fn,cpu,sol,other,x
        for d in (50,128):
            a=rng.standard_normal((12003,d),dtype=np.float32)
            q=rng.standard_normal((1561,d),dtype=np.float32)
            # Equidistant duplicates and queries at a reference force the fallback.
            a[:180]=a[0]
            q[:3]=a[0]
            a[180:240]=a[1]*1.00001
            v=kth(a,q,8,unit=d==128)
            u=gpu64.exact_knn(a,q,d==128)
            u2=gpu64.exact_knn(a,q,d==128)
            require(u.tobytes()==u2.tobytes(),"Repeated kNN")
            # At exact zero, sqrt amplifies cancellation. Verify direct subtraction too.
            err=float(np.abs(u-v).max())
            note("distance_test",dim=d,error=err,zeros=u[:3].tolist())
            require((u[:3]==0).all() and np.max(np.abs(u*u-v*v))<1e-10 and np.max(np.abs(u[3:]-v[3:]))<1e-11,"kNN parity")
            result["knn_"+str(d)]=dict(max_abs=err,nonzero_max_abs=float(np.max(np.abs(u[3:]-v[3:]))),
                                      squared_max_abs=float(np.max(np.abs(u*u-v*v))),bitwise_repeat=True)
    dump(LOG/"gpu_tests.json",dict(passed=True,tests=result,resources=mon.close(),files=hashes([gpu64.BINARY,HERE/"gpu64.py",HERE/"sparse64.cu"])),replace=True)
if __name__=="__main__":
    main()
