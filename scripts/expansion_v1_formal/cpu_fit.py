"""CPU fitting kernels. External data and evaluation are outside this module."""
import contextlib
import importlib.util
import random
import statistics
import time

import numpy as np
from scipy.optimize import minimize
from sklearn._loss.loss import HalfMultinomialLoss
from sklearn.linear_model._linear_loss import LinearModelLoss
from threadpoolctl import threadpool_limits, threadpool_info
import torch

from common import SEED, PORT, guard, require, sha, now, note, CHOICES, PROC, GIB

require(sha(PORT) == "91791775b1f6b7d81d949c1b04b1fdc28dca453c416acef10a215b5a93b5cbfd", "MLP port")
_spec = importlib.util.spec_from_file_location("v121_architecture", PORT)
_arch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_arch)
import os
require(torch.version.cuda and tuple(map(int,torch.version.cuda.split("."))) >= (12,8), "Require CUDA >= 12.8")
torch.backends.cudnn.benchmark = False
torch.backends.fp32_precision = "ieee"
torch.backends.cuda.matmul.fp32_precision = "ieee"
require(torch.cuda.is_available() and torch.cuda.get_device_capability(0)==(12,0)
        and "sm_120" in torch.cuda.get_arch_list() and "5060 Laptop" in torch.cuda.get_device_name(0), "Blackwell CUDA")
require(os.environ.get("CUBLAS_WORKSPACE_CONFIG")==":4096:8" and torch.backends.fp32_precision=="ieee"
        and torch.backends.cuda.matmul.fp32_precision=="ieee" and not torch.backends.cudnn.benchmark, "IEEE mode")
DEVICE="cuda:0"
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
LR_BLOCK = 8192
EVAL_BATCH = 8192
TRAIN_BATCH = 512


@contextlib.contextmanager
def threads(n):
    require(type(n) is int and n in CHOICES, "Invalid thread count")
    old = torch.get_num_threads()
    with threadpool_limits(limits=n):
        torch.set_num_threads(n)
        try:
            # Intel's serial compatibility DLL exports stub symbols, never a worker pool.
            settings = [(p["internal_api"], p["num_threads"]) for p in threadpool_info()
                        if os.path.basename(p["filepath"]).lower() != "libiompstubs5md.dll"]
            require(settings and all(v == n for _, v in settings) and torch.get_num_threads() == n
                    and torch.get_num_interop_threads() == 1, "Incorrect numerical pools")
            yield settings
        finally:
            torch.set_num_threads(old)


def seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def make_net(classes=5):
    seed()
    require(classes in (5, 6), "Invalid width")
    _arch.N_CLASSES = classes
    net = _arch.residual_mlp(torch, 2000, dict(_arch.CONFIG,device=DEVICE))
    require(len(net.state_dict()) == 11 and sum(p.numel() for p in net.parameters()) ==
            (579333 if classes == 5 else 579462), "MLP graph")
    return net


def update(net, opt, x, y):
    opt.zero_grad(set_to_none=True)
    logits = net(x)
    loss = torch.nn.functional.cross_entropy(logits,y)
    loss.backward()
    opt.step()
    return logits.detach(),loss.detach()


def train_net(x, y, classes):
    require(x.shape==(len(y),2000) and x.dtype==np.float32 and y.dtype==np.int64
            and np.array_equal(np.unique(y), np.arange(classes)), "Training support")
    net = make_net(classes)
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.0001)
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    features, target = torch.from_numpy(x).to(DEVICE), torch.from_numpy(y).to(DEVICE)
    net.train()
    for epoch in range(30):
        total = torch.zeros((),device=DEVICE)
        for rows in torch.randperm(len(y), generator=rng).to(DEVICE).split(TRAIN_BATCH):
            _, loss = update(net,opt,features[rows],target[rows])
            total += loss*len(rows)
        require(torch.isfinite(total).item(), "Nonfinite training loss")
        guard()
        note("mlp_epoch",epoch=epoch+1,allocated=torch.cuda.memory_allocated())
    net.eval().requires_grad_(False)
    return net, features


def weights(net):
    return {k: v.detach().cpu().numpy().copy() for k, v in net.state_dict().items()}


def restore_net(data):
    net = make_net(len(data["classes"]))
    net.load_state_dict({k: torch.from_numpy(data[k]) for k in net.state_dict()}, strict=True)
    return net.eval().requires_grad_(False)


@torch.inference_mode()
def embedding(net,x,*,query=False):
    require(not net.training and x.dtype==torch.float32 and x.is_cuda, "Forward settings")
    a = torch.empty((len(x),128),device=DEVICE)
    z = torch.empty((len(x),net.head[-1].out_features),device=DEVICE) if query else None
    for i in range(0,len(x),EVAL_BATCH):
        sl = slice(i,i+EVAL_BATCH)
        h = net.stem(x[sl])
        act = net.head[:-1](net.main(h)+net.skip(h))
        a[sl] = act
        if query:
            z[sl] = net.head[-1](act)
    return a.cpu().numpy(), z.cpu().numpy() if query else None


def block_objective(x, y, n_threads, k, buf):
    """Sum unnormalised loss and gradient in ascending row order, no float64 copy of X."""
    n=len(y)
    require(x.shape==(n,2000) and x.dtype==np.float32 and x.flags.c_contiguous
            and y.dtype==np.int64 and np.array_equal(np.unique(y),np.arange(k))
            and buf.shape==(LR_BLOCK,2000) and buf.dtype==np.float64 and n_threads in CHOICES,
            "LogReg schema")
    probs=np.empty((LR_BLOCK,k),np.float64)
    logden=np.empty(LR_BLOCK,np.float64)
    term=np.empty(LR_BLOCK,np.float64)
    idx=np.arange(LR_BLOCK,dtype=np.intp)
    dw=np.empty((k,2000),np.float64,order="F")
    db=np.empty(k,np.float64)
    accum=np.empty((k,2001),np.float64,order="F")
    def value_gradient(w):
        mat=w.reshape((k,2001),order="F")
        W=mat[:,:-1]
        val=0.
        accum.fill(0.)
        for i in range(0,n,LR_BLOCK):
            m=min(LR_BLOCK,n-i)
            part=buf[:m]
            np.copyto(part,x[i:i+m])
            z=probs[:m]
            np.matmul(part,W.T,out=z)
            z += mat[:,-1]
            cols=y[i:i+m]
            rows=idx[:m]
            t=term[:m]
            den=logden[:m]
            np.max(z,axis=1,out=den)
            z-=den[:,None]
            np.negative(z[rows,cols],out=t)
            np.exp(z,out=z)
            np.sum(z,axis=1,out=den)
            z/=den[:,None]
            np.log(den,out=den)
            t+=den
            val+=t.sum()
            z[rows,cols]-=1.
            np.matmul(z.T,part,out=dw)
            np.sum(z,axis=0,out=db)
            accum[:,:-1]+=dw
            accum[:,-1]+=db
        val+=.5*np.dot(w[:-k],w[:-k])
        accum[:,:-1]+=W
        accum[:]/=n
        # The solver owns this small Jacobian. Do not alias its previous iterate.
        return val/n,accum.flatten(order="F")
    return value_gradient

def solve(objective,k,iterations=1000):
    return minimize(objective,np.zeros(k*2001),method="L-BFGS-B",jac=True,
            options=dict(gtol=1e-4,ftol=64*np.finfo(float).eps,maxiter=iterations,maxls=50))

def train_logreg(x,y,n_threads,k=5,*,iterations=1000):
    seed()
    buf=np.empty((LR_BLOCK,2000),dtype=np.float64)
    res=solve(block_objective(x,y,n_threads,k,buf),k,iterations)
    del buf
    if iterations == 1000:
        note("logreg", iterations=int(res.nit), converged=bool(res.success), reason=str(res.message))
        require(res.success and res.nit < 1000, "L-BFGS did not converge")
    else:
        require(res.nit == iterations, "Unequal short timing workload")
    mat = res.x.reshape((k, 2001), order="F")
    return dict(coef=mat[:, :-1].copy(order="C"), intercept=mat[:, -1].copy())


def linear_logits(params, q):
    z = np.empty((len(q), len(params["intercept"])), dtype=np.float64)
    buf=np.empty((min(len(q),LR_BLOCK),2000),np.float64)
    for i in range(0,len(q),LR_BLOCK):
        m=min(LR_BLOCK,len(q)-i)
        np.copyto(buf[:m],q[i:i+m])
        np.matmul(buf[:m],params["coef"].T,out=z[i:i+m])
        z[i:i+m]+=params["intercept"]
    return z

def objective_test(n_threads):
    """Independent synthetic reference, including actual L-BFGS-B stopping points."""
    rng=np.random.default_rng(SEED)
    x=rng.standard_normal((4096,2000),dtype=np.float32)
    x64=x.astype(np.float64)
    results={}
    with threads(n_threads):
        for k in (5,6):
            y=rng.integers(0,k,len(x),dtype=np.int64)
            y64=y.astype(np.float64)
            base=LinearModelLoss(base_loss=HalfMultinomialLoss(n_classes=k),fit_intercept=True)
            def reference(w):
                return base.loss_gradient(w,x64,y64,n_threads=n_threads,l2_reg_strength=1./len(y))
            fn=block_objective(x,y,n_threads,k,np.empty((LR_BLOCK,2000),np.float64))
            w=rng.normal(0,.02,k*2001)
            a,b=fn(w)
            c,d=reference(w)
            fast=solve(fn,k)
            ref=solve(reference,k)
            errs=dict(objective=float(abs(a-c)),gradient=float(np.max(np.abs(b-d))),
                      converged_parameters=float(np.max(np.abs(fast.x-ref.x))),
                      final_objective=float(abs(fast.fun-ref.fun)))
            note("logreg_equivalence",classes=k,errors=errs)
            require(fast.success and ref.success and max(errs.values())<1e-11,
                    "HalfMultinomialLoss parity "+str(errs))
            results[str(k)]=dict(errors=errs,iterations=[int(fast.nit),int(ref.nit)])
            del fn
    return dict(input="synthetic only",shape=list(x.shape),tolerance=1e-11,seed=SEED,
                threads=n_threads,reference="HalfMultinomialLoss",results=results)
