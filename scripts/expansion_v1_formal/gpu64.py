"""Fixed-order CUDA float64 affine sparse logistic regression and certified exact kNN."""
from common import *
from cpu_fit import torch,DEVICE,seed,solve
import ctypes as C
import numpy as np
from sklearn.preprocessing import normalize
from functools import lru_cache

P,I=C.c_void_p,C.c_int
BINARY=OUT/"native/sparse64.cubin"

def compile_local():
    lib=C.CDLL(str(Path(torch.__file__).parent/"lib/nvrtc64_120_0.dll"))
    program=P()
    src=(HERE/"sparse64.cu").read_bytes()
    flags=[b"--gpu-architecture=sm_120",b"--std=c++17",b"--ftz=false",b"--prec-div=true",b"--fmad=false"]
    require(lib.nvrtcCreateProgram(C.byref(program),src,b"fold.cu",0,None,None)==0,"nvrtc init")
    ret=lib.nvrtcCompileProgram(program,len(flags),(C.c_char_p*len(flags))(*flags))
    size=C.c_size_t()
    lib.nvrtcGetProgramLogSize(program,C.byref(size))
    log=C.create_string_buffer(size.value)
    lib.nvrtcGetProgramLog(program,log)
    (LOG/"nvrtc.log").write_bytes(log.value)
    require(ret==0,"Compilation failure, logs/nvrtc.log")
    require(lib.nvrtcGetCUBINSize(program,C.byref(size))==0,"Binary size")
    data=C.create_string_buffer(size.value)
    require(lib.nvrtcGetCUBIN(program,data)==0,"Binary")
    lib.nvrtcDestroyProgram(C.byref(program))
    write(BINARY,data.raw)

@lru_cache(maxsize=1)
def module():
    torch.cuda.init()
    driver=C.WinDLL("nvcuda.dll")
    torch.empty(1,device=DEVICE)
    mod=P()
    raw=BINARY.read_bytes()
    require(driver.cuModuleLoadData(C.byref(mod),raw)==0,"CUDA local module")
    fun={}
    for name in ("pack","f5","f6","t5","t6"):
        f=P()
        require(driver.cuModuleGetFunction(C.byref(f),mod,name.encode())==0,name)
        fun[name]=f
    return driver,mod,fun

def launch(name,grid,block,*args):
    driver,mod,func=module()
    vals=[I(v) if isinstance(v,int) else P(v.data_ptr() if v is not None else 0) for v in args]
    argv=(P*len(vals))(*(C.addressof(v) for v in vals))
    err=driver.cuLaunchKernel(func[name],grid,1,1,block,1,1,0,P(torch.cuda.current_stream().cuda_stream),argv,None)
    require(err==0,"CUDA "+name+" error "+str(err))

def compress(x,base,trans):
    r,c=x.shape if not trans else x.T.shape
    ptr=torch.zeros(r+1,device=DEVICE,dtype=torch.int32)
    launch("pack",(r+3)//4,128,x,base,ptr,None,None,r,c,int(trans))
    ptr=ptr.cumsum(0,dtype=torch.int32)
    n=int(ptr[-1].item())
    require(0<n<2**31 and n*8+640*MIB<torch.cuda.mem_get_info()[0],"VRAM reserve")
    index=torch.empty(n,device=DEVICE,dtype=torch.int32)
    val=torch.empty(n,device=DEVICE,dtype=torch.float32)
    launch("pack",(r+3)//4,128,x,base,ptr,index,val,r,c,int(trans))
    return val,index,ptr

def objective(x,y,k):
    require(x.shape==(len(y),2000) and x.is_cuda and x.is_contiguous() and x.dtype==torch.float32,"Input")
    n=len(y)
    base=x.amin(0).contiguous()
    a=compress(x,base,False)
    at=compress(x,base,True)
    require(len(a[0])==len(at[0]),"CSC/CSR mismatch")
    note("affine_residual",size=len(a[0]),n=n,k=k)
    target=torch.as_tensor(y,dtype=torch.int64,device=DEVICE)
    onehot=(torch.arange(k,device=DEVICE)[None,:]==target[:,None]).double()
    baseline=base.double()
    z=torch.empty((n,k),dtype=torch.float64,device=DEVICE)
    grad=torch.empty((2001,k),dtype=torch.float64,device=DEVICE)
    # The closure retains two sparse orientations, not the float32 source matrix.
    def value_gradient(w):
        theta=torch.from_numpy(w.reshape(2001,k)).to(DEVICE)
        launch("f"+str(k),n,64,*a,base,theta,z)
        z.add_(theta[-1]+(baseline[:,None]*theta[:-1]).sum(0))
        z.sub_(z.amax(1,keepdim=True))
        correct=z.gather(1,target[:,None]).sum()
        z.exp_()
        denom=z.sum(1,keepdim=True)
        loss=denom.log().sum()-correct
        z.div_(denom).sub_(onehot)
        launch("t"+str(k),2000,256,*at,base,z,grad)
        grad[-1].copy_(z.sum(0))
        grad[:-1].add_(baseline[:,None]*grad[-1]).add_(theta[:-1])
        result=grad.cpu().numpy().ravel()
        result/=n
        return (loss.item()+.5*np.dot(w[:-k],w[:-k]))/n,result
    return value_gradient

def train_gpu(x,y,k):
    seed()
    fn=objective(x,y,k)
    res=solve(fn,k)
    note("logreg",nit=int(res.nit),nfev=int(res.nfev),success=bool(res.success),reason=str(res.message))
    require(res.success and res.nit<1000,"GPU L-BFGS-B did not converge")
    train_gpu.final_loss=float(res.fun)
    train_gpu.final_gradient=res.jac.copy()
    z=res.x.reshape(2001,k)
    return dict(coef=z[:-1].T.copy(order="C"),intercept=z[-1].copy())

@torch.inference_mode()
def exact_knn(ref,q,unit):
    """Certify the screened distance against all unretained rows; full double fallback."""
    if unit:
        ref,q=normalize(ref),normalize(q)
    r,d=ref.shape
    require(r>=50 and d in (50,128) and len(q)>0 and q.shape[1]==d,"KNN dimensions")
    a=torch.from_numpy(np.ascontiguousarray(ref)).to(DEVICE)
    b=torch.from_numpy(np.ascontiguousarray(q)).to(DEVICE)
    require(a.dtype==b.dtype==torch.float32 and torch.backends.cuda.matmul.fp32_precision=="ieee","IEEE")
    ad=a.double()
    rn=(ad*ad).sum(1)
    qd=b.double()
    qn=(qd*qd).sum(1)
    # For 50/128 terms in IEEE binary32 the rounded dot and squared norms
    # give |error| <= (d+12)*2^-23 * (||q||^2+||r||^2) + subnormal allowance.
    # Screen using a looser factor and the largest reference norm for every query.
    bound=(qn+rn.max())*((d+12)*2.**(-22))+1.e-25
    out=torch.empty(len(q),dtype=torch.float64,device=DEVICE)
    total=0
    tile=512
    screen=min(r,96)
    rn32=rn.float()
    for j in range(0,len(q),tile):
        xs=b[j:j+tile]
        xn=qn[j:j+tile,None]
        xx=qd[j:j+tile]
        k=min(screen+1,r)
        scores=torch.mm(xs,a.T)
        scores.mul_(-2.).add_(rn32).add_(xn.float())
        low,ids=torch.topk(scores,k,dim=1,largest=False,sorted=True)
        del scores
        cand=ids[:,:screen]
        delta=ad[cand]
        dist=delta.sub_(xx[:,None,:]).square_().sum(2)
        del delta
        kth=torch.topk(dist,50,dim=1,largest=False,sorted=True).values[:,-1].contiguous()
        if screen<r:
            uncertain=torch.nonzero(low[:,-1].double()<=kth+bound[j:j+tile]).flatten()
            total+=len(uncertain)
            for v in range(0,len(uncertain),128):
                ii=uncertain[v:v+128]
                exact=torch.cdist(xx[ii],ad,p=2,compute_mode="donot_use_mm_for_euclid_dist")
                kth[ii]=torch.topk(exact,50,dim=1,largest=False,sorted=True).values[:,-1].square()
                del exact
        out[j:j+tile]=kth.sqrt()
    note("knn_certificate",ref=r,queries=len(q),dimensions=d,full_double_fallback=total)
    result=out.cpu().numpy()
    require(np.isfinite(result).all(),"KNN distances")
    return result

if __name__=="__main__":
    compile_local()
