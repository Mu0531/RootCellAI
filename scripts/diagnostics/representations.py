"""Reconstruct feature matrices and frozen neural representations for inference only."""
from guard import require
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from rootcellai.cohort import SEED
from rootcellai.uncertainty.distance import kth_distance

VIEWS = ("mlp_l2","mlp_raw","pca_l2","pca_raw")
EXTRA = ("mahal_mlp","mahal_pca")


def scale(x, saved):
    x -= saved["mean"]
    x /= saved["scale"]
    np.clip(x,-10,10,out=x)
    require(x.dtype==np.float32 and np.isfinite(x).all(),"Scaled matrix")
    return x


def matrix(c, rows, saved):
    return scale(c.transform(rows,saved["genes"]),saved)


def torch_cpu():
    import torch
    require(torch.version.cuda is None,"Expected pinned CPU build")
    torch.set_num_threads(4)
    if torch.get_num_interop_threads()!=1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return torch


def load_mlp(saved):
    torch=torch_cpu()
    from torch import nn
    state={k[len("weight_"):]:torch.from_numpy(saved[k]) for k in saved if k.startswith("weight_")}
    require(len(state)==16 and state["stem.0.weight"].shape==(256,2000),"MLP architecture")
    n=state["head.3.bias"].numel()
    require(n in (5,6),"Head width")

    class FrozenResidual(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem=nn.Sequential(nn.Linear(2000,256),nn.LayerNorm(256),nn.SiLU())
            self.main=nn.Sequential(nn.Dropout(.2),nn.Linear(256,128),nn.LayerNorm(128),
                                    nn.SiLU(),nn.Dropout(.2),nn.Linear(128,128))
            self.skip=nn.Linear(256,128)
            self.head=nn.Sequential(nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.2),nn.Linear(128,n))

        def after_stem(self,h):
            return self.head(self.main(h)+self.skip(h))

        def embed(self,x):
            h=self.stem(x)
            return self.head[:-1](self.main(h)+self.skip(h))

        def forward(self,x):
            return self.after_stem(self.stem(x))

    model=FrozenResidual()
    model.load_state_dict(state,strict=True)
    return model.cpu().eval().requires_grad_(False)


def embed(net,x):
    import torch
    with torch.inference_mode():
        return torch.cat([net.embed(b) for b in torch.from_numpy(x).split(512)]).numpy()


def infer(net,q,expected=None):
    import torch
    h=embed(net,q)
    with torch.inference_mode():
        logits=net.head[-1](torch.from_numpy(h)).numpy()
    require(np.isfinite(h).all() and np.isfinite(logits).all(),"Finite forward pass")
    if expected is not None:
        require(logits.dtype==expected.dtype and np.array_equal(logits,expected),
                f"Forward logits mismatch {float(np.max(abs(logits-expected)))}")
    return logits,h


def mahal_params(ref,y):
    x=ref.astype(float)
    classes=np.unique(y)
    require(len(classes)==5 and len(x)>len(classes),"Known class reference")
    centers=np.array([x[y==k].mean(axis=0) for k in classes])
    x-=centers[np.searchsorted(classes,y)]
    cov=(x.T@x)/(len(x)-len(classes))
    prec=np.linalg.pinv(cov,rcond=1e-12,hermitian=True)
    return centers,prec


def mahal_query(params,q):
    centers,prec=params
    result=np.full(len(q),np.inf)
    for center in centers:
        x=q-center
        d=np.einsum("ij,ij->i",x@prec,x)
        np.minimum(result,d,out=result)
    require(np.isfinite(result).all() and result.min()>-1e-7,"Mahalanobis score")
    return np.sqrt(np.maximum(result,0))


class Reference:
    """One training split. No classifier or threshold is fitted here."""
    def __init__(self,saved,x,y):
        self.net=load_mlp(saved)
        self.pca=PCA(n_components=50,svd_solver="randomized",random_state=SEED)
        self.pca.fit(x)
        self.training={}
        self.parameters={}
        for name,h in (("mlp",embed(self.net,x)),("pca",self.pca.transform(x))):
            self.training[name+"_raw"]=h
            self.training[name+"_l2"]=normalize(h)
            self.parameters[name]=mahal_params(h,y)

    def score(self,q,expected=None):
        z,h=infer(self.net,q,expected)
        scores={"logits":z}
        for key,features in (("mlp",h),("pca",self.pca.transform(q))):
            scores["mahal_"+key]=mahal_query(self.parameters[key],features)
            for suffix,values in (("_raw",features),("_l2",normalize(features))):
                name=key+suffix
                scores[name]=kth_distance(self.training[name],values,50)
        return scores
