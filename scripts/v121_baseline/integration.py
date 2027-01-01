"""High-precision integrated gradients for raw logits on straight paths."""
from origin import (OUT,HERE,ROOT,OLD,LEGACY,sha,array_sha,require,read,rows,now,save_npz,store,put,
                    csv_data,hashes,digest)
import acceptance
import reference
import numpy as np
from rootcellai.cohort import STUDIES,LABELS,SEED,Cohort
from representations import matrix,load_mlp,infer
from ig_integrate import (rule, direct, endpoint, stats, residuals, FOCUS, LOW, HIGH, LEGACY as MID32,
                          UNIFORM, MAIN, CLASS, torch_cpu)
from ig_paths import ordering

NATIVE="power4_gl256_native_endpoints"
MODELS=("mlp11","mlp16")
OLDIG=OLD/"ig_integrals"


def code():
    return [HERE/k for k in ("acceptance.py","reference.py","network.py","original_cpu.py","extract.py",
            "integration.py")] + [ROOT/"scripts/diagnostics"/k for k in ("ig_integrate.py","ig_paths.py",
            "representations.py","check_integrals.py")] + [acceptance.PASS,acceptance.TABLE,OLDIG/"audit.json",
            OLD/"IG_METHOD_2026-12-27.md",OLD/"ig_checks/native_endpoint.csv",
            OLD/"ig_paths/checked/samples.csv",ROOT/"configs/agi_features.csv",reference.PANEL/"endodermis.csv",
            *[acceptance.D/f"out{i}.npz" for i in range(4)],
            *[OLDIG/f"out{i}.npz" for i in range(4)],
            *[reference.OLD_CTRL/f"out{i}-full-mlp.npz" for i in range(4)]]


def reference_rows(c,tr,o):
    """Fixed stratified samples in closed-cohort order, identical for the two models."""
    require(np.array_equal(tr,np.flatnonzero(c.study!=o)) and CLASS==2 and SEED==20261222,
            "Reference training population")
    pieces=[]
    for k in range(6):
        if k==CLASS:
            continue
        candidates=tr[c.label[tr]==k]
        rng=np.random.default_rng([SEED,o,k])
        pieces.append(rng.choice(candidates,size=10,replace=False))
    indices=np.sort(np.concatenate(pieces)).astype("<i8")
    require(np.array_equal(np.bincount(c.label[indices],minlength=6),[10,10,0,10,10,10])
            and len(set(indices))==50 and (c.study[indices]!=o).all(), "Reference leakage")
    return indices


def get_fold(o,model="mlp11"):
    import network
    torch=network.setup(6)
    c=Cohort()
    with np.load(acceptance.D/f"out{o}.npz",allow_pickle=False) as f:
        saved={k:f[k] for k in f.files}
    prior=reference.archived(reference.OLD_CTRL/f"out{o}-full-mlp.npz")
    reference.same_inputs(saved,prior)
    primary=np.flatnonzero(c.label[saved["query"]]==CLASS)
    ix=saved["query"][primary]
    require(np.array_equal(ix,np.flatnonzero((c.study==o)&(c.label==CLASS))),"Endodermis identifiers")
    with np.load(OLDIG/f"out{o}.npz",allow_pickle=False) as data:
        require(np.array_equal(data["query"][data["primary"]],ix) and
                np.array_equal(saved["genes"],data["genes"]),"Original population")
    xq=matrix(c,saved["query"],saved)
    if model=="mlp11":
        net=network.restore(saved,6)
        z=network.predict(net,xq,False)
        require(np.array_equal(z,saved["logits"]),"Eleven-tensor native forward")
    else:
        require(model=="mlp16","Model name")
        net=load_mlp(prior)
        infer(net,xq,prior["logits"])
    x=torch.from_numpy(xq[primary])
    del xq
    ids=np.array([r["stable_id"] for r in rows(ROOT/"data/processed/closed.csv")])
    sample=np.array(ordering(ids[ix],np.ones(len(ix),dtype=bool))[:5],dtype=int)
    expected=[int(x["closed_row"]) for x in rows(OLD/"ig_paths/checked/samples.csv")
              if x["study"]==STUDIES[o]]
    require(np.array_equal(ix[sample],expected),"Fixed gradient checks")
    refs=reference_rows(c,saved["train"],o)
    baseline=torch.from_numpy(matrix(c,refs,saved))
    meta=dict(query=ix,genes=saved["genes"],preview=sample,refs=refs,ref_class=c.label[refs],
              ref_study=c.study[refs])
    return net,x,baseline,meta


def linear_rule(nodes=256):
    require(nodes in (128,256,512),"Composite rule")
    panels=nodes//16
    u,v=np.polynomial.legendre.leggauss(16)
    alpha=((np.arange(panels)[:,None]+(u+1)/2)/panels).ravel()
    weights=np.tile(v/(2*panels),panels)
    require(np.all(np.diff(alpha)>0) and alpha.min()>0 and alpha.max()<1,"Node bounds")
    np.testing.assert_allclose([weights@alpha**k for k in range(10)],[1/(k+1) for k in range(10)],
                               atol=1e-14,rtol=1e-14)
    return alpha,weights


def quadrature(nodes):
    import torch
    arrays=linear_rule(nodes) if isinstance(nodes,int) else rule(nodes)
    return tuple(torch.as_tensor(a,dtype=torch.float64) for a in arrays)


def after_affine(net,h):
    """Original network from the first affine output onward, with dropout disabled."""
    a=net.stem[1:](h)
    return net.head(net.main(a)+net.skip(a))[:,CLASS]


def integrate(net,x,b,aw):
    """Factor out only the constant first weight matrix. No use of endpoint differences."""
    import torch
    from torch.nn.functional import linear
    require(not net.training and not any(v.requires_grad for v in net.parameters())
            and x.dtype==torch.float64 and x.device.type=="cpu" and b.dtype==x.dtype, "Numerical contract")
    a,w=aw
    first=net.stem[0]
    displacement=x-b
    start=first(b)
    direction=linear(displacement,first.weight)
    acc=torch.zeros_like(direction)
    for aa,ww in zip(a.split(32),w.split(32),strict=True):
        hidden=(start+aa[:,None,None]*direction).detach().requires_grad_()
        values=after_affine(net,hidden.flatten(0,1))
        grad,=torch.autograd.grad(values.sum(),hidden)
        acc+=(grad*ww[:,None,None]).sum(0)
    return displacement*(acc@first.weight),acc


def direct_nonzero(net,x,b,aw):
    """Independent full input-space derivative at every quadrature node."""
    import torch
    a,w=aw
    dx=x-b
    total=torch.zeros_like(x)
    for aa,ww in zip(a.split(16),w.split(16),strict=True):
        xx=(b+aa[:,None,None]*dx).flatten(0,1).detach().requires_grad_()
        gradients,=torch.autograd.grad(net(xx)[:,CLASS].sum(),xx)
        total+=(gradients.view(len(aa),*x.shape)*ww[:,None,None]).sum(0)
    return dx*total


def geometry(x,b):
    """Closest point to the standardized origin along each closed segment."""
    import torch
    displacement=x-b
    t=(-(displacement*b).sum(1)/displacement.square().sum(1)).clamp(0,1)
    closest=(b+t[:,None]*displacement).norm(dim=1)
    low=torch.minimum(x.norm(dim=1),b.norm(dim=1))
    require(bool(torch.isfinite(closest).all() and (closest>0).all() and (low>0).all()),
            "A real-cell path crosses zero")
    return closest,t,closest/low


def path_variation(net,x,b):
    """Descriptive dense forward grid for the 20 preselected targets and their references."""
    import torch
    from torch.nn.functional import linear
    grid=np.unique(np.r_[0.,np.geomspace(1e-7,.01,256),.01,np.linspace(.01,1.,745),1.])
    a=torch.from_numpy(grid)
    with torch.no_grad():
        start=net.stem[0](b)
        signal=linear(x-b,net.stem[0].weight)
        parts=[]
        for t in a.split(64):
            h=start+t[:,None,None]*signal
            parts.append(after_affine(net,h.flatten(0,1)).reshape(len(t),len(x)))
        z=torch.cat(parts).numpy().T
        np.testing.assert_allclose(z[:,-1],net(x)[:,CLASS].numpy(),atol=1e-10,rtol=1e-10)
        np.testing.assert_allclose(z[:,0],net(b.expand_as(x))[:,CLASS].numpy(),atol=1e-10,rtol=1e-10)
    tv=np.abs(np.diff(z,axis=1))
    f=tv[:,grid[1:]<=.01].sum(1)/tv.sum(1)
    return f,grid,z


def compare_vectors(a,b):
    diff=(a-b).abs()
    return dict(l1=diff.sum(1).numpy(),max_feature=diff.amax(1).numpy(),
                sum_abs=(a-b).sum(1).abs().numpy())


def checked_native(tensor):
    import torch
    require(tensor.dtype==torch.float32 and torch.isfinite(tensor).all(),"Native endpoint")
    return tensor.detach().numpy()
