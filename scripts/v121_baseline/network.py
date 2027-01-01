"""Strict input and output adapters. The imported model graph is unchanged."""
from origin import HERE, ROOT, OUT, require, sha, read, array_sha, now
import original_cpu as upstream
import extract
import numpy as np
from rootcellai.cohort import SEED

EXPECTED = ("stem.0.weight", "stem.0.bias", "stem.1.weight", "stem.1.bias",
            "main.weight", "main.bias", "skip.weight", "head.0.weight",
            "head.0.bias", "head.3.weight", "head.3.bias")
TOTAL = {5:579333, 6:579462}


def setup(n):
    require(n in TOTAL and SEED==20261222 and extract.check()==read(OUT/"port.json"), "Source or class count")
    upstream.N_CLASSES = n
    torch = upstream.configure_cuda(SEED)
    require(torch.get_num_threads()==4 and torch.get_num_interop_threads()==1 and
            torch.are_deterministic_algorithms_enabled() and torch.version.cuda is None
            and torch.get_default_dtype()==torch.float32 and upstream.CONFIG["device"]=="cpu",
            "Execution settings")
    return torch


def structure(net,n):
    require(tuple(net.state_dict())==EXPECTED and len(net.state_dict())==11
            and sum(p.numel() for p in net.parameters())==TOTAL[n]
            and all(p.device.type=="cpu" for p in net.parameters())
            and len(net.stem)==4 and net.stem[-1].p==net.head[2].p==.2
            and net.skip.bias is None and net.main.in_features==net.skip.in_features==256
            and net.main.out_features==net.skip.out_features==128 and net.head[-1].out_features==n,
            "Incorrect architecture")


def restore(saved,n):
    torch = setup(n)
    net = upstream.residual_mlp(torch, 2000, upstream.CONFIG)
    structure(net,n)
    state = {k:torch.from_numpy(saved[k]) for k in EXPECTED}
    require(all(v.dtype==torch.float32 for v in state.values()), "Weight dtype")
    net.load_state_dict(state,strict=True)
    return net.eval().requires_grad_(False)


def embed_batch(net,x):
    require(not net.training and all(not m.training for m in net.modules()),"Evaluation only")
    h = net.stem(x)
    return net.head[:-1](net.main(h)+net.skip(h))


def predict(net,q,features=True):
    import torch
    require(not net.training and q.dtype==np.float32,"Inference")
    with torch.inference_mode():
        chunks = torch.from_numpy(q).split(512)
        raw = torch.cat([net(b) for b in chunks])
        require(torch.isfinite(raw).all(),"Non-finite logits")
        if not features:
            return raw.numpy()
        h = torch.cat([embed_batch(net,b) for b in chunks])
        require(h.shape==(len(q),128) and torch.isfinite(h).all(),"Embedding")
        probe = torch.cat([net.head[-1](b) for b in h.split(512)])
        require(torch.equal(probe,raw),"Graph mismatch")
        return raw.numpy(), h.numpy()


def embed_train(net,x):
    import torch
    with torch.inference_mode():
        a = torch.cat([embed_batch(net,b) for b in torch.from_numpy(x).split(512)])
        require(a.shape==(len(x),128) and torch.isfinite(a).all(),"Training embedding")
        return a.numpy()


def train(x,y,n):
    torch = setup(n)
    require(x.shape==(len(y),2000) and x.dtype==np.float32 and y.dtype==np.int64 and
            np.array_equal(np.unique(y),np.arange(n)), "Training data")
    structure(upstream.residual_mlp(torch,2000,upstream.CONFIG),n)
    # The unmodified fit function reseeds before constructing the actual model.
    print(now(),"start",n,"classes",len(y),"cells",torch.__version__,flush=True)
    net,weights,meta = upstream.fit_mlp(x,y,SEED,upstream.CONFIG)
    structure(net,n)
    require(not net.training and tuple(weights)==EXPECTED and meta["parameters"]==TOTAL[n]
            and len(meta["train_loss"])==30 and torch.get_num_threads()==4 and
            torch.get_num_interop_threads()==1, "Fit contract")
    print(now(),"fitted",meta["parameters"],flush=True)
    return net, dict(**weights,loss=np.asarray(meta["train_loss"])), dict(
        seed=SEED,epochs=30,batch_size=512,parameters=TOTAL[n],classes=n,tensors=len(weights),
        device="cpu",threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),
        deterministic=torch.are_deterministic_algorithms_enabled(),version=str(torch.__version__),
        state_keys=list(weights),x_sha256=array_sha(x),y_sha256=array_sha(y),config=upstream.CONFIG)
