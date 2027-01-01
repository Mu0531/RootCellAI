"""Synthetic checks for tissue-level attribution and supplementary analyses."""
import math
import numpy as np
import pytest

from scripts.evaluate_attribution import pair, summary
from scripts.review_attribution import match, order
from src.attribution import bh, enrichment, ig, ranking, stability, tree
from src.baselines_models import PARAMS, residual_mlp
from src.attribution_common import CLASSES, STUDIES
from src.runtime import SEED, configure_cuda, cuda_available


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU not available")
def test_linear_cuda():
    t = configure_cuda(SEED)
    x = t.randn(16,2000,dtype=t.float32,device="cuda")
    w = t.randn(2000,dtype=t.float32,device="cuda")/math.sqrt(2000)
    class Linear(t.nn.Module):
        def forward(self, v):
            return (v @ w + .1)[:,None]
    phi, diff = ig(t,Linear().eval(),x,0)
    error = (phi.sum(1)-diff).abs()
    print("Linear IG max absolute",error.max().item())
    assert t.all(error <= 1e-5+1e-5*diff.abs())


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU not available")
def test_nonlinear_cuda_all_classes():
    t = configure_cuda(SEED)
    x = t.randn(16,64,dtype=t.float32,device="cuda")
    net = t.nn.Sequential(t.nn.Linear(64,32),t.nn.SiLU(),t.nn.Linear(32,6)).cuda().eval()
    assert CLASSES.index("Endodermis")==2
    for k in range(6):
        phi,diff = ig(t,net,x,k)
        error = (phi.sum(1)-diff).abs()
        print("Nonlinear IG",k,error.max().item())
        assert t.all(error <= .01*t.clamp(diff.abs(),min=1.))


@pytest.mark.skipif(not cuda_available(), reason="CUDA GPU not available")
def test_repository_mlp_repeat():
    t = configure_cuda(SEED)
    x = t.randn(16,2000,dtype=t.float32,device="cuda")
    net = residual_mlp(t,2000,PARAMS["mlp"]).eval()
    a,b = ig(t,net,x,2),ig(t,net,x,2)
    error = max((r-s).abs().max().item() for r,s in zip(a,b))
    print("Repeated CUDA IG max absolute",error)
    assert error==0.


def test_native_tree_additivity():
    import lightgbm as lgb
    x = np.random.default_rng(SEED).normal(size=(180,16)).astype(np.float32)
    y = np.arange(len(x))%6
    model = lgb.LGBMClassifier(objective="multiclass",n_estimators=4,n_jobs=12,
                                verbosity=-1,random_state=SEED).fit(x,y)
    phi, err = tree(model.booster_,x,2)
    assert phi.shape==x.shape and err.max()<1e-5


def test_enrichment_boundaries():
    b = {f"AT1G{i:05d}" for i in range(100)}
    for genes, top in [(set(),["AT1G00001"]),(b,["AT1G00001"]),({"AT1G00002"},[])]:
        r = enrichment(b,top,genes)
        assert not r["evaluable"] and r["p"] is None and r["bh_input"]==1
    assert enrichment(b,["AT1G00001"],{"AT1G00002"})["p"]==1
    assert enrichment(b,["AT1G00001"],{"AT1G00001"})["odds_ratio"]=="Inf"
    assert enrichment(b,[],set())["odds_ratio"] is None
    with pytest.raises(ValueError):
        enrichment(b,["AT1G00101"],{"AT1G00001"})


def test_bh_ties_and_placeholders():
    p = [.04,.001,.04]+[1.]*9
    np.testing.assert_allclose(bh(p),[.16,.012,.16]+[1.]*9)


def test_ranks_and_shared_zero():
    g = np.array(["C","B","A"])
    np.testing.assert_array_equal(ranking(g,np.array([0,1,1]),True),[2,1])
    a = dict(genes=g,scores=[0,2,2],top=["B","A"])
    b = dict(genes=["A","C","D"],scores=[1,0,9],top=["A","D"])
    r = stability(a,b)
    assert r["shared"]==2 and r["zeros_left"]==1 and r["jaccard"]==1/3
    assert np.isclose(r["spearman"],1)
    assert stability(a,dict(b,scores=[0,0,0]))["spearman"] is None


def test_matching_replacement_ties_and_empty():
    ids = np.array([str(i) for i in range(42)])
    cases = np.arange(42)<40
    umi = np.array([50]*40+[48,52])
    out = match(ids,umi,cases,~cases)
    assert len({i for i,j in out})==30 and {j for i,j in out}=={order(ids,~cases)[0]}
    assert all(j is None for _,j in match(ids,umi,cases,np.zeros(42,bool)))


def test_direction_and_exploratory_split():
    data = []
    for i,h in enumerate(STUDIES):
        pair(data,"model",h,{("x","A","y"):2,("x","B","y"):3},
             {("x","A","y"):1,("x","B","y"):3+i})
    out = {r["scope"]:r for r in summary(data) if r["state"]=="B-A" and r["series"]=="delta"}
    assert out["primary"]["mean"]==2.5
    assert out["exploratory_non_Denyer"]["K"]==3
    assert out["exploratory_Denyer"]["mean"]==2 and out["exploratory_Denyer"]["sd"] is None
