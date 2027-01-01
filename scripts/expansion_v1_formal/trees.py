"""One public Dataset construction with parallel per-column scratch in LightGBM."""
from common import NATIVE, require, Path
import os,ctypes
def native_scratch():
    # Windows MinGW reads the process' initial MSVCRT environment.
    getenv=ctypes.CDLL("msvcrt.dll").getenv
    getenv.argtypes=[ctypes.c_char_p]
    getenv.restype=ctypes.c_char_p
    require(getenv(b"ROOTCELL_DENSE_STREAM")==b"1","Native streaming environment not inherited")

import lightgbm as lgb
import numpy as np

from common import SEED, MIB, guard, require

require(Path(lgb.__file__).resolve().is_relative_to(NATIVE) and lgb.__version__=="4.7.0"
        and os.environ.get("ROOTCELL_DENSE_STREAM")=="1","Unverified LightGBM runtime")


def params(n,k=5):
    return dict(objective="multiclass", num_class=k, learning_rate=.05, num_leaves=31,
                min_child_samples=20, feature_fraction=.8, deterministic=True, force_col_wise=True,
                device_type="cpu", n_jobs=n, verbosity=-1, random_state=SEED, metric="None",
                bin_construct_sample_cnt=200000)


def dataset(x,y,config):
    require(x.dtype==np.float32 and x.flags.c_contiguous and len(x)==len(y),"Training shape")
    native_scratch()
    guard(512*MIB)
    d=lgb.Dataset(x,label=y,params=config,free_raw_data=False).construct()
    require(d.data is x and d.num_feature()==x.shape[1] and d.num_data()==len(y),"One-shot binning")
    return d

def fit_tree(x, y,n,k):
    require(x.shape == (len(y), 2000) and np.array_equal(np.unique(y), np.arange(k)), "Fit dimensions")
    config = params(n,k)
    data = dataset(x, y, config)
    model = lgb.train(config, data, num_boost_round=200)
    require(model.num_trees() == 200*k and model.num_feature() == 2000, "Unexpected booster")
    return model


def native(model):
    return np.frombuffer(model.model_to_string().encode("utf8"), np.uint8).copy()


def restore(body):
    return lgb.Booster(model_str=body.tobytes().decode("utf8"))


def tree_logits(model, q,n):
    return model.predict(q, raw_score=True, num_threads=n)
