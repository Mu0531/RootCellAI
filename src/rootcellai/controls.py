"""Six-class, paired gene exclusions using the original feature-selection scope."""
import numpy as np
from sklearn.preprocessing import StandardScaler

from .cohort import Cohort, GENES, LABELS, ROOT, SEED

PLAN = ROOT / "artifacts/controls/plan"
MODELS = ("mlp", "logreg", "lightgbm")
OUTER = tuple(f"out{i}" for i in range(4))
PANELS = ("full", "B", "C", "D")


def jobs():
    # Run the paired outer experiment first, preserving all training-only splits.
    for deletion in PANELS:
        for split in OUTER:
            for model in MODELS:
                yield split, deletion, model
    for rep in range(10):
        for split in OUTER:
            for key in PANELS[1:]:
                for model in MODELS:
                    yield split, f"{key}{rep:02d}", model
    for split in ([f"strat{n}" for n in range(1, 6)] +
                  [f"{key}{i}_{j}" for key in "AB" for i in range(4) for j in range(4) if i != j]):
        for deletion in PANELS:
            for model in MODELS:
                yield split, deletion, model


def partition(c, split):
    with np.load(PLAN / "splits.npz", allow_pickle=False) as z:
        code = z[split]
    train, query = np.flatnonzero(code == 0), np.flatnonzero(code == 1)
    if (len(code) != len(c.study) or not np.isin(code, [-1,0,1]).all() or
            not len(query) or not np.array_equal(np.unique(c.label[train]), np.arange(6))):
        raise ValueError("Invalid split")
    if split.startswith("out"):
        if not np.array_equal(code, (c.study == int(split[-1])).astype("i1")):
            raise ValueError("Outer membership")
    elif split[0] in "AB":
        holdout, inner = int(split[1]), int(split[-1])
        if not np.array_equal(code == -1, c.study == holdout):
            raise ValueError("Inner scope")
        if split[0] == "B" and not np.array_equal(code == 1, c.study == inner):
            raise ValueError("Inner study mismatch")
    elif not split.startswith("strat") or (code < 0).any():
        raise ValueError("Stratified membership")
    return train, query


def deletion_indices(split, deletion):
    if deletion == "full":
        return np.array([], dtype=int)
    if deletion not in PANELS and split not in OUTER:
        raise ValueError("Random deletions are restricted to outer folds")
    key = deletion if deletion in PANELS else split + "_" + deletion
    with np.load(PLAN / "deletions.npz", allow_pickle=False) as z:
        excluded = z[key]
    if (excluded.min() < 0 or excluded.max() >= GENES or
            len(np.unique(excluded)) != len(excluded)):
        raise ValueError("Invalid deletion list")
    return excluded


class ExclusionView:
    """Zero excluded columns before LOESS and ranking; leave UMI totals untouched."""
    features = Cohort.features
    variance = Cohort.variance

    def __init__(self, cohort, excluded):
        self.cohort = cohort
        self.study = cohort.study
        self.mask = np.zeros(GENES, dtype=bool)
        self.mask[excluded] = True

    def blocks(self, rows):
        for idx, x in self.cohort.blocks(rows):
            x.data[self.mask[x.indices]] = 0
            yield idx, x


def design(c, train, query, excluded):
    if np.intersect1d(train, query).size:
        raise ValueError("Shared cell")
    genes = ExclusionView(c, excluded).features(train)
    if len(np.unique(genes)) != 2000 or np.intersect1d(genes, excluded).size:
        raise ValueError("Exclusion or feature count mismatch")
    x = c.transform(train, genes)
    scaler = StandardScaler()
    for i in range(0, len(x), 512):
        scaler.partial_fit(x[i:i+512])
    q = c.transform(query, genes)
    for matrix in (x, q):
        matrix -= scaler.mean_
        matrix /= scaler.scale_
        np.clip(matrix, -10, 10, out=matrix)
        if not np.isfinite(matrix).all():
            raise ValueError("Invalid feature matrix")
    return x, q, dict(genes=genes, mean=scaler.mean_, scale=scaler.scale_)


def classify(model, x, y, q):
    if not np.array_equal(np.unique(y), np.arange(len(LABELS))):
        raise ValueError("Expected all six labels")
    if model == "mlp":
        from .models import neural
        logits, _, _, extras = neural(x, y, q)
        return logits, extras
    if model == "logreg":
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(C=1., solver="lbfgs", l1_ratio=0., max_iter=1000, random_state=SEED)
        lr.fit(x, y)
        if lr.n_iter_.max() >= 1000:
            raise RuntimeError("Logistic regression did not converge")
        return lr.decision_function(q), {}
    if model == "lightgbm":
        from lightgbm import LGBMClassifier
        tree = LGBMClassifier(objective="multiclass", num_class=6, n_estimators=200,
                             learning_rate=.05, num_leaves=31, min_child_samples=20,
                             feature_fraction=.8, deterministic=True, force_col_wise=True,
                             device_type="cpu", n_jobs=4, verbosity=-1, random_state=SEED)
        tree.fit(x, y)
        return tree.predict(q, raw_score=True, num_threads=4), {}
    raise ValueError("Unknown classifier")


def fit_task(task, destination):
    split, deletion, model = task
    if task not in set(jobs()):
        raise ValueError("Unregistered task")
    c = Cohort()
    train, query = partition(c, split)
    excluded = deletion_indices(split, deletion)
    x, q, state = design(c, train, query, excluded)
    print("prepared", task, len(train), len(query), len(excluded), flush=True)
    logits, weights = classify(model, x, c.label[train], q)
    if logits.shape != (len(query),6) or not np.isfinite(logits).all():
        raise ValueError("Invalid held-out logits")
    if deletion != "full" or split not in OUTER:
        weights = {}
    temp = destination.with_suffix(".npz.tmp")
    with temp.open("wb") as out:
        np.savez(out, train=train, query=query, excluded=excluded, logits=logits, **state, **weights)
    with np.load(temp, allow_pickle=False) as record:
        for key in record.files:
            if not np.isfinite(record[key]).all():
                raise ValueError("Invalid saved array: " + key)
    temp.replace(destination)
