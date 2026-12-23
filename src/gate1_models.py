"""Frozen classifiers. Return logits for probability models and correlations for Centroid."""
import numpy as np

from .runtime import THREADS, configure_cuda, require

N_CLASSES = 6
PARAMS = {
    "centroid": {"similarity": "Pearson", "tie_break": "first"},
    "logreg": {"C": 1.0, "solver": "lbfgs", "max_iter": 1000, "l1_ratio": 0.0},
    "lgbm": {"objective": "multiclass", "num_class": N_CLASSES, "n_estimators": 200,
             "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 20,
             "feature_fraction": 0.8, "deterministic": True, "force_col_wise": True,
             "device_type": "cpu", "n_jobs": THREADS, "verbosity": -1},
    "mlp": {"widths": [256, 128], "dropout": 0.2, "activation": "SiLU",
            "normalization": "LayerNorm", "skip": "linear 256 to 128",
            "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4,
            "batch_size": 512, "epochs": 30, "device": "cuda:0", "dtype": "float32"},
}


def unit_rows(x):
    centered = x - x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    require(np.all(norms > 0), "Undefined Pearson correlation")
    return centered / norms


def fit(model, x, y, seed):
    """All arguments are training-side inputs. No early stopping or validation callback."""
    require(x.dtype == np.float32 and np.array_equal(np.unique(y), np.arange(N_CLASSES)),
            "Training dtype or class support")
    config = PARAMS[model]
    if model == "centroid":
        centers = np.stack([x[y == k].mean(axis=0) for k in range(N_CLASSES)])
        return unit_rows(centers), {"centers": centers}, {"parameters": centers.size}
    if model == "logreg":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(**config, random_state=seed).fit(x, y)
        require(np.array_equal(clf.classes_, np.arange(N_CLASSES)), "LogReg class order")
        require(int(clf.n_iter_.max()) < config["max_iter"], "LogReg iteration limit")
        return clf, {"coef": clf.coef_, "intercept": clf.intercept_}, {
            "parameters": clf.coef_.size + clf.intercept_.size, "iterations": clf.n_iter_.tolist()}
    if model == "lgbm":
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(**config, random_state=seed).fit(x, y)
        require(np.array_equal(clf.classes_, np.arange(N_CLASSES)), "LightGBM class order")
        booster = clf.booster_
        return booster, {"booster": np.frombuffer(booster.model_to_string().encode(), dtype="u1")}, {
            "trees": booster.num_trees(), "iterations": booster.current_iteration()}
    require(model == "mlp", "Unknown model")
    return fit_mlp(x, y, seed, config)


def residual_mlp(torch, width, config):
    """Shared module for training and loading frozen weights for attribution."""
    nn = torch.nn

    class ResidualMLP(nn.Module):
        def __init__(self):
            super().__init__()
            a, b = config["widths"]
            self.stem = nn.Sequential(nn.Linear(width, a), nn.LayerNorm(a),
                                      nn.SiLU(), nn.Dropout(config["dropout"]))
            self.main = nn.Linear(a, b)
            self.skip = nn.Linear(a, b, bias=False)
            self.head = nn.Sequential(nn.LayerNorm(b), nn.SiLU(),
                                      nn.Dropout(config["dropout"]), nn.Linear(b, N_CLASSES))

        def forward(self, inputs):
            h = self.stem(inputs)
            return self.head(self.main(h) + self.skip(h))

    return ResidualMLP().to(device=config["device"], dtype=torch.float32)


def fit_mlp(x, y, seed, config):
    torch = configure_cuda(seed)
    nn = torch.nn
    device = config["device"]
    net = residual_mlp(torch, x.shape[1], config)
    opt = torch.optim.AdamW(net.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    features = torch.from_numpy(x).to(device)
    labels = torch.from_numpy(y).to(device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    net.train()
    losses = []
    for _ in range(config["epochs"]):
        order = torch.randperm(len(x), generator=generator).to(device)
        total = torch.zeros((), device=device)
        for idx in order.split(config["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(features[idx]), labels[idx])
            loss.backward()
            opt.step()
            total += loss.detach() * len(idx)
        losses.append(total.item() / len(x))
        require(np.isfinite(losses[-1]), "Non-finite MLP training loss")
    net.eval()
    weights = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
    return net, weights, {"parameters": sum(v.size for v in weights.values()), "train_loss": losses}


def raw_scores(model, fitted, x):
    if model == "centroid":
        scores = unit_rows(x) @ fitted.T
    elif model == "logreg":
        scores = fitted.decision_function(x)
    elif model == "lgbm":
        scores = fitted.predict(x, raw_score=True, num_threads=THREADS)
    else:
        require(model == "mlp", "Unknown model")
        import torch
        with torch.inference_mode():
            scores = torch.cat([fitted(v.to("cuda:0")) for v in
                                torch.from_numpy(x).split(PARAMS[model]["batch_size"])]).cpu().numpy()
    require(scores.shape == (len(x), N_CLASSES) and np.isfinite(scores).all(), "Invalid scores")
    return scores
