"""CPU classifiers using the fixed RootCellAI v1.2.1 hyperparameters."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize

from .cohort import SEED


def neural(x, y, q, epochs=30, seed=SEED):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)

    class ResidualMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Linear(x.shape[1], 256), nn.LayerNorm(256), nn.SiLU())
            self.main = nn.Sequential(nn.Dropout(.2), nn.Linear(256,128), nn.LayerNorm(128),
                                      nn.SiLU(), nn.Dropout(.2), nn.Linear(128,128))
            self.skip = nn.Linear(256, 128)
            self.head = nn.Sequential(nn.LayerNorm(128), nn.SiLU(), nn.Dropout(.2),
                                      nn.Linear(128, len(np.unique(y))))

        def forward(self, inputs):
            h = self.stem(inputs)
            return self.head(self.main(h) + self.skip(h))

        def embed(self, inputs):
            h = self.stem(inputs)
            return self.head[:-1](self.main(h) + self.skip(h))

    net = ResidualMLP()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    features, labels = torch.from_numpy(x), torch.from_numpy(y)
    losses = []
    for epoch in range(epochs):
        total = 0.
        for idx in torch.randperm(len(y), generator=generator).split(512):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(features[idx]), labels[idx])
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total/len(y))
        if not np.isfinite(losses[-1]):
            raise ValueError("Nonfinite training loss")
        if epoch == 0 or (epoch+1) % 5 == 0:
            print("epoch", epoch + 1, "of", epochs, flush=True)
    net.eval()
    with torch.inference_mode():
        def embed(x):
            return torch.cat([net.embed(t) for t in x.split(512)])
        a, b = embed(features), embed(torch.from_numpy(q))
        scores = net.head[-1](b).numpy()
        weights = {"weight_" + k: v.numpy() for k, v in net.state_dict().items()}
        return scores, normalize(a.numpy()), normalize(b.numpy()), dict(loss=losses, **weights)


def fit(name, x, y, q):
    classes, y = np.unique(y, return_inverse=True)
    y = y.astype(np.int64)
    if len(classes) != 5:
        raise ValueError("Expected five known classes")
    if name == "mlp":
        return neural(x, y, q)
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(C=1., solver="lbfgs", max_iter=1000, l1_ratio=0., random_state=SEED)
        model.fit(x, y)
        if model.n_iter_.max() >= 1000:
            raise RuntimeError("Logistic regression did not converge")
        scores = model.decision_function(q)
    elif name == "lightgbm":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(objective="multiclass", num_class=5, n_estimators=200,
                              learning_rate=.05, num_leaves=31, min_child_samples=20,
                              feature_fraction=.8, deterministic=True, force_col_wise=True,
                              device_type="cpu", n_jobs=4, verbosity=-1, random_state=SEED)
        model.fit(x, y)
        scores = model.predict(q, raw_score=True, num_threads=4)
    else:
        raise ValueError(name)
    pca = PCA(n_components=50, svd_solver="randomized", random_state=SEED)
    pca.fit(x)
    return scores, pca.transform(x), pca.transform(q), {}
