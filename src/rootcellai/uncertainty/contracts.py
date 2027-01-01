"""Array-only input contract shared by scoring, calibration and selection."""
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class Predictions:
    """Model outputs for n samples and k classes known to the model.

    scores         (n, k) logits, or probabilities if is_probability is True
    domain_id      (n,) study or batch of each sample
    y_true         (n,) class index in [0, k), or -1 for a class unseen in training
    embeddings     (n, d) representation used by distance-based scores
    """

    scores: np.ndarray
    domain_id: np.ndarray
    y_true: Optional[np.ndarray] = None
    embeddings: Optional[np.ndarray] = None
    is_probability: bool = False

    def __post_init__(self):
        if self.scores.ndim != 2 or not np.isfinite(self.scores).all():
            raise ValueError("scores must be a finite (n, k) array")
        n, k = self.scores.shape
        if self.domain_id.shape != (n,):
            raise ValueError("domain_id must have shape (n,)")
        if self.is_probability and not (
            (self.scores >= 0).all()
            and np.allclose(self.scores.sum(axis=1), 1, rtol=0, atol=1e-5)
        ):
            raise ValueError("probabilities must be non-negative and sum to 1")
        if self.y_true is not None and not (
            self.y_true.shape == (n,)
            and np.issubdtype(self.y_true.dtype, np.integer)
            and ((self.y_true >= -1) & (self.y_true < k)).all()
        ):
            raise ValueError("y_true must be an (n,) integer array with values in [-1, k)")
        if self.embeddings is not None and not (
            self.embeddings.ndim == 2
            and len(self.embeddings) == n
            and np.isfinite(self.embeddings).all()
        ):
            raise ValueError("embeddings must be a finite (n, d) array")
