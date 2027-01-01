"""Scoring, calibration and selective prediction on plain arrays.

Modules here import only the standard library, NumPy, SciPy, scikit-learn and
each other (by relative import).
"""
from .contracts import Predictions

__all__ = ["Predictions"]
