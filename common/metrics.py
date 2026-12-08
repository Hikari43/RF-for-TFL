from __future__ import annotations

"""Small CPU correlation helpers used by exp3 plot-ready summaries."""

import numpy as np
import pandas as pd


def pearson_corr_np(x, y): 
    """Return Pearson correlation, or NaN when either vector is constant."""

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - np.mean(x)
    y = y - np.mean(y)
    denom = np.sqrt(np.sum(x * x) * np.sum(y * y))
    if denom == 0.0 or not np.isfinite(denom):
        return np.nan
    return float(np.sum(x * y) / denom)


def spearman_corr_np(x, y): 
    """Return Spearman correlation using average ranks for ties."""

    x_rank = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
    y_rank = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    return pearson_corr_np(x_rank, y_rank)
