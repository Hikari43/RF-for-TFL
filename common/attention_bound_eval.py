from __future__ import annotations

"""Evaluate selected-submatrix variance bounds into plot-ready DataFrames."""

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .attention_search import BoundSearchConfig
from .rf_variance import RfParams, log_variance_pairwise_torch


BOUND_DF_COLUMNS = ["trial", "seq_idx", "C", "delta", "lower_bound_factor", "log_lower_bound", "method", "log_V_max"]
BOUND_METHODS = ("PRF_hyp+", "RFF_D2", "GERF", "ADERF")


def attention_log_lower_bound_torch( 
    C: torch.Tensor,
    delta: torch.Tensor,
    *,
    selection_size: int,
    feature_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Torch version of the selected-pair lower-bound formula.

    `C` and `delta` are broadcastable tensors. The returned tensors have the
    same shape and dtype as `C`, and stay on the input device until callers
    explicitly build a pandas DataFrame.
    """

    lower_bound_factor = (1.0 / float(feature_dim)) - (
        1.0 + (float(selection_size) - 1.0) * torch.exp(-2.0 * delta)
    ) / float(selection_size)
    log_lower_bound = torch.full_like(C, -torch.inf)
    positive = lower_bound_factor > 0.0
    log_lower_bound = torch.where(positive, 2.0 * C + torch.log(lower_bound_factor), log_lower_bound)
    return log_lower_bound, lower_bound_factor


def evaluate_selected_submatrices( 
    trials: list[dict],
    q_by_seq: torch.Tensor,
    k_by_seq: torch.Tensor,
    *,
    config: BoundSearchConfig,
    gerf_params: RfParams,
    aderf_params: RfParams,
) -> pd.DataFrame:
    """Evaluate analytic log-variance maxima for selected submatrix trials.

    Torch tensor q/k inputs use the torch-first path and convert to NumPy only
    when building the returned pandas DataFrame.
    """

    if not trials:
        return pd.DataFrame(columns=BOUND_DF_COLUMNS)

    if not isinstance(q_by_seq, torch.Tensor) or not isinstance(k_by_seq, torch.Tensor):
        raise TypeError("q_by_seq and k_by_seq must be torch.Tensor inputs; NumPy fallback is intentionally unsupported.")

    device = q_by_seq.device
    q_source = q_by_seq.double()
    k_source = k_by_seq.double()
    seq_idx_t = torch.tensor([trial["seq_idx"] for trial in trials], dtype=torch.long, device=device)
    query_pos_t = torch.tensor([trial["query_positions"] for trial in trials], dtype=torch.long, device=device)
    key_pos_t = torch.tensor([trial["key_positions"] for trial in trials], dtype=torch.long, device=device)
    C_t = torch.tensor([trial["C"] for trial in trials], dtype=torch.float64, device=device)
    delta_t = torch.tensor([trial["delta"] for trial in trials], dtype=torch.float64, device=device)
    log_lower_bound_t, lower_factor_t = attention_log_lower_bound_torch(
        C_t,
        delta_t,
        selection_size=config.selection_size,
        feature_dim=config.feature_dim,
    )

    log_vmax_parts: dict[str, list[torch.Tensor]] = {method: [] for method in BOUND_METHODS}
    params_by_method = {"PRF_hyp+": None, "RFF_D2": None, "GERF": gerf_params, "ADERF": aderf_params}
    for start in tqdm(range(0, len(trials), config.variance_chunk_size), desc="analytic log V_max"):
        stop = min(start + config.variance_chunk_size, len(trials))
        seq_idx = seq_idx_t[start:stop]
        query_idx = query_pos_t[start:stop]
        key_idx = key_pos_t[start:stop]
        q = q_source[seq_idx[:, None], query_idx]
        k = k_source[seq_idx[:, None], key_idx]

        for method in BOUND_METHODS:
            log_values = log_variance_pairwise_torch(q, k, method, params_by_method[method])
            log_vmax_parts[method].append(torch.amax(log_values, dim=(1, 2)).detach().cpu())

    seq_idx_arr = seq_idx_t.detach().cpu().numpy()
    C_arr = C_t.detach().cpu().numpy()
    delta_arr = delta_t.detach().cpu().numpy()
    lower_factor_arr = lower_factor_t.detach().cpu().numpy()
    log_lower_bound_arr = log_lower_bound_t.detach().cpu().numpy()

    base = pd.DataFrame(
        {
            "trial": np.arange(len(trials), dtype=np.int64),
            "seq_idx": seq_idx_arr,
            "C": C_arr,
            "delta": delta_arr,
            "lower_bound_factor": lower_factor_arr,
            "log_lower_bound": log_lower_bound_arr,
        }
    )
    return pd.concat(
        [
            base.assign(method=method, log_V_max=torch.cat(parts).numpy().astype(np.float64))
            for method, parts in log_vmax_parts.items()
        ],
        ignore_index=True,
    )
