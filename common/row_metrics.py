from __future__ import annotations

"""Row-level exp3 metrics for RF attention-map approximations."""

import math

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .rf_signed_approx import (
    SIGNED_RF_APPROX_METHODS,
    log_abs_signed_diff_from_positive,
    normalize_signed_log_approx,
)


ROW_VECTOR_MSE_COLUMNS = [
    "sample_id",
    "layer_idx",
    "batch_idx",
    "head_idx",
    "query_idx",
    "method",
    "num_causal_keys",
    "x_abs",
    "y_norm",
    "log_x_abs",
    "log_y_norm",
]


def exp_float64_or_inf(log_value, *, log_float64_max: float | None = None): 
    """Exponentiate a log value for DataFrame output, saturating to `inf`."""

    if log_float64_max is None:
        log_float64_max = math.log(np.finfo(np.float64).max)
    log_value = float(log_value)
    if np.isnan(log_value):
        return np.nan
    if log_value == -math.inf:
        return 0.0
    if log_value >= log_float64_max:
        return math.inf
    return float(math.exp(log_value))


def compute_row_vector_mse( 
    *,
    layer_records,
    sample_rows_by_layer,
    sample_df,
    enabled_methods,
    gerf_aderf_torch_params,
    key_len: int,
    num_rf_seeds: int,
    base_rf_seed: int,
    device,
):
    """Compute exp3 row-vector MSE summaries for selected query rows.

    Inputs are torch tensors stored in `layer_records`. The heavy RF
    approximation work stays on `device`; conversion to Python scalars happens
    only when appending rows for the returned pandas DataFrames. Side effects:
    progress bars and optional CUDA cache clearing between layers.
    """

    unknown_methods = sorted(set(enabled_methods) - set(SIGNED_RF_APPROX_METHODS))
    if unknown_methods:
        raise KeyError(f"unknown enabled methods: {unknown_methods}")
    missing_params = [
        method for method in ("GERF", "ADERF")
        if method in enabled_methods and method not in gerf_aderf_torch_params
    ]
    if missing_params:
        raise KeyError(f"GERF/ADERF parameters are missing for enabled methods: {missing_params}")

    methods = {method: SIGNED_RF_APPROX_METHODS[method] for method in enabled_methods}
    row_vector_mse_records: list[dict] = []
    invalid_sample_ids_by_method: dict[str, set[int]] = {method: set() for method in methods}
    nonfinite_event_counts_by_method = {method: 0 for method in methods}
    row_causal_mask_bh_gpu = torch.ones((1, 1, 1, key_len), dtype=torch.bool, device=device)
    log_float64_max = math.log(np.finfo(np.float64).max)

    for record in tqdm(layer_records, desc="layers"):
        layer_idx = int(record["layer_idx"])
        layer_rows = sample_rows_by_layer[layer_idx]
        if not layer_rows:
            continue

        full_q_heads_layer = int(record["q_heads"])
        head_dim_layer = int(record["head_dim"])
        active_head_t = torch.arange(full_q_heads_layer, dtype=torch.long, device=device)

        Q = record["q"].to(device, non_blocking=True)
        K = record["k"].to(device, non_blocking=True)
        true_log_kernel = record["true_log_kernel"].to(device, non_blocking=True)
        true_softmax = record["true_softmax"].to(device, non_blocking=True)

        log_exp_sq_sums = {
            method: torch.full_like(true_log_kernel, -torch.inf, dtype=torch.float64, device=device)
            for method in methods
        }
        softmax_sq_sums = {
            method: torch.zeros_like(true_softmax, dtype=torch.float64, device=device)
            for method in methods
        }

        row_sample_ids = [int(x["sample_id"]) for x in layer_rows]
        row_layer_indices = [int(x["layer_idx"]) for x in layer_rows]
        row_batch_indices = [int(x["batch_idx"]) for x in layer_rows]
        row_head_indices = [int(x["head_idx"]) for x in layer_rows]
        row_query_indices = [int(x["query_idx"]) for x in layer_rows]
        row_b_t = torch.tensor(row_batch_indices, dtype=torch.long, device=device)
        row_h_t = torch.tensor(row_head_indices, dtype=torch.long, device=device)
        row_q_t = torch.zeros(len(layer_rows), dtype=torch.long, device=device)

        for seed_offset in tqdm(range(num_rf_seeds), desc=f"layer {layer_idx} RF seeds", leave=False):
            seed = base_rf_seed + seed_offset
            generator = torch.Generator(device=device)
            generator.manual_seed(int(seed))
            omega_full = torch.randn(
                (full_q_heads_layer, head_dim_layer),
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
            omega = omega_full.index_select(0, active_head_t)

            for method, approx_fn in methods.items():
                params_by_layer = gerf_aderf_torch_params.get(method)
                params = None if params_by_layer is None else {key: value[layer_idx] for key, value in params_by_layer.items()}
                log_abs_approx, sign_approx = approx_fn(Q, K, omega, params)
                log_abs_approx = log_abs_approx.masked_fill(~row_causal_mask_bh_gpu, -torch.inf)
                sign_approx = sign_approx.masked_fill(~row_causal_mask_bh_gpu, 0.0)
                approx_softmax = normalize_signed_log_approx(log_abs_approx, sign_approx, row_causal_mask_bh_gpu)

                log_abs_error = log_abs_signed_diff_from_positive(
                    log_abs_approx,
                    sign_approx,
                    true_log_kernel,
                    row_causal_mask_bh_gpu,
                )
                log_exp_sq_sums[method] = torch.logaddexp(log_exp_sq_sums[method], 2.0 * log_abs_error.double())
                softmax_sq_sums[method].add_((approx_softmax.double() - true_softmax.double()).pow(2))

                row_softmax_vals = approx_softmax[row_b_t, row_h_t, row_q_t, :]
                finite_row_softmax = torch.isfinite(row_softmax_vals).all(dim=-1).detach().cpu().tolist()
                if not all(finite_row_softmax):
                    bad_sample_ids = [
                        sample_id
                        for sample_id, is_finite in zip(row_sample_ids, finite_row_softmax)
                        if not is_finite
                    ]
                    invalid_sample_ids_by_method[method].update(bad_sample_ids)
                    nonfinite_event_counts_by_method[method] += int(len(bad_sample_ids))

                del log_abs_approx, sign_approx, log_abs_error, approx_softmax, row_softmax_vals
            del omega, omega_full

        for method in methods:
            log_exp_mse = log_exp_sq_sums[method] - math.log(float(num_rf_seeds))
            softmax_mse = softmax_sq_sums[method] / float(num_rf_seeds)
            invalid_ids = invalid_sample_ids_by_method[method]

            for local_i, sample_id in enumerate(row_sample_ids):
                if int(sample_id) in invalid_ids:
                    continue

                b_idx = row_b_t[local_i]
                h_idx = row_h_t[local_i]
                q_idx = row_q_t[local_i]
                log_entry_mse = log_exp_mse[b_idx, h_idx, q_idx, :]
                row_softmax_mse = softmax_mse[b_idx, h_idx, q_idx, :]

                log_x_abs = float(torch.logsumexp(log_entry_mse.double(), dim=0).detach().cpu())
                y_norm = float(row_softmax_mse.double().sum().detach().cpu())
                log_y_norm = float(math.log(y_norm)) if y_norm > 0.0 and math.isfinite(y_norm) else (-math.inf if y_norm == 0.0 else math.nan)

                row_vector_mse_records.append({
                    "sample_id": int(sample_id),
                    "layer_idx": int(row_layer_indices[local_i]),
                    "batch_idx": int(row_batch_indices[local_i]),
                    "head_idx": int(row_head_indices[local_i]),
                    "query_idx": int(row_query_indices[local_i]),
                    "method": method,
                    "num_causal_keys": int(key_len),
                    "x_abs": exp_float64_or_inf(log_x_abs, log_float64_max=log_float64_max),
                    "y_norm": y_norm,
                    "log_x_abs": log_x_abs,
                    "log_y_norm": log_y_norm,
                })

        del Q, K, true_log_kernel, true_softmax, log_exp_sq_sums, softmax_sq_sums
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    row_vector_mse_df = pd.DataFrame(row_vector_mse_records, columns=ROW_VECTOR_MSE_COLUMNS)
    if len(row_vector_mse_df):
        row_vector_mse_df = row_vector_mse_df.sort_values(["method", "layer_idx", "head_idx", "sample_id"]).reset_index(drop=True)

    invalid_sample_summary_df = pd.DataFrame([
        {
            "method": method,
            "excluded_query_rows": int(len(sample_ids)),
            "remaining_query_rows": int(len(sample_df) - len(sample_ids)),
            "nonfinite_row_events": int(nonfinite_event_counts_by_method[method]),
        }
        for method, sample_ids in invalid_sample_ids_by_method.items()
    ])

    return row_vector_mse_df, invalid_sample_summary_df
