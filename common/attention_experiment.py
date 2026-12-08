from __future__ import annotations

"""Thin exp2 orchestration over Qwen extraction, search, and bound evaluation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .attention_bound_eval import evaluate_selected_submatrices
from .attention_search import BoundSearchConfig, find_distinct_argmax_submatrices
from .qwen_attention import fit_gerf_aderf_for_qwen_head, selected_head_from_hidden_states


@dataclass(frozen=True)
class HeadSpec: 
    """Layer/head pair evaluated by an exp2 notebook."""

    layer_idx: int
    head_idx: int


def evaluate_qwen_head( 
    model,
    validation_input_ids: torch.Tensor,
    validation_outputs,
    train_input_ids_cpu: torch.Tensor,
    *,
    spec: HeadSpec,
    config: BoundSearchConfig,
    device: str,
    fit_model_batch_size: int,
):
    """Run the exp2 pipeline for one visible Qwen layer/head setting."""

    state = selected_head_from_hidden_states(
        model,
        validation_input_ids,
        validation_outputs,
        layer_idx=spec.layer_idx,
        head_idx=spec.head_idx,
        device=device,
    )
    gerf_params, aderf_params, fit_summary_df = fit_gerf_aderf_for_qwen_head(
        model,
        train_input_ids_cpu,
        layer_idx=spec.layer_idx,
        head_idx=spec.head_idx,
        device=device,
        model_batch_size=fit_model_batch_size,
    )
    trials, search_stats = find_distinct_argmax_submatrices(
        state["score_by_seq"].detach().float(),
        config=config,
        device=device,
    )
    if not trials:
        raise RuntimeError(f"No selected submatrices found for layer={spec.layer_idx}, head={spec.head_idx}.")
    bound_df = evaluate_selected_submatrices(
        trials,
        state["q_scaled"].detach().float(),
        state["k_scaled"].detach().float(),
        config=config,
        gerf_params=gerf_params,
        aderf_params=aderf_params,
    )
    finite_mask = np.isfinite(bound_df["log_lower_bound"]) & np.isfinite(bound_df["log_V_max"])
    rows_below = int((bound_df.loc[finite_mask, "log_V_max"] < bound_df.loc[finite_mask, "log_lower_bound"]).sum())
    summary = {
        "layer_idx": int(spec.layer_idx),
        "head_idx": int(spec.head_idx),
        "key_head_idx": int(state["key_head_idx"]),
        "accepted_trials": int(search_stats["accepted_trials"]),
        "finite_positive_rows": int(finite_mask.sum()),
        "total_bound_rows": int(len(bound_df)),
        "rows_below_diagonal": rows_below,
        "q_heads": int(state["q_heads"]),
        "k_heads": int(state["k_heads"]),
    }
    trial_df = pd.DataFrame([{"trial": i, **trial} for i, trial in enumerate(trials)])
    return {
        "spec": spec,
        "state": state,
        "trials": trials,
        "trial_df": trial_df,
        "bound_df": bound_df,
        "finite_mask": finite_mask,
        "fit_summary_df": fit_summary_df,
        "search_stats": search_stats,
        "summary": summary,
    }
