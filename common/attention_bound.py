from __future__ import annotations

from .attention_bound_eval import attention_log_lower_bound_torch, evaluate_selected_submatrices
from .attention_search import BoundSearchConfig, find_distinct_argmax_submatrices

attention_log_lower_bound = attention_log_lower_bound_torch

__all__ = [
    "BoundSearchConfig",
    "attention_log_lower_bound",
    "attention_log_lower_bound_torch",
    "evaluate_selected_submatrices",
    "find_distinct_argmax_submatrices",
]
