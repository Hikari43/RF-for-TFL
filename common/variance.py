from __future__ import annotations

"""Backward-compatible torch variance API for older experiment notebooks."""

from .attention_bound_eval import attention_log_lower_bound_torch
from .log_domain import log_cosh_minus_one_torch, logsubexp_torch
from .rf_variance import log_second_moment_torch, log_variance_torch


attention_log_lower_bound = attention_log_lower_bound_torch
log_cosh_minus_one = log_cosh_minus_one_torch
logsubexp = logsubexp_torch
log_second_moment = log_second_moment_torch
log_variance = log_variance_torch

__all__ = [
    "attention_log_lower_bound",
    "attention_log_lower_bound_torch",
    "log_cosh_minus_one",
    "log_cosh_minus_one_torch",
    "log_second_moment",
    "log_second_moment_torch",
    "log_variance",
    "log_variance_torch",
    "logsubexp",
    "logsubexp_torch",
]
