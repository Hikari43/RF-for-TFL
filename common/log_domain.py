from __future__ import annotations

"""Stable log-domain scalar/tensor utilities used by RF variance formulas."""

import math

import torch


def logsubexp_torch(log_a: torch.Tensor, log_b: torch.Tensor, *, tolerance: float = 1e-8) -> torch.Tensor: 
    """Torch version of `log(exp(log_a) - exp(log_b))` on the input device."""

    log_ratio = log_b - log_a
    if bool(torch.any(log_ratio > tolerance).detach().cpu()):
        max_bad = float(torch.max(log_ratio).detach().cpu())
        raise FloatingPointError(f"Encountered log_b > log_a by {max_bad}.")
    out = log_a + torch.log1p(-torch.exp(log_ratio))
    return torch.where(log_ratio >= 0.0, torch.full_like(out, -torch.inf), out)


def log_positive_diff_torch(log_a: torch.Tensor, log_b: torch.Tensor) -> torch.Tensor:
    """Return log positive difference, or `-inf` where `exp(log_a) <= exp(log_b)`."""

    return torch.where(
        log_a > log_b,
        log_a + torch.log1p(-torch.exp(log_b - log_a)),
        torch.full_like(log_a, -torch.inf),
    )


def log_cosh_torch(x: torch.Tensor) -> torch.Tensor: 
    """Stable `log(cosh(x))` for torch tensors."""

    abs_x = torch.abs(x)
    return abs_x + torch.log1p(torch.exp(-2.0 * abs_x)) - math.log(2.0)


def log_cosh_minus_one_torch(x: torch.Tensor) -> torch.Tensor: 
    """Stable `log(cosh(x) - 1)` for torch tensors on the input device."""

    abs_x = torch.abs(x)
    out = torch.empty_like(abs_x)
    small = abs_x < 20.0
    if bool(torch.any(small).detach().cpu()):
        x_small = abs_x[small]
        out[small] = -x_small + 2.0 * torch.log(torch.expm1(x_small)) - math.log(2.0)
    if bool(torch.any(~small).detach().cpu()):
        x_large = abs_x[~small]
        out[~small] = x_large - math.log(2.0) + 2.0 * torch.log1p(-torch.exp(-x_large))
    return out
