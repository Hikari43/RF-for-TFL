from __future__ import annotations

"""Analytic RF log-second-moment and log-variance formulas."""

import math
from collections.abc import Mapping
from numbers import Real

import torch

from .log_domain import log_cosh_minus_one_torch, logsubexp_torch


RfParams = Mapping[str, object]


def log_second_moment_torch(q: torch.Tensor, k: torch.Tensor, method: str, params: RfParams | None = None) -> torch.Tensor: 
    """Torch `log E[z(q,k)^2]` for matched q/k rows."""

    q = _as_float64_tensor("q", q)
    k = _as_float64_tensor("k", k)
    if q.shape != k.shape:
        raise ValueError(f"matched q/k tensors must have the same shape, got {tuple(q.shape)} and {tuple(k.shape)}.")

    q_norm_sq = torch.sum(q * q, dim=-1)
    k_norm_sq = torch.sum(k * k, dim=-1)
    dim = int(q.shape[-1])

    if method == "PRF_D1":
        return -(q_norm_sq + k_norm_sq) + 2.0 * torch.sum((q + k) ** 2, dim=-1)
    if method == "RFF_D1":
        diff_norm_sq = torch.sum((q - k) ** 2, dim=-1)
        return q_norm_sq + k_norm_sq + torch.log1p(0.5 * torch.exp(-2.0 * diff_norm_sq))
    if method == "PRF_hyp+":
        q_dot_k = torch.sum(q * k, dim=-1)
        q_plus_k_norm_sq = q_norm_sq + k_norm_sq + 2.0 * q_dot_k
        return (
            -(q_norm_sq + k_norm_sq)
            + torch.logaddexp(2.0 * q_plus_k_norm_sq, torch.zeros_like(q_plus_k_norm_sq))
            - math.log(2.0)
        )
    if method == "RFF_D2":
        diff_norm_sq = torch.sum((q - k) ** 2, dim=-1)
        return q_norm_sq + k_norm_sq + torch.log1p(torch.exp(-2.0 * diff_norm_sq)) - math.log(2.0)

    if params is None:
        raise ValueError(f"{method} requires fitted parameters.")
    a = _param_float(params, "a")
    one_minus_4a = 1.0 - 4.0 * a
    one_minus_8a = 1.0 - 8.0 * a
    log_prefactor = dim * math.log(one_minus_4a) - 0.5 * dim * math.log(one_minus_8a)

    if method == "GERF":
        return (
            log_prefactor
            + (2.0 * one_minus_4a / one_minus_8a) * torch.sum((q + k) ** 2, dim=-1)
            - q_norm_sq
            - k_norm_sq
        )
    if method == "ADERF":
        E1 = _param_tensor(params, "E1", q.device)
        E2 = _param_tensor(params, "E2", q.device)
        H12 = _param_tensor(params, "H12", q.device)
        q_quad = torch.einsum("...i,ij,...j->...", q, E1, q)
        k_quad = torch.einsum("...i,ij,...j->...", k, E2, k)
        cross = torch.einsum("...i,ij,...j->...", q, H12, k)
        return log_prefactor + (q_quad + k_quad) / (one_minus_4a * one_minus_8a) + (4.0 / one_minus_8a) * cross

    raise ValueError(f"unknown method: {method}")


def log_variance_torch(q: torch.Tensor, k: torch.Tensor, method: str, params: RfParams | None = None) -> torch.Tensor: 
    """Torch `log Var[z(q,k)]` for matched q/k rows."""

    q = _as_float64_tensor("q", q)
    k = _as_float64_tensor("k", k)
    log_second_moment = log_second_moment_torch(q, k, method, params)
    log_target_sq = 2.0 * torch.sum(q * k, dim=-1)
    return logsubexp_torch(log_second_moment, log_target_sq)


def prf_hyp_plus_log_variance_torch(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor: 
    """Torch pairwise PRF_hyp+ log variance for q/k shaped `[batch, rows, dim]`."""

    q = _as_float64_tensor("q", q)
    k = _as_float64_tensor("k", k)
    q_norm_sq = torch.sum(q * q, dim=-1)
    k_norm_sq = torch.sum(k * k, dim=-1)
    q_dot_k = torch.einsum("bid,bjd->bij", q, k)
    q_plus_k_norm_sq = q_norm_sq[:, :, None] + k_norm_sq[:, None, :] + 2.0 * q_dot_k
    return 2.0 * q_dot_k + log_cosh_minus_one_torch(q_plus_k_norm_sq)


def rff_d2_log_variance_torch(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor: 
    """Torch pairwise RFF_D2 log variance for q/k shaped `[batch, rows, dim]`."""

    q = _as_float64_tensor("q", q)
    k = _as_float64_tensor("k", k)
    q_norm_sq = torch.sum(q * q, dim=-1)
    k_norm_sq = torch.sum(k * k, dim=-1)
    q_dot_k = torch.einsum("bid,bjd->bij", q, k)
    q_minus_k_norm_sq = q_norm_sq[:, :, None] + k_norm_sq[:, None, :] - 2.0 * q_dot_k
    return 2.0 * q_dot_k + log_cosh_minus_one_torch(q_minus_k_norm_sq)


def gerf_log_variance_torch(q: torch.Tensor, k: torch.Tensor, params: RfParams) -> torch.Tensor: 
    """Torch pairwise GERF log variance using fitted scalar parameter `a`."""

    q = _as_float64_tensor("q", q)
    k = _as_float64_tensor("k", k)
    dim = int(q.shape[-1])
    a = _param_float(params, "a")
    one_minus_4a = 1.0 - 4.0 * a
    one_minus_8a = 1.0 - 8.0 * a
    q_norm_sq = torch.sum(q * q, dim=-1)
    k_norm_sq = torch.sum(k * k, dim=-1)
    q_dot_k = torch.einsum("bid,bjd->bij", q, k)
    q_plus_k_norm_sq = q_norm_sq[:, :, None] + k_norm_sq[:, None, :] + 2.0 * q_dot_k
    log_second_moment = (
        dim * math.log(one_minus_4a)
        - 0.5 * dim * math.log(one_minus_8a)
        + (2.0 * one_minus_4a / one_minus_8a) * q_plus_k_norm_sq
        - q_norm_sq[:, :, None]
        - k_norm_sq[:, None, :]
    )
    return logsubexp_torch(log_second_moment, 2.0 * q_dot_k)


def aderf_log_variance_torch(q: torch.Tensor, k: torch.Tensor, params: RfParams) -> torch.Tensor: 
    """Torch pairwise ADERF log variance using fitted matrix parameters."""

    q = _as_float64_tensor("q", q)
    k = _as_float64_tensor("k", k)
    dim = int(q.shape[-1])
    device = q.device
    a = _param_float(params, "a")
    one_minus_4a = 1.0 - 4.0 * a
    one_minus_8a = 1.0 - 8.0 * a
    E1 = _param_tensor(params, "E1", device)
    E2 = _param_tensor(params, "E2", device)
    H12 = _param_tensor(params, "H12", device)
    q_dot_k = torch.einsum("bid,bjd->bij", q, k)
    q_quad = torch.einsum("bid,de,bie->bi", q, E1, q)
    k_quad = torch.einsum("bjd,de,bje->bj", k, E2, k)
    cross = torch.einsum("bid,de,bje->bij", q, H12, k)
    log_second_moment = (
        dim * math.log(one_minus_4a)
        - 0.5 * dim * math.log(one_minus_8a)
        + (q_quad[:, :, None] + k_quad[:, None, :]) / (one_minus_4a * one_minus_8a)
        + (4.0 / one_minus_8a) * cross
    )
    return logsubexp_torch(log_second_moment, 2.0 * q_dot_k)


def log_variance_pairwise_torch(q: torch.Tensor, k: torch.Tensor, method: str, params: RfParams | None = None) -> torch.Tensor: 
    """Dispatch torch pairwise log variance by RF method name."""

    if not isinstance(q, torch.Tensor) or not isinstance(k, torch.Tensor):
        raise TypeError("q and k must be torch.Tensor inputs; NumPy fallback is intentionally unsupported.")
    if method == "PRF_hyp+":
        return prf_hyp_plus_log_variance_torch(q, k)
    if method == "RFF_D2":
        return rff_d2_log_variance_torch(q, k)
    if method == "GERF":
        if params is None:
            raise ValueError("GERF requires fitted parameters.")
        return gerf_log_variance_torch(q, k, params)
    if method == "ADERF":
        if params is None:
            raise ValueError("ADERF requires fitted parameters.")
        return aderf_log_variance_torch(q, k, params)
    raise ValueError(f"unknown pairwise torch method: {method}")


log_second_moment = log_second_moment_torch
log_variance = log_variance_torch


def _as_float64_tensor(name: str, value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}.")
    return value.to(dtype=torch.float64)


def _param_tensor(params: RfParams, key: str, device: torch.device) -> torch.Tensor:
    value = params[key]
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{key} must be a torch.Tensor parameter, got {type(value).__name__}.")
    return value.to(dtype=torch.float64, device=device)


def _param_float(params: RfParams, key: str) -> float:
    value = params[key]
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    if isinstance(value, Real):
        return float(value)
    raise TypeError(f"{key} must be a scalar or torch.Tensor parameter, got {type(value).__name__}.")
