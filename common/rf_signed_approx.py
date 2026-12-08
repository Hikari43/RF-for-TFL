from __future__ import annotations

"""Signed log-domain RF approximation kernels for exp3 row metrics."""

import torch

from .log_domain import log_cosh_torch


def log_abs_positive_diff(log_a, log_b): 
    """Return `log(abs(exp(log_a) - exp(log_b)))` for nonnegative terms."""

    hi = torch.maximum(log_a, log_b)
    lo = torch.minimum(log_a, log_b)
    out = hi + torch.log1p(-torch.exp(lo - hi))
    both_zero = torch.isneginf(hi) & torch.isneginf(lo)
    return torch.where(both_zero, torch.full_like(out, -torch.inf), out)


def signed_logsumexp(log_abs, sign, dim=-1, keepdim=True): 
    """Sum signed log-domain values and return `(log_abs_sum, sign_sum)`."""

    neg_inf = torch.full_like(log_abs, -torch.inf)
    pos_log = torch.logsumexp(torch.where(sign > 0, log_abs, neg_inf), dim=dim, keepdim=keepdim)
    neg_log = torch.logsumexp(torch.where(sign < 0, log_abs, neg_inf), dim=dim, keepdim=keepdim)
    sum_sign = torch.where(
        pos_log > neg_log,
        torch.ones_like(pos_log),
        torch.where(neg_log > pos_log, -torch.ones_like(pos_log), torch.zeros_like(pos_log)),
    )
    log_abs_sum = log_abs_positive_diff(pos_log, neg_log)
    log_abs_sum = torch.where(sum_sign != 0, log_abs_sum, torch.full_like(log_abs_sum, -torch.inf))
    return log_abs_sum, sum_sign


def log_abs_signed_diff_from_positive(log_abs_a, sign_a, log_b, causal_mask_bh): 
    """Return log absolute error between signed approximation and positive target."""

    pos_diff = log_abs_positive_diff(log_abs_a, log_b)
    neg_diff = torch.logaddexp(log_abs_a, log_b)
    zero_diff = log_b
    out = torch.where(sign_a > 0, pos_diff, torch.where(sign_a < 0, neg_diff, zero_diff))
    return out.masked_fill(~causal_mask_bh, -torch.inf)


def prf_hyp_plus_signed_log_approx(Q, K, omega, params=None): 
    """One-seed PRF_hyp+ signed log approximation for all attention rows."""

    q_norm_sq = torch.sum(Q * Q, dim=-1)
    k_norm_sq = torch.sum(K * K, dim=-1)
    q_proj = torch.einsum("bhsd,hd->bhs", Q, omega)
    k_proj = torch.einsum("bhtd,hd->bht", K, omega)
    log_abs = -0.5 * (q_norm_sq[:, :, :, None] + k_norm_sq[:, :, None, :])
    log_abs = log_abs + log_cosh_torch(q_proj[:, :, :, None] + k_proj[:, :, None, :])
    sign = torch.ones_like(log_abs)
    return log_abs, sign


def rff_d2_signed_log_approx(Q, K, omega, params=None): 
    """One-seed RFF_D2 signed log approximation for all attention rows."""

    q_norm_sq = torch.sum(Q * Q, dim=-1)
    k_norm_sq = torch.sum(K * K, dim=-1)
    q_proj = torch.einsum("bhsd,hd->bhs", Q, omega)
    k_proj = torch.einsum("bhtd,hd->bht", K, omega)
    theta = q_proj[:, :, :, None] - k_proj[:, :, None, :]
    cos_theta = torch.cos(theta)
    abs_cos = torch.abs(cos_theta)
    base = 0.5 * (q_norm_sq[:, :, :, None] + k_norm_sq[:, :, None, :])
    log_abs = torch.where(abs_cos > 0.0, base + torch.log(abs_cos), torch.full_like(base, -torch.inf))
    sign = torch.sign(cos_theta)
    return log_abs, sign


def _head_vector_param(params, key, ref): 
    value = params[key]
    if isinstance(value, torch.Tensor):
        value = value.to(device=ref.device, dtype=ref.dtype)
        if value.ndim == 0:
            return value.expand(ref.shape[0])
        return value
    return torch.full((ref.shape[0],), float(value), device=ref.device, dtype=ref.dtype)


def _head_matrix_param(params, key, ref): 
    value = params[key]
    if isinstance(value, torch.Tensor):
        value = value.to(device=ref.device, dtype=ref.dtype)
        if value.ndim == 2:
            return value.unsqueeze(0).expand(ref.shape[0], -1, -1)
        return value
    raise TypeError(f"{key} must be a tensor or ndarray-backed tensor for per-head ADERF.")


def gerf_signed_log_approx(Q, K, omega, params): 
    """One-seed GERF signed log approximation using stacked per-head params."""

    dim = Q.shape[-1]
    a = _head_vector_param(params, "a", omega)
    one_minus_4a = 1.0 - 4.0 * a
    sqrt_one_minus_4a = torch.sqrt(one_minus_4a)
    log_D = 0.25 * dim * torch.log(one_minus_4a)

    q_norm_sq = torch.sum(Q * Q, dim=-1)
    k_norm_sq = torch.sum(K * K, dim=-1)
    omega_norm_sq = torch.sum(omega * omega, dim=-1)
    q_proj = torch.einsum("bhsd,hd->bhs", Q, omega)
    k_proj = torch.einsum("bhtd,hd->bht", K, omega)

    log_abs = 2.0 * log_D[None, :, None, None] + 2.0 * a[None, :, None, None] * omega_norm_sq[None, :, None, None]
    log_abs = log_abs + sqrt_one_minus_4a[None, :, None, None] * (q_proj[:, :, :, None] + k_proj[:, :, None, :])
    log_abs = log_abs - 0.5 * (q_norm_sq[:, :, :, None] + k_norm_sq[:, :, None, :])
    sign = torch.ones_like(log_abs)
    return log_abs, sign


def aderf_signed_log_approx(Q, K, omega, params): 
    """One-seed ADERF signed log approximation using stacked matrix params."""

    dim = Q.shape[-1]
    a = _head_vector_param(params, "a", omega)
    one_minus_4a = 1.0 - 4.0 * a
    log_D = 0.25 * dim * torch.log(one_minus_4a)
    B1 = _head_matrix_param(params, "B1", omega)
    B2 = _head_matrix_param(params, "B2", omega)
    C1 = _head_matrix_param(params, "C1", omega)
    C2 = _head_matrix_param(params, "C2", omega)

    omega_norm_sq = torch.sum(omega * omega, dim=-1)
    q_proj = torch.einsum("ha,had,bhsd->bhs", omega, B1, Q)
    k_proj = torch.einsum("ha,had,bhtd->bht", omega, B2, K)
    q_quad = torch.einsum("bhsd,hde,bhse->bhs", Q, C1, Q)
    k_quad = torch.einsum("bhtd,hde,bhte->bht", K, C2, K)

    log_abs = 2.0 * log_D[None, :, None, None] + 2.0 * a[None, :, None, None] * omega_norm_sq[None, :, None, None]
    log_abs = log_abs + q_proj[:, :, :, None] + k_proj[:, :, None, :]
    log_abs = log_abs + q_quad[:, :, :, None] + k_quad[:, :, None, :]
    sign = torch.ones_like(log_abs)
    return log_abs, sign


def normalize_signed_log_approx(log_abs_approx, sign_approx, causal_mask_bh):
    """Normalize signed log-kernel rows into approximate attention rows."""

    masked_log_abs = log_abs_approx.masked_fill(~causal_mask_bh, -torch.inf)
    masked_sign = sign_approx.masked_fill(~causal_mask_bh, 0.0)
    denom_log_abs, denom_sign = signed_logsumexp(masked_log_abs, masked_sign, dim=-1, keepdim=True)
    denom_zero = denom_sign == 0
    safe_denom_log_abs = torch.where(denom_zero, torch.zeros_like(denom_log_abs), denom_log_abs)
    safe_denom_sign = torch.where(denom_zero, torch.ones_like(denom_sign), denom_sign)
    ratio = (masked_sign * safe_denom_sign).double() * torch.exp((masked_log_abs - safe_denom_log_abs).double())
    ratio = ratio.masked_fill(~causal_mask_bh, 0.0)
    return torch.where(denom_zero & causal_mask_bh, torch.full_like(ratio, torch.inf), ratio)


SIGNED_RF_APPROX_METHODS = { 
    "PRF_hyp+_D2": prf_hyp_plus_signed_log_approx,
    "RFF_D2": rff_d2_signed_log_approx,
    "GERF": gerf_signed_log_approx,
    "ADERF": aderf_signed_log_approx,
}
