from __future__ import annotations

"""GERF/ADERF moment fitting utilities.

Experiment code keeps fitted moments as torch tensors. ADERF still uses NumPy
for the small eigendecomposition/SVD calls, then immediately returns to torch
for the remaining algebra.
"""

import math
from collections.abc import Mapping
from typing import TypeAlias

import numpy as np
import torch


RfParamValue: TypeAlias = float | torch.Tensor
RfParams: TypeAlias = Mapping[str, RfParamValue]


def closed_form_a_from_phi(phi: float) -> float: 
    """Compute the closed-form GERF/ADERF scalar `a` from nonnegative `phi`."""

    if not math.isfinite(phi):
        raise FloatingPointError("Non-finite phi in closed-form A computation.")
    if phi < 0:
        raise FloatingPointError(f"Closed-form A requires phi >= 0, got {phi}.")
    return float((1.0 - 2.0 * phi - math.sqrt((2.0 * phi + 1.0) ** 2 + 8.0 * phi)) / 16.0)


def make_gerf_params_from_torch_samples(q: torch.Tensor, k: torch.Tensor) -> dict[str, float]:
    """Fit GERF params from torch sample matrices shaped `[num_samples, dim]`."""

    q = _as_float64_tensor("q", q)
    k = _as_float64_tensor("k", k)
    if q.ndim != 2 or k.ndim != 2 or q.shape != k.shape:
        raise ValueError(f"q and k must have the same `[num_samples, dim]` shape, got {tuple(q.shape)} and {tuple(k.shape)}.")

    mean_q = torch.mean(q, dim=0)
    mean_k = torch.mean(k, dim=0)
    second_q = (q.T @ q) / float(q.shape[0])
    second_k = (k.T @ k) / float(k.shape[0])
    return make_gerf_params_from_torch_moments(mean_q, mean_k, second_q, second_k)


def make_gerf_params_from_torch_moments( 
    mean_q: torch.Tensor,
    mean_k: torch.Tensor,
    second_q: torch.Tensor,
    second_k: torch.Tensor,
) -> dict[str, float]:
    """Fit GERF from torch fp64 sufficient statistics.

    Inputs are CPU or GPU tensors with shapes `[dim]`, `[dim]`, `[dim, dim]`,
    and `[dim, dim]`. Only scalar Python floats leave torch.
    """

    mean_q = _as_float64_tensor("mean_q", mean_q)
    mean_k = _as_float64_tensor("mean_k", mean_k)
    second_q = _as_float64_tensor("second_q", second_q)
    second_k = _as_float64_tensor("second_k", second_k)
    dim = int(mean_q.shape[0])
    phi_t = (torch.trace(second_q) + torch.trace(second_k) + 2.0 * torch.dot(mean_q, mean_k)) / float(dim)
    phi = float(phi_t.detach().cpu())
    return {"a": closed_form_a_from_phi(phi), "phi": phi}


def make_aderf_params_from_torch_samples(q: torch.Tensor, k: torch.Tensor) -> RfParams: 
    """Fit ADERF params from torch sample matrices shaped `[num_samples, dim]`."""

    q = _as_float64_tensor("q", q)
    k = _as_float64_tensor("k", k)
    if q.ndim != 2 or k.ndim != 2 or q.shape != k.shape:
        raise ValueError(f"q and k must have the same `[num_samples, dim]` shape, got {tuple(q.shape)} and {tuple(k.shape)}.")

    mean_q = torch.mean(q, dim=0)
    mean_k = torch.mean(k, dim=0)
    second_q = (q.T @ q) / float(q.shape[0])
    second_k = (k.T @ k) / float(k.shape[0])
    return make_aderf_params_from_torch_moments(mean_q, mean_k, second_q, second_k)


def make_aderf_params_from_torch_moments( 
    mean_q: torch.Tensor,
    mean_k: torch.Tensor,
    second_q: torch.Tensor,
    second_k: torch.Tensor,
) -> RfParams:
    """Fit ADERF from torch moments with NumPy only around eig/SVD calls."""

    mean_q = _as_float64_tensor("mean_q", mean_q) 
    mean_k = _as_float64_tensor("mean_k", mean_k) 
    second_q = _as_float64_tensor("second_q", second_q) # M1
    second_k = _as_float64_tensor("second_k", second_k) # M2
    dim = int(mean_q.shape[0])
    device = mean_q.device

    eig_q, basis_q = _symmetric_eigh_via_numpy(second_q) # Lambda1=diag(eig_q), Q1=basis_q 
    eig_k, basis_k = _symmetric_eigh_via_numpy(second_k) # Lambda2=diag(eig_k), Q2=basis_k 
    min_eig = float(torch.minimum(torch.min(eig_q), torch.min(eig_k)).detach().cpu())
    if min_eig <= 1e-12:
        raise np.linalg.LinAlgError(f"ADERF requires nonsingular second-moment matrices, min eigenvalue={min_eig}.")

    cross_moment = torch.diag(torch.sqrt(eig_q)) @ basis_q.T @ basis_k @ torch.diag(torch.sqrt(eig_k))
    left_basis, singular_values = _svd_via_numpy(cross_moment) # U=left_basis, Sigma=diag(singular_values)
    min_singular = float(torch.min(singular_values).detach().cpu())
    if min_singular <= 1e-12:
        raise np.linalg.LinAlgError(f"ADERF construction produced a singular Sigma, min singular value={min_singular}.")

    mean_cross = torch.dot(mean_q, mean_k) / float(dim) # mu3=mean_cross
    phi_t = 2.0 * torch.sum(singular_values) / float(dim) + 2.0 * mean_cross
    phi = float(phi_t.detach().cpu())
    a = closed_form_a_from_phi(phi)
    one_minus_4a = 1.0 - 4.0 * a
    sqrt_one_minus_4a = math.sqrt(one_minus_4a)

    B1 = sqrt_one_minus_4a * (
        torch.diag(torch.sqrt(singular_values)) @ left_basis.T @ torch.diag(torch.rsqrt(eig_q)) @ basis_q.T
    )
    B2 = sqrt_one_minus_4a * (
        torch.diag(torch.rsqrt(singular_values)) @ left_basis.T @ torch.diag(torch.sqrt(eig_q)) @ basis_q.T
    )
    E1 = B1.T @ B1
    E2 = B2.T @ B2
    H12 = B1.T @ B2
    C1 = -E1 / (2.0 * one_minus_4a)
    C2 = -E2 / (2.0 * one_minus_4a)
    D = one_minus_4a ** (dim / 4.0)

    eye = torch.eye(dim, dtype=torch.float64, device=device)
    validity_error = float(torch.linalg.norm(H12 / one_minus_4a - eye, ord="fro").detach().cpu())
    if validity_error > 1e-8:
        raise FloatingPointError(f"ADERF validity check failed: ||B1^T B2 / (1 - 4A) - I||_F={validity_error}.")

    return {
        "a": a,
        "phi": phi,
        "B1": B1.detach(),
        "B2": B2.detach(),
        "C1": C1.detach(),
        "C2": C2.detach(),
        "D": D,
        "E1": E1.detach(),
        "E2": E2.detach(),
        "H12": H12.detach(),
        "validity_error": validity_error,
    }


def _as_float64_tensor(name: str, value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(value).__name__}.")
    return value.detach().to(dtype=torch.float64)


def _symmetric_eigh_via_numpy(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    matrix_np = matrix.detach().cpu().double().numpy()
    eig_np, basis_np = np.linalg.eigh(matrix_np)
    eig = torch.from_numpy(eig_np).to(device=matrix.device, dtype=torch.float64)
    basis = torch.from_numpy(basis_np).to(device=matrix.device, dtype=torch.float64)
    return eig, basis


def _svd_via_numpy(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    matrix_np = matrix.detach().cpu().double().numpy()
    left_np, singular_np, _ = np.linalg.svd(matrix_np, full_matrices=True)
    left_basis = torch.from_numpy(left_np).to(device=matrix.device, dtype=torch.float64)
    singular_values = torch.from_numpy(singular_np).to(device=matrix.device, dtype=torch.float64)
    return left_basis, singular_values
