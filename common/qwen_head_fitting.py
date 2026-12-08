from __future__ import annotations

"""GERF/ADERF fitting over Qwen scaled q/k statistics."""

import math
from collections.abc import Iterable, Mapping, Sequence
from numbers import Real

import pandas as pd
import torch
from tqdm.auto import tqdm

from .qwen_projection import qwen_qkv_from_hidden_states, selected_head_from_hidden_states
from .rf_moments import RfParams, make_aderf_params_from_torch_moments, make_gerf_params_from_torch_moments


def fit_gerf_aderf_for_qwen_head( 
    model,
    train_input_ids_cpu: torch.Tensor,
    *,
    layer_idx: int,
    head_idx: int,
    device: str,
    model_batch_size: int,
):
    """Fit GERF/ADERF params for one Qwen layer/head.

    Side effects: runs model forward passes with hidden states and clears CUDA
    cache between batches. Q/K sufficient statistics are accumulated as CPU
    torch.float64 tensors; only ADERF eig/svd crosses into NumPy.
    """

    sum_q = None
    sum_k = None
    gram_q = None
    gram_k = None
    fit_count = 0
    head_dim = None
    key_head_idx = None

    for start in tqdm(range(0, train_input_ids_cpu.shape[0], model_batch_size), desc=f"fit GERF/ADERF l{layer_idx} h{head_idx}"):
        stop = min(start + model_batch_size, train_input_ids_cpu.shape[0])
        batch_input_ids = train_input_ids_cpu[start:stop].to(device)
        batch_attention_mask = torch.ones_like(batch_input_ids, device=device)
        outputs = model(batch_input_ids, attention_mask=batch_attention_mask, use_cache=False, output_hidden_states=True)
        state = selected_head_from_hidden_states(
            model,
            batch_input_ids,
            outputs,
            layer_idx=layer_idx,
            head_idx=head_idx,
            device=device,
        )
        q = state["q_scaled"].reshape(-1, state["attn"].head_dim).double()
        k = state["k_scaled"].reshape(-1, state["attn"].head_dim).double()

        if sum_q is None:
            head_dim = int(state["attn"].head_dim)
            sum_q = torch.zeros(head_dim, dtype=torch.float64, device="cpu")
            sum_k = torch.zeros(head_dim, dtype=torch.float64, device="cpu")
            gram_q = torch.zeros((head_dim, head_dim), dtype=torch.float64, device="cpu")
            gram_k = torch.zeros((head_dim, head_dim), dtype=torch.float64, device="cpu")
            key_head_idx = int(state["key_head_idx"])

        sum_q += q.sum(dim=0).detach().cpu()
        sum_k += k.sum(dim=0).detach().cpu()
        gram_q += (q.T @ q).detach().cpu()
        gram_k += (k.T @ k).detach().cpu()
        fit_count += int(q.shape[0])

        del batch_input_ids, batch_attention_mask, outputs, state, q, k
        torch.cuda.empty_cache()

    if fit_count == 0 or sum_q is None or sum_k is None or gram_q is None or gram_k is None:
        raise RuntimeError("No q/k vectors were collected for GERF/ADERF fitting.")
    assert head_dim is not None
    assert key_head_idx is not None

    mean_q = sum_q / fit_count
    mean_k = sum_k / fit_count
    second_q = gram_q / fit_count
    second_k = gram_k / fit_count
    gerf_params = make_gerf_params_from_torch_moments(mean_q, mean_k, second_q, second_k)
    aderf_params = make_aderf_params_from_torch_moments(mean_q, mean_k, second_q, second_k)
    summary = pd.DataFrame(
        [
            {
                "method": "GERF",
                "num_qk_vectors": int(fit_count),
                "head_dim": int(head_dim),
                "layer_idx": int(layer_idx),
                "q_head_idx": int(head_idx),
                "k_head_idx": int(key_head_idx),
                "a": float(gerf_params["a"]),
                "phi": float(gerf_params["phi"]),
                "validity_error": math.nan,
            },
            {
                "method": "ADERF",
                "num_qk_vectors": int(fit_count),
                "head_dim": int(head_dim),
                "layer_idx": int(layer_idx),
                "q_head_idx": int(head_idx),
                "k_head_idx": int(key_head_idx),
                "a": _param_to_float(aderf_params["a"], "a"),
                "phi": _param_to_float(aderf_params["phi"], "phi"),
                "validity_error": _param_to_float(aderf_params["validity_error"], "validity_error"),
            },
        ]
    )
    return gerf_params, aderf_params, summary


def stack_torch_gerf_aderf_model_params( 
    params_by_method_by_layer_head: Mapping[str, Mapping[int, Mapping[int, RfParams]]],
    layer_indices: Iterable[int],
    head_indices: Iterable[int],
    device: str | torch.device,
    dtype: torch.dtype = torch.float32,
) -> dict[str, dict[str, torch.Tensor]]:
    """Stack nested fitted params into per-method torch tensors for exp3."""

    layer_indices = [int(layer_idx) for layer_idx in layer_indices]
    head_indices = [int(head_idx) for head_idx in head_indices]
    keys_by_method = {
        "GERF": ("a",),
        "ADERF": ("a", "B1", "B2", "C1", "C2"),
    }
    out = {}
    for method, params_by_layer in params_by_method_by_layer_head.items():
        method_out = {}
        keys = keys_by_method.get(method)
        if keys is None:
            first_layer = int(layer_indices[0])
            first_head = int(head_indices[0])
            keys = tuple(params_by_layer[first_layer][first_head].keys())
        for key in keys:
            layer_values = []
            for layer_idx in layer_indices:
                head_values = [params_by_layer[int(layer_idx)][int(head_idx)][key] for head_idx in head_indices]
                layer_values.append(_stack_param_values(head_values, f"{method}.{key}"))
            method_out[key] = torch.stack(layer_values, dim=0).to(dtype=dtype, device=device)
        out[method] = method_out
    return out


def fit_gerf_aderf_for_qwen_all_heads( 
    model,
    train_input_ids_cpu: torch.Tensor,
    *,
    methods_to_fit,
    device: str,
    model_batch_size: int,
    layer_indices=None,
    head_indices=None,
    split: str | None = None,
    dtype=torch.float32,
):
    """Fit GERF/ADERF params for selected Qwen layers and query heads.

    Returns nested Python/torch parameter dicts, stacked torch tensors for
    downstream GPU metrics, and a summary DataFrame. The experiment settings
    stay explicit through `layer_indices`, `head_indices`, `split`, and batch
    size arguments.
    """

    methods_to_fit = tuple(methods_to_fit)
    unsupported = sorted(set(methods_to_fit) - {"GERF", "ADERF"})
    if unsupported:
        raise ValueError(f"unsupported methods_to_fit entries: {unsupported}")

    num_layers = len(model.model.layers)
    if layer_indices is None:
        layer_indices = list(range(num_layers))
    else:
        layer_indices = [int(x) for x in layer_indices]
    if not layer_indices:
        raise ValueError("layer_indices must not be empty.")

    first_attn = model.model.layers[layer_indices[0]].self_attn
    head_dim = int(first_attn.head_dim)
    q_heads = int(first_attn.q_proj.out_features // head_dim)
    if head_indices is None:
        head_indices = list(range(q_heads))
    else:
        head_indices = [int(x) for x in head_indices]
    if not head_indices:
        raise ValueError("head_indices must not be empty.")

    layer_pos = {int(layer_idx): pos for pos, layer_idx in enumerate(layer_indices)}
    head_pos = {int(head_idx): pos for pos, head_idx in enumerate(head_indices)}
    sum_q = torch.zeros((len(layer_indices), len(head_indices), head_dim), dtype=torch.float64, device="cpu")
    sum_k = torch.zeros((len(layer_indices), len(head_indices), head_dim), dtype=torch.float64, device="cpu")
    gram_q = torch.zeros((len(layer_indices), len(head_indices), head_dim, head_dim), dtype=torch.float64, device="cpu")
    gram_k = torch.zeros((len(layer_indices), len(head_indices), head_dim, head_dim), dtype=torch.float64, device="cpu")
    key_head_indices_by_layer = {}
    fit_count = 0

    for start in tqdm(
        range(0, train_input_ids_cpu.shape[0], model_batch_size),
        desc="fit GERF/ADERF all-layer q/k stats",
    ):
        stop = min(start + model_batch_size, train_input_ids_cpu.shape[0])
        batch_input_ids = train_input_ids_cpu[start:stop].to(device)
        batch_attention_mask = torch.ones_like(batch_input_ids, device=device)
        outputs = model(batch_input_ids, attention_mask=batch_attention_mask, use_cache=False, output_hidden_states=True)
        batch_size, seq_len = batch_input_ids.shape

        for layer_idx in layer_indices:
            state = qwen_qkv_from_hidden_states(
                model,
                batch_input_ids,
                outputs,
                layer_idx=int(layer_idx),
                device=device,
                repeat_key_value=True,
                include_value=False,
            )
            if int(state["q_heads"]) != q_heads:
                raise ValueError(f"layer {layer_idx} q_heads changed from {q_heads} to {state['q_heads']}.")
            if int(state["attn"].head_dim) != head_dim:
                raise ValueError(f"layer {layer_idx} head_dim changed from {head_dim} to {state['attn'].head_dim}.")

            key_head_indices_by_layer[int(layer_idx)] = state["key_head_indices"]
            q_heads_layer = state["q_scaled"].permute(1, 0, 2, 3).reshape(q_heads, -1, head_dim)
            k_heads_layer = state["k_scaled"].permute(1, 0, 2, 3).reshape(q_heads, -1, head_dim)
            for head_idx in head_indices:
                pos = head_pos[int(head_idx)]
                q = q_heads_layer[int(head_idx)].double()
                k = k_heads_layer[int(head_idx)].double()
                lpos = layer_pos[int(layer_idx)]
                sum_q[lpos, pos] += q.sum(dim=0).detach().cpu()
                sum_k[lpos, pos] += k.sum(dim=0).detach().cpu()
                gram_q[lpos, pos] += (q.T @ q).detach().cpu()
                gram_k[lpos, pos] += (k.T @ k).detach().cpu()

            del state, q_heads_layer, k_heads_layer
        fit_count += int(batch_size * seq_len)

        del batch_input_ids, batch_attention_mask, outputs
        torch.cuda.empty_cache()

    if fit_count == 0:
        raise RuntimeError("No q/k vectors were collected for GERF/ADERF fitting.")

    params_by_method_by_layer_head: dict[str, dict[int, dict[int, RfParams]]] = {
        method: {int(layer_idx): {} for layer_idx in layer_indices}
        for method in methods_to_fit
    }
    summary_records: list[dict[str, object]] = []
    for layer_idx in layer_indices:
        key_head_indices = key_head_indices_by_layer[int(layer_idx)]
        lpos = layer_pos[int(layer_idx)]
        for head_idx in head_indices:
            hpos = head_pos[int(head_idx)]
            mean_q = sum_q[lpos, hpos] / fit_count
            mean_k = sum_k[lpos, hpos] / fit_count
            second_q = gram_q[lpos, hpos] / fit_count
            second_k = gram_k[lpos, hpos] / fit_count

            if "GERF" in methods_to_fit:
                gerf_params = make_gerf_params_from_torch_moments(mean_q, mean_k, second_q, second_k)
                params_by_method_by_layer_head["GERF"][int(layer_idx)][int(head_idx)] = gerf_params
                summary_records.append(_fit_summary_record(
                    method="GERF",
                    split=split,
                    num_sequences=int(train_input_ids_cpu.shape[0]),
                    seq_len=int(train_input_ids_cpu.shape[1]),
                    fit_count=fit_count,
                    head_dim=head_dim,
                    layer_idx=layer_idx,
                    head_idx=head_idx,
                    key_head_idx=key_head_indices[int(head_idx)],
                    params=gerf_params,
                ))

            if "ADERF" in methods_to_fit:
                aderf_params = make_aderf_params_from_torch_moments(mean_q, mean_k, second_q, second_k)
                params_by_method_by_layer_head["ADERF"][int(layer_idx)][int(head_idx)] = aderf_params
                summary_records.append(_fit_summary_record(
                    method="ADERF",
                    split=split,
                    num_sequences=int(train_input_ids_cpu.shape[0]),
                    seq_len=int(train_input_ids_cpu.shape[1]),
                    fit_count=fit_count,
                    head_dim=head_dim,
                    layer_idx=layer_idx,
                    head_idx=head_idx,
                    key_head_idx=key_head_indices[int(head_idx)],
                    params=aderf_params,
                ))

    torch_params = stack_torch_gerf_aderf_model_params(
        params_by_method_by_layer_head,
        layer_indices,
        head_indices,
        device,
        dtype=dtype,
    )
    return params_by_method_by_layer_head, torch_params, pd.DataFrame(summary_records)


def _fit_summary_record( 
    *,
    method: str,
    split: str | None,
    num_sequences: int,
    seq_len: int,
    fit_count: int,
    head_dim: int,
    layer_idx: int,
    head_idx: int,
    key_head_idx: int,
    params: Mapping[str, object],
) -> dict[str, object]:
    """Build one row of the GERF/ADERF fitting summary DataFrame."""

    return {
        "method": method,
        "split": split,
        "num_sequences": int(num_sequences),
        "seq_len": int(seq_len),
        "num_qk_vectors": int(fit_count),
        "head_dim": int(head_dim),
        "layer_idx": int(layer_idx),
        "q_head_idx": int(head_idx),
        "k_head_idx": int(key_head_idx),
        "a": _param_to_float(params["a"], "a"),
        "phi": _param_to_float(params.get("phi", math.nan), "phi"),
        "validity_error": _param_to_float(params.get("validity_error", math.nan), "validity_error"),
    }


def _stack_param_values(values: Sequence[object], name: str) -> torch.Tensor: 
    first_value = values[0]
    if isinstance(first_value, torch.Tensor):
        return torch.stack([_require_tensor(value, name).detach().to(dtype=torch.float64, device="cpu") for value in values], dim=0)
    if isinstance(first_value, Real):
        return torch.tensor([_param_to_float(value, name) for value in values], dtype=torch.float64)
    raise TypeError(f"unsupported GERF/ADERF param type for {name}: {type(first_value).__name__}")


def _require_tensor(value: object, name: str) -> torch.Tensor: 
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} values must all be torch.Tensor objects, got {type(value).__name__}.")
    return value


def _param_to_float(value: object, name: str) -> float: 
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu())
    if isinstance(value, Real):
        return float(value)
    raise TypeError(f"{name} must be a scalar or torch.Tensor, got {type(value).__name__}.")
