from __future__ import annotations

"""Qwen3 projection helpers for scaled RoPE q/k/v extraction."""

import math

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv


def qwen_key_head_idx(head_idx: int, q_heads: int, k_heads: int) -> int: 
    """Map a query head index to the corresponding grouped-query key head."""

    if not (0 <= head_idx < q_heads):
        raise ValueError(f"head_idx={head_idx} is out of range for q_heads={q_heads}.")
    if q_heads == k_heads:
        return int(head_idx)
    if q_heads % k_heads != 0:
        raise ValueError(f"Cannot map q_heads={q_heads} to k_heads={k_heads}.")
    return int(head_idx // (q_heads // k_heads))


def qwen_key_head_indices(q_heads: int, k_heads: int) -> list[int]: 
    """Return the key/value head index for every query head."""

    return [qwen_key_head_idx(head_idx, q_heads, k_heads) for head_idx in range(q_heads)]


def causal_mask(seq_len: int, device, *, sliding_window: int | None = None) -> torch.Tensor: 
    """Return a `[seq_len, seq_len]` boolean causal or sliding-window mask."""

    query_positions = torch.arange(seq_len, device=device)[:, None]
    key_positions = torch.arange(seq_len, device=device)[None, :]
    mask = key_positions <= query_positions
    if sliding_window is not None:
        mask = mask & (key_positions > query_positions - int(sliding_window))
    return mask


def qwen_qkv_from_normed_hidden( 
    layer,
    normed_hidden: torch.Tensor,
    position_embeddings,
    *,
    repeat_key_value: bool = False,
    include_value: bool = False,
):
    """Project normalized hidden states to scaled RoPE q/k and optional values.

    Returns torch tensors on the same device as `normed_hidden`. If
    `repeat_key_value` is true, key/value heads are repeated to query-head
    count; `q_heads`/`k_heads` still report the raw Qwen head counts.
    """

    batch_size, seq_len = normed_hidden.shape[:2]
    attn = layer.self_attn
    hidden_shape = (batch_size, seq_len, -1, attn.head_dim)

    q = attn.q_norm(attn.q_proj(normed_hidden).view(hidden_shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(normed_hidden).view(hidden_shape)).transpose(1, 2)
    value_states = attn.v_proj(normed_hidden).view(hidden_shape).transpose(1, 2) if include_value else None
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)

    raw_q_heads = int(q.shape[1])
    raw_k_heads = int(k.shape[1])
    if repeat_key_value:
        k = repeat_kv(k, attn.num_key_value_groups)
        if value_states is not None:
            value_states = repeat_kv(value_states, attn.num_key_value_groups)

    scale_sqrt = math.sqrt(float(attn.scaling))
    state = {
        "layer": layer,
        "attn": attn,
        "q_scaled": (q.float() * scale_sqrt).detach(),
        "k_scaled": (k.float() * scale_sqrt).detach(),
        "q_heads": raw_q_heads,
        "k_heads": raw_k_heads,
        "key_head_indices": qwen_key_head_indices(raw_q_heads, raw_k_heads),
    }
    if include_value:
        state["value_states"] = value_states
    return state


def qwen_qkv_from_hidden_states( 
    model,
    input_ids: torch.Tensor,
    outputs,
    *,
    layer_idx: int,
    device,
    repeat_key_value: bool = False,
    include_value: bool = False,
):
    """Extract scaled q/k/v from a model output's stored hidden states."""

    batch_size, seq_len = input_ids.shape
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
    layer = model.model.layers[layer_idx]
    hidden_states = layer.input_layernorm(outputs.hidden_states[layer_idx])
    cos, sin = model.model.rotary_emb(hidden_states, position_ids)
    state = qwen_qkv_from_normed_hidden(
        layer,
        hidden_states,
        (cos, sin),
        repeat_key_value=repeat_key_value,
        include_value=include_value,
    )
    state["causal_mask"] = causal_mask(seq_len, device)
    return state


def selected_head_from_hidden_states(model, input_ids: torch.Tensor, outputs, *, layer_idx: int, head_idx: int, device): 
    """Return one query head, its mapped key head, and the score matrix."""

    state = qwen_qkv_from_hidden_states(
        model,
        input_ids,
        outputs,
        layer_idx=layer_idx,
        device=device,
        repeat_key_value=False,
        include_value=False,
    )
    key_head_idx = qwen_key_head_idx(head_idx, state["q_heads"], state["k_heads"])
    q_scaled = state["q_scaled"][:, head_idx]
    k_scaled = state["k_scaled"][:, key_head_idx]
    score_by_seq = torch.einsum("bsd,btd->bst", q_scaled, k_scaled)

    return {
        "layer": state["layer"],
        "attn": state["attn"],
        "q_scaled": q_scaled,
        "k_scaled": k_scaled,
        "score_by_seq": score_by_seq,
        "causal_mask": state["causal_mask"],
        "q_heads": int(state["q_heads"]),
        "k_heads": int(state["k_heads"]),
        "key_head_idx": int(key_head_idx),
    }
