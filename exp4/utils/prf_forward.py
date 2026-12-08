import torch
import math
import torch.nn.functional as F

from common.rf_variance import log_variance_pairwise_torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

def symmetric_prf(
    x: torch.Tensor,
    omega: torch.Tensor,
    attention_scaling: float,
) -> torch.Tensor:
    """x: [b,h,t,d_h], omega: [h,2m,d_h] -> [b,h,t,2m]."""
    # attention_scaling = d_h^{-1/2}; sqrt(attention_scaling) = d_h^{-1/4}
    x = x.float() * math.sqrt(float(attention_scaling))
    projection = torch.einsum("bhtd,hfd->bhtf", x, omega.float())
    correction = 0.5 * x.square().sum(dim=-1, keepdim=True)
    return torch.exp(projection - correction) / math.sqrt(omega.shape[1])


def make_exact_pair_mask(
    q_last: torch.Tensor,
    k_prefix: torch.Tensor,
    attention_scaling: float,
    *,
    strategy: str,
    fraction: float,
    pair_skip_generator: torch.Generator | None,
    rf_mc_samples: int,
) -> torch.Tensor:
    """Select final-query/prefix-key pairs restored to exact attention."""
    _, q_heads, prefix_count, _ = k_prefix.shape
    exact_pair_mask = torch.zeros((q_heads, prefix_count), device=k_prefix.device, dtype=torch.bool)
    skip_count = int(math.floor(float(prefix_count) * float(fraction)))
    if strategy == "none" or fraction <= 0.0 or skip_count <= 0:
        return exact_pair_mask
    if skip_count >= prefix_count:
        return torch.ones_like(exact_pair_mask)

    if strategy == "random":
        scores = torch.rand((q_heads, prefix_count), device=k_prefix.device, generator=pair_skip_generator)
    else:
        scale = math.sqrt(float(attention_scaling))
        q_scaled = (q_last.float() * scale).squeeze(0)
        k_scaled = (k_prefix.float() * scale).squeeze(0)
        scores = log_variance_pairwise_torch(q_scaled, k_scaled, "PRF_hyp+").squeeze(1)
        scores = scores - math.log(float(rf_mc_samples))
        if scores.isnan().any() or scores.isinf().any():
            raise RuntimeError("NaN or Inf detected in log variance scores. Check the input tensors for numerical stability.")
        if strategy == "low_variance":
            scores = -scores
        elif strategy != "high_variance":
            raise ValueError(f"Unknown pair skip strategy: {strategy}")

    selected = torch.topk(scores, k=skip_count, dim=1).indices
    exact_pair_mask.scatter_(dim=1, index=selected, value=True)
    return exact_pair_mask


def prf_qwen3_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    past_key_values=None,
    **kwargs,
):
    if past_key_values is not None:
        raise RuntimeError("This notebook assumes use_cache=False.")
    if not hasattr(self, "omega"):
        raise RuntimeError("Omega has not been registered on this attention layer.")

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query, key = apply_rotary_pos_emb(query, key, cos, sin)

    key = repeat_kv(key, self.num_key_value_groups)
    value = repeat_kv(value, self.num_key_value_groups)

    batch_size, _, seq_len, _ = query.shape
    if batch_size != 1:
        raise ValueError("This validation notebook requires batch_size=1.")
    if key.shape[-2] != seq_len:
        raise ValueError("This notebook assumes no KV cache and matching query/key sequence lengths.")

    scores = torch.matmul(query, key.transpose(2, 3)) * self.scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    else:
        raise RuntimeError("This notebook assumes attention_mask is provided.")

    attention_weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    attention_weights = F.dropout(
        attention_weights,
        p=0.0 if not self.training else self.attention_dropout,
        training=self.training,
    )
    attention_output = torch.matmul(attention_weights, value)

    q_last = query[:, :, -1:, :]
    k_last = key[:, :, -1, :]
    v_last = value[:, :, -1, :]

    if seq_len > 1:
        k_prefix = key[:, :, :-1, :]
        v_prefix = value[:, :, :-1, :]
        exact_pair_mask = make_exact_pair_mask(
            q_last,
            k_prefix,
            self.scaling,
            strategy=self.pair_skip_strategy,
            fraction=self.pair_skip_fraction,
            pair_skip_generator=self.pair_skip_generator,
            rf_mc_samples=self.rf_mc_samples,
        )

        phi_q = symmetric_prf(q_last, self.omega, self.scaling).squeeze(2)
        phi_k = symmetric_prf(k_prefix, self.omega, self.scaling)
        phi_k = phi_k.masked_fill(exact_pair_mask[None, :, :, None], 0.0)

        kv_state = torch.einsum(
            "bhtf,bhtd->bhfd",
            phi_k,
            v_prefix.float(),
        )
        k_state = phi_k.sum(dim=2)

        prf_numerator = torch.einsum("bhf,bhfd->bhd", phi_q, kv_state)
        prf_denominator = torch.einsum("bhf,bhf->bh", phi_q, k_state)

        exact_prefix_scores = (q_last.float() * k_prefix.float()).sum(dim=-1) * self.scaling
        exact_prefix_scores = exact_prefix_scores.masked_fill(~exact_pair_mask[None, :, :], -torch.inf)
        exact_prefix_weights = torch.exp(exact_prefix_scores)
        if exact_prefix_weights.isnan().any() or exact_prefix_weights.isinf().any():
            raise RuntimeError("NaN or Inf detected in exact prefix weights. Check the input tensors for numerical stability.")
        exact_prefix_numerator = torch.einsum("bht,bhtd->bhd", exact_prefix_weights, v_prefix.float())
        exact_prefix_denominator = exact_prefix_weights.sum(dim=-1)
    else:
        raise ValueError("Expected seq_len > 1.")

    self_score = torch.exp(
        (q_last.squeeze(2).float() * k_last.float()).sum(dim=-1) * self.scaling
    )
    hybrid_last = (
        prf_numerator + exact_prefix_numerator + self_score.unsqueeze(-1) * v_last.float()
    ) / (
        prf_denominator + exact_prefix_denominator + self_score
    ).unsqueeze(-1)

    attention_output[:, :, -1, :] = hybrid_last.to(attention_output.dtype)
    attention_output = attention_output.transpose(1, 2).contiguous()
    attention_output = attention_output.reshape(*input_shape, -1).contiguous()
    attention_output = self.o_proj(attention_output)
    return attention_output, attention_weights


def register_symmetric_omega(
    model,
    m: int,
    seed: int,
    *,
    pair_skip_strategy: str = "none",
    pair_skip_fraction: float = 0.0,
    pair_skip_random_base_seed: int = 10_000,
) -> None:
    """Register independent symmetric PRF features for every attention head in each layer."""
    generator = torch.Generator(device="cpu").manual_seed(seed)

    for layer_idx, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        num_heads = int(attn.q_proj.out_features // attn.head_dim)
        base = torch.randn(
            num_heads,
            m,
            attn.head_dim,
            generator=generator,
            dtype=torch.float32,
        )
        omega = torch.cat((base, -base), dim=1)  # [num_heads, 2m, d_h]

        assert not hasattr(attn, "omega"), f"Expected attn.omega to not exist yet for layer {layer_idx}."
        attn.register_buffer(
            "omega",
            omega.to(attn.q_proj.weight.device),
            persistent=False,
        )
        attn.pair_skip_strategy = pair_skip_strategy
        attn.pair_skip_fraction = float(pair_skip_fraction)
        attn.rf_mc_samples = int(m)
        attn.pair_skip_generator = torch.Generator(device=attn.q_proj.weight.device)
        attn.pair_skip_generator.manual_seed(int(pair_skip_random_base_seed + layer_idx))
