from __future__ import annotations

"""Selected-submatrix exhaustive search for exp2 variance-bound figures."""

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import torch
from tqdm.auto import tqdm


@dataclass(frozen=True)
class BoundSearchConfig: 
    """Chunk sizes and bound dimensions for selected-submatrix search/eval."""

    selection_size: int = 8
    feature_dim: int = 2
    query_chunk_size: int = 128
    key_chunk_size: int = 4096
    variance_chunk_size: int = 4096


def find_distinct_argmax_submatrices(score_by_seq, *, config: BoundSearchConfig, device: str | torch.device | None = None): 
    """Find selected query/key submatrices with distinct row-wise argmax columns.

    `score_by_seq` has shape `[batch, seq, seq]`. The return value is a
    sorted list of trial dictionaries plus aggregate search stats. Trial order
    is descending by `(C, delta)` and is part of exp2 characterization.
    """

    scores = score_by_seq if isinstance(score_by_seq, torch.Tensor) else torch.as_tensor(score_by_seq, dtype=torch.float32)
    if scores.ndim != 3:
        raise ValueError(f"score_by_seq must have shape [batch, seq, seq], got {tuple(scores.shape)}.")
    work_device = torch.device(device) if device is not None else scores.device
    scores = scores.to(work_device)

    batch_size, seq_len, _ = scores.shape
    selection_size = int(config.selection_size)
    total_patterns_per_sequence = math.comb(seq_len + 1, 2 * selection_size)
    total_patterns = total_patterns_per_sequence * batch_size
    column_ids = torch.arange(selection_size, device=work_device)
    trials = []
    total_checked = 0
    distinct_argmax_rejected = 0

    with tqdm(total=total_patterns, desc="selected submatrices") as pbar:
        for min_query in range(selection_size - 1, seq_len - selection_size + 1):
            key_combos_np = np.array(list(combinations(range(min_query + 1), selection_size)), dtype=np.int64)
            query_tails_np = np.array(list(combinations(range(min_query + 1, seq_len), selection_size - 1)), dtype=np.int64)
            query_combos_np = np.column_stack(
                [np.full(query_tails_np.shape[0], min_query, dtype=np.int64), query_tails_np]
            )

            for seq_idx in range(batch_size):
                score_matrix = scores[seq_idx] # (seq_len, seq_len)
                for q0 in range(0, len(query_combos_np), config.query_chunk_size):
                    query_chunk_np = query_combos_np[q0 : q0 + config.query_chunk_size]
                    score_rows = score_matrix[torch.as_tensor(query_chunk_np, dtype=torch.long, device=work_device)] # (query_chunk_size, selection_size, seq_len)
                    for k0 in range(0, len(key_combos_np), config.key_chunk_size):
                        key_chunk_np = key_combos_np[k0 : k0 + config.key_chunk_size]
                        key_chunk = torch.as_tensor(key_chunk_np, dtype=torch.long, device=work_device)
                        batch_patterns = int(len(query_chunk_np) * len(key_chunk_np))
                        total_checked += batch_patterns

                        selected_scores = score_rows[:, :, key_chunk].permute(0, 2, 1, 3).contiguous()
                        argmax_cols = torch.argmax(selected_scores, dim=-1) # (query_chunk_size, key_chunk_size, selection_size)
                        distinct = torch.all(torch.sort(argmax_cols, dim=-1).values == column_ids, dim=-1) # (query_chunk_size, key_chunk_size)
                        accepted_idx = torch.nonzero(distinct, as_tuple=False)
                        accepted_count = int(accepted_idx.shape[0])
                        distinct_argmax_rejected += batch_patterns - accepted_count

                        if accepted_count:
                            accepted_scores = selected_scores[accepted_idx[:, 0], accepted_idx[:, 1]]
                            top2 = torch.topk(accepted_scores, k=2, dim=-1).values
                            C_values = top2[:, :, 0].min(dim=-1).values.detach().cpu().numpy()
                            delta_values = (top2[:, :, 0] - top2[:, :, 1]).min(dim=-1).values.detach().cpu().numpy()
                            argmax_acc = argmax_cols[accepted_idx[:, 0], accepted_idx[:, 1]].detach().cpu().numpy()
                            accepted_np = accepted_idx.detach().cpu().numpy()
                            for local_idx, (q_local, k_local) in enumerate(accepted_np):
                                trials.append(
                                    {
                                        "seq_idx": int(seq_idx),
                                        "query_positions": tuple(int(x) for x in query_chunk_np[q_local]),
                                        "key_positions": tuple(int(x) for x in key_chunk_np[k_local]),
                                        "C": float(C_values[local_idx]),
                                        "delta": float(delta_values[local_idx]),
                                        "argmax_cols": tuple(int(x) for x in argmax_acc[local_idx].tolist()),
                                    }
                                )
                        pbar.update(batch_patterns)

    stats = {
        "total_checked": int(total_checked),
        "distinct_argmax_rejected": int(distinct_argmax_rejected),
        "accepted_trials": int(len(trials)),
        "patterns_per_sequence": int(total_patterns_per_sequence),
        "patterns_total": int(total_patterns),
    }
    trials.sort(key=lambda row: (row["C"], row["delta"]), reverse=True)
    return trials, stats
