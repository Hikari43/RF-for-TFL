from __future__ import annotations

"""WikiText-2 token sequence helpers for Qwen experiment notebooks."""

import torch
from datasets import load_dataset


def wikitext_word_token_ids(tokenizer, *, split: str, required_tokens: int, word_multiplier: int = 2) -> torch.Tensor: 
    """Tokenize enough WikiText-2 words to provide `required_tokens` ids."""

    raw_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    words = []
    token_ids = None
    for row in raw_dataset:
        words.extend(row["text"].split())
        if len(words) >= int(word_multiplier) * int(required_tokens):
            token_ids = tokenizer(" ".join(words), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            if token_ids.numel() >= required_tokens:
                break
    if token_ids is None or token_ids.numel() < required_tokens:
        token_ids = tokenizer(" ".join(words), return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    if token_ids.numel() < required_tokens:
        raise ValueError(f"got {token_ids.numel()} tokens, need {required_tokens}")
    return token_ids.contiguous()


def wikitext_sequences(tokenizer, *, split: str, num_sequences: int, seq_len: int, word_multiplier: int = 2) -> torch.Tensor: 
    """Return contiguous token ids shaped `[num_sequences, seq_len]` on CPU."""

    required_tokens = int(num_sequences) * int(seq_len)
    token_ids = wikitext_word_token_ids(
        tokenizer,
        split=split,
        required_tokens=required_tokens,
        word_multiplier=word_multiplier,
    )
    return token_ids[:required_tokens].view(num_sequences, seq_len).contiguous()
