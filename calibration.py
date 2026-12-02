from __future__ import annotations

import random
from collections.abc import Iterator

import numpy as np
import torch
from datasets import load_dataset


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def load_wikitext2(tokenizer, num_samples: int = 32, seq_len: int = 512, seed: int = 42,
                   dataset_name: str = "wikitext", dataset_config: str = "wikitext-2-raw-v1",
                   split: str = "train") -> list[dict[str, torch.Tensor]]:
    dataset = load_dataset(dataset_name, dataset_config, split=split)
    text = "\n\n".join(row["text"] for row in dataset if row["text"].strip())
    token_ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    max_start = token_ids.numel() - seq_len
    if max_start < 0:
        raise ValueError(f"Dataset has {token_ids.numel()} tokens, fewer than seq_len={seq_len}")
    generator = torch.Generator().manual_seed(seed)
    starts = torch.randperm(max_start + 1, generator=generator)[:num_samples]
    if starts.numel() < num_samples:
        raise ValueError(f"Requested {num_samples} samples, but only {starts.numel()} windows exist")
    return [
        {
            "input_ids": token_ids[start:start + seq_len].unsqueeze(0),
            "attention_mask": torch.ones(1, seq_len, dtype=torch.long),
        }
        for start in starts.tolist()
    ]


def iter_batches(samples: list[dict[str, torch.Tensor]], batch_size: int = 1) -> Iterator[dict[str, torch.Tensor]]:
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    for start in range(0, len(samples), batch_size):
        part = samples[start:start + batch_size]
        yield {key: torch.cat([sample[key] for sample in part], dim=0) for key in part[0]}

