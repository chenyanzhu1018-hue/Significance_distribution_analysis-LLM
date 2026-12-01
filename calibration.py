import random
import numpy as np
import torch
from datasets import load_dataset


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_wikitext2(tokenizer, num_samples=32, seq_len=512, seed=42):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    if ids.numel() < seq_len:
        raise ValueError(f"Dataset has {ids.numel()} tokens, fewer than seq_len={seq_len}")
    gen = torch.Generator().manual_seed(seed)
    starts = torch.randperm(ids.numel() - seq_len + 1, generator=gen)[:num_samples]
    return [{"input_ids": ids[s:s+seq_len].unsqueeze(0),
             "attention_mask": torch.ones(1, seq_len, dtype=torch.long)} for s in starts]

