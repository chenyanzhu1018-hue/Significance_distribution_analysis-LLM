from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import torch

from calibration import iter_batches
from collect_hessian import linear_modules, transformer_blocks
from quantize_rtn import quantize_rtn


def _hidden(output):
    if isinstance(output, tuple):
        return output[0]
    return output


@torch.inference_mode()
def save_reference_activations(model, samples, device: torch.device, cache_dir: Path,
                               batch_size: int = 1) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    blocks = transformer_blocks(model)
    captured = [None] * len(blocks)
    handles = []
    for index, block in enumerate(blocks):
        def hook(_module, _args, output, idx=index):
            captured[idx] = _hidden(output).detach().to(device="cpu", dtype=torch.float16)
        handles.append(block.register_forward_hook(hook))
    try:
        for batch_index, batch in enumerate(iter_batches(samples, batch_size)):
            model(**{key: value.to(device) for key, value in batch.items()}, use_cache=False)
            torch.save(captured, cache_dir / f"batch_{batch_index:04d}.pt")
            captured = [None] * len(blocks)
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def quantize_model_inplace(model, bits: int, group_size: int) -> None:
    for block in transformer_blocks(model):
        for module in linear_modules(block).values():
            quantized = quantize_rtn(module.weight.data.cpu(), bits, group_size)
            module.weight.data.copy_(quantized.to(module.weight.device))


@torch.inference_mode()
def compare_quantized_activations(model, samples, device: torch.device, cache_dir: Path,
                                  bits: int, batch_size: int = 1) -> pd.DataFrame:
    blocks = transformer_blocks(model)
    sums = [{"sq_error": 0.0, "ref_sq": 0.0, "dot": 0.0, "quant_sq": 0.0, "count": 0}
            for _ in blocks]
    reference = [None] * len(blocks)
    handles = []
    for index, block in enumerate(blocks):
        def hook(_module, _args, output, idx=index):
            quant = _hidden(output).detach().float().cpu()
            ref = reference[idx].float()
            delta = quant - ref
            sums[idx]["sq_error"] += float(delta.square().sum())
            sums[idx]["ref_sq"] += float(ref.square().sum())
            sums[idx]["dot"] += float((ref * quant).sum())
            sums[idx]["quant_sq"] += float(quant.square().sum())
            sums[idx]["count"] += ref.numel()
        handles.append(block.register_forward_hook(hook))
    try:
        for batch_index, batch in enumerate(iter_batches(samples, batch_size)):
            reference = torch.load(cache_dir / f"batch_{batch_index:04d}.pt", map_location="cpu", weights_only=True)
            model(**{key: value.to(device) for key, value in batch.items()}, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    rows = []
    for layer, values in enumerate(sums):
        cosine = values["dot"] / max((values["ref_sq"] * values["quant_sq"]) ** 0.5, 1e-12)
        rows.append({"layer": layer, "bits": bits,
                     "activation_mse": values["sq_error"] / max(values["count"], 1),
                     "relative_l2_error": (values["sq_error"] / max(values["ref_sq"], 1e-12)) ** 0.5,
                     "cosine_similarity": cosine})
    return pd.DataFrame(rows)


def cleanup_activation_cache(cache_dir: Path) -> None:
    if cache_dir.exists():
        shutil.rmtree(cache_dir)

