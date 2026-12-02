from __future__ import annotations

from collections import defaultdict

import torch


QWEN_LINEAR_NAMES = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def transformer_blocks(model):
    for path in ("model.layers", "model.model.layers", "transformer.h"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError("Cannot locate Transformer block list")


def linear_modules(block) -> dict[str, torch.nn.Linear]:
    result = {}
    for name, module in block.named_modules():
        if isinstance(module, torch.nn.Linear) and name.split(".")[-1] in QWEN_LINEAR_NAMES:
            result[name] = module
    if not result:
        raise RuntimeError("No supported Qwen linear projections found in block")
    return result


class HessianAccumulator:
    def __init__(self):
        self.xtx: dict[str, torch.Tensor] = {}
        self.count: defaultdict[str, int] = defaultdict(int)

    def hook(self, name: str):
        def collect(_module, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            gram = (x.T @ x).cpu()
            if name not in self.xtx:
                self.xtx[name] = gram
            else:
                self.xtx[name].add_(gram)
            self.count[name] += x.shape[0]
        return collect

    def means(self) -> dict[str, torch.Tensor]:
        return {name: matrix.div(self.count[name]).contiguous() for name, matrix in self.xtx.items()}


@torch.inference_mode()
def collect_block_hessians(model, block, batches, device: torch.device) -> dict[str, torch.Tensor]:
    accumulator = HessianAccumulator()
    handles = [module.register_forward_pre_hook(accumulator.hook(name))
               for name, module in linear_modules(block).items()]
    try:
        for batch in batches:
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            model(**inputs, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return accumulator.means()

