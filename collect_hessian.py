from collections import defaultdict
import torch


class HessianAccumulator:
    def __init__(self):
        self.xtx = {}
        self.count = defaultdict(int)

    def hook(self, name):
        def collect(_module, args):
            x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
            gram = x.T @ x
            gram = gram.cpu()
            self.xtx[name] = self.xtx.get(name, torch.zeros_like(gram)) + gram
            self.count[name] += x.shape[0]
        return collect

    def means(self):
        return {name: value / self.count[name] for name, value in self.xtx.items()}


@torch.inference_mode()
def collect_block_hessians(model, block, batches, device):
    acc = HessianAccumulator(); handles = []
    for name, module in block.named_modules():
        if isinstance(module, torch.nn.Linear):
            handles.append(module.register_forward_pre_hook(acc.hook(name)))
    try:
        for batch in batches:
            model(**{k: v.to(device) for k, v in batch.items()}, use_cache=False)
    finally:
        for handle in handles: handle.remove()
    return acc.means()


def transformer_blocks(model):
    candidates = ("model.layers", "model.model.layers", "transformer.h")
    for path in candidates:
        obj = model
        try:
            for part in path.split("."): obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError("Cannot locate Transformer block list")

