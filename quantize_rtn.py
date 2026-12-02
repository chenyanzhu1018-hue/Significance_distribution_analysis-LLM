from __future__ import annotations

import torch


def quantize_rtn(weight: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    if bits < 2:
        raise ValueError("bits must be >= 2")
    if group_size < 1:
        raise ValueError("group_size must be >= 1")
    source = weight.float()
    output = torch.empty_like(source)
    qmax = 2 ** (bits - 1) - 1
    for start in range(0, source.shape[1], group_size):
        block = source[:, start:start + group_size]
        scale = block.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
        codes = (block / scale).round().clamp(-qmax, qmax)
        output[:, start:start + group_size] = codes * scale
    return output.to(weight.dtype)


def expected_output_mse(weight: torch.Tensor, quantized: torch.Tensor, hessian: torch.Tensor) -> float:
    delta = (quantized - weight).float()
    return float(torch.einsum("oi,ij,oj->", delta, hessian.float(), delta) / delta.shape[0])


def channel_error_proxy(weight: torch.Tensor, quantized: torch.Tensor, hessian: torch.Tensor) -> torch.Tensor:
    delta_power = (quantized.float() - weight.float()).square().mean(dim=0)
    return delta_power * hessian.diag().float().clamp_min(0)

