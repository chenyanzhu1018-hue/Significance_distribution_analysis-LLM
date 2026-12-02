from __future__ import annotations

import torch

from compute_salience import spearman
from quantize_rtn import channel_error_proxy, expected_output_mse, quantize_rtn


def module_error_statistics(module, hessian: torch.Tensor, channel_salience: torch.Tensor,
                            bits=(4, 3, 2), group_size: int = 128):
    weight = module.weight.detach().cpu()
    rows = []
    channel_errors = {}
    for bit in bits:
        quantized = quantize_rtn(weight, bit, group_size)
        delta = quantized.float() - weight.float()
        proxy = channel_error_proxy(weight, quantized, hessian)
        rho, pvalue = spearman(channel_salience.numpy(), proxy.numpy())
        rows.append({
            "bits": bit,
            "weight_mse": float(delta.square().mean()),
            "expected_output_mse": expected_output_mse(weight, quantized, hessian),
            "channel_salience_error_spearman": rho,
            "channel_salience_error_pvalue": pvalue,
        })
        channel_errors[bit] = proxy
    return rows, channel_errors

