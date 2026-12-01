import torch
from quantize_rtn import quantize_rtn, expected_output_mse


def module_error_statistics(module, hessian, bits=(4, 3, 2), group_size=128):
    rows = []
    for bit in bits:
        q = quantize_rtn(module.weight.detach().cpu(), bit, group_size)
        d = q.float() - module.weight.detach().cpu().float()
        rows.append({"bits": bit, "weight_mse": float(d.square().mean()),
                     "expected_output_mse": expected_output_mse(module.weight.detach().cpu(), q, hessian)})
    return rows

