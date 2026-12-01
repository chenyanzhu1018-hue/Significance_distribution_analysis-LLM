import torch


def quantize_rtn(weight, bits=4, group_size=128):
    """Symmetric per-output-channel, per-input-group RTN; returns dequantized weights."""
    if bits < 2: raise ValueError("bits must be >= 2")
    w = weight.float(); out = torch.empty_like(w); qmax = 2 ** (bits - 1) - 1
    for start in range(0, w.shape[1], group_size):
        block = w[:, start:start+group_size]
        scale = block.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
        out[:, start:start+group_size] = (block / scale).round().clamp(-qmax, qmax) * scale
    return out.to(weight.dtype)


def expected_output_mse(weight, quantized, hessian):
    delta = (quantized - weight).float()
    return float(torch.einsum("oi,ij,oj->", delta, hessian.float(), delta) / delta.shape[0])

