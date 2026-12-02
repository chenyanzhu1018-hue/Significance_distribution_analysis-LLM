from __future__ import annotations

import math

import numpy as np
import torch


def compute_hessian(x: torch.Tensor) -> torch.Tensor:
    x = x.reshape(-1, x.shape[-1]).float()
    return x.T @ x / x.shape[0]


def _factorize(hessian: torch.Tensor, damp: float, device: torch.device):
    h = hessian.to(device=device, dtype=torch.float32).clone()
    damping = damp * h.diag().mean().clamp_min(1e-8)
    h.diagonal().add_(damping)
    try:
        chol = torch.linalg.cholesky(h)
    except RuntimeError:
        jitter = damping.clamp_min(torch.tensor(1e-6, device=device))
        h.diagonal().add_(10 * jitter)
        chol = torch.linalg.cholesky(h)
    return h, chol, float(damping.item())


def compute_salience(weight: torch.Tensor, hessian: torch.Tensor, damp: float = 0.01,
                     device: str | torch.device = "cpu"):
    target = torch.device(device)
    _, chol, damping = _factorize(hessian, damp, target)
    h_inv = torch.cholesky_inverse(chol)
    upper = torch.linalg.cholesky(h_inv, upper=True)
    w = weight.to(device=target, dtype=torch.float32)
    main = w.square() / (h_inv.diag().square().unsqueeze(0) + 1e-12)
    appendix = w.square() / (upper.diag().square().unsqueeze(0) + 1e-12)
    return main.cpu(), appendix.cpu(), {"applied_damping": damping}


def group_salience(salience: torch.Tensor, group_size: int = 128):
    channels = salience.mean(dim=0)
    groups = torch.stack([channels[i:i + group_size].mean()
                          for i in range(0, channels.numel(), group_size)])
    return channels, groups


def gini(values: torch.Tensor) -> float:
    x = values.detach().float().flatten().clamp_min(0).sort().values
    if x.numel() == 0 or x.sum() == 0:
        return 0.0
    n = x.numel()
    index = torch.arange(1, n + 1, device=x.device)
    result = 2 * (index * x).sum() / (n * x.sum()) - (n + 1) / n
    return float(result.clamp(0, 1).item())


def top_share(values: torch.Tensor, fraction: float) -> float:
    x = values.detach().float().flatten().clamp_min(0)
    count = max(1, math.ceil(x.numel() * fraction))
    return float((x.topk(count).values.sum() / x.sum().clamp_min(1e-12)).item())


def concentration_metrics(salience: torch.Tensor, group_size: int = 128) -> dict[str, float]:
    channels, groups = group_salience(salience, group_size)
    return {
        "salience_mean": float(salience.mean()),
        "salience_median": float(salience.median()),
        "salience_max": float(salience.max()),
        "top_1pct_weight_share": top_share(salience, 0.01),
        "top_5pct_channel_share": top_share(channels, 0.05),
        "gini": gini(salience),
        "group_cv": float((groups.std(unbiased=False) / groups.mean().clamp_min(1e-12)).item()),
    }


def downsample_matrix(matrix: torch.Tensor, max_rows: int = 256, max_cols: int = 256) -> torch.Tensor:
    rows = torch.linspace(0, matrix.shape[0] - 1, min(max_rows, matrix.shape[0])).long()
    cols = torch.linspace(0, matrix.shape[1] - 1, min(max_cols, matrix.shape[1])).long()
    return matrix[rows][:, cols].contiguous()


def spearman(x, y) -> tuple[float, float]:
    from scipy.stats import spearmanr
    result = spearmanr(np.asarray(x), np.asarray(y), nan_policy="omit")
    return float(result.statistic), float(result.pvalue)

