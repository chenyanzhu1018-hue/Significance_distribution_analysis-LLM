import torch


def compute_hessian(x):
    x = x.reshape(-1, x.shape[-1]).float()
    return x.T @ x / x.shape[0]


def compute_salience(w, h, damp=0.01):
    w, h = w.float(), h.float().clone()
    damping = damp * h.diag().mean().clamp_min(1e-8)
    h.diagonal().add_(damping)
    chol = torch.linalg.cholesky(h)
    h_inv = torch.cholesky_inverse(chol)
    u = torch.linalg.cholesky(h_inv, upper=True)
    main = w.square() / (h_inv.diag().square().unsqueeze(0) + 1e-12)
    appendix = w.square() / (u.diag().square().unsqueeze(0) + 1e-12)
    return main, appendix


def group_salience(s, group_size=128):
    channels = s.mean(dim=0)
    groups = torch.stack([channels[i:i+group_size].mean()
                          for i in range(0, channels.numel(), group_size)])
    return channels, groups


def gini(x):
    x = x.detach().float().flatten().clamp_min(0).sort().values
    if x.numel() == 0 or x.sum() == 0: return 0.0
    n = x.numel(); idx = torch.arange(1, n + 1, device=x.device)
    return float((2 * (idx * x).sum() / (n * x.sum()) - (n + 1) / n).item())


def concentration_metrics(s, group_size=128):
    flat = s.flatten(); channels, groups = group_salience(s, group_size)
    def top_share(x, frac):
        k = max(1, int(x.numel() * frac)); return float(x.topk(k).values.sum() / x.sum().clamp_min(1e-12))
    return {"top_1pct_weight_share": top_share(flat, .01),
            "top_5pct_channel_share": top_share(channels, .05),
            "gini": gini(flat),
            "group_cv": float(groups.std(unbiased=False) / groups.mean().clamp_min(1e-12))}

