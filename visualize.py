from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_run(run_dir: str | Path) -> list[Path]:
    run = Path(run_dir)
    out = run / "figures"
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(run / "statistics" / "salience_summary.csv")
    sns.set_theme(style="whitegrid", context="paper")
    created = []

    artifacts = sorted((run / "salience").glob("*.pt"))
    if artifacts:
        item = torch.load(artifacts[0], map_location="cpu", weights_only=True)
        heatmap = np.log10(item["heatmap_main"].numpy() + 1e-30)
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(heatmap, cmap="magma", ax=ax, cbar_kws={"label": "log10 salience"})
        ax.set(title=f"Weight salience heatmap: {artifacts[0].stem}", xlabel="Sampled input channels", ylabel="Sampled output channels")
        path = out / "figure1_salience_heatmap.png"; _save(fig, path); created.append(path)

        channels = item["channel_main"].numpy()
        order = np.argsort(channels)[::-1]
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.plot(np.arange(channels.size), channels[order], linewidth=1)
        ax.set_yscale("log"); ax.set(title=f"Ranked channel salience: {artifacts[0].stem}", xlabel="Channel rank", ylabel="Mean salience (log scale)")
        path = out / "figure2_channel_salience.png"; _save(fig, path); created.append(path)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=summary, x="layer", y="gini", hue="module_type", marker="o", ax=ax)
    ax.set(title="Salience inequality across depth", xlabel="Transformer layer", ylabel="Gini coefficient")
    path = out / "figure3_depth_salience.png"; _save(fig, path); created.append(path)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=summary, x="module_type", y="top_5pct_channel_share", ax=ax)
    ax.tick_params(axis="x", rotation=35)
    ax.set(title="Channel salience concentration by projection", xlabel="Projection", ylabel="Top-5% channel share")
    path = out / "figure4_module_salience.png"; _save(fig, path); created.append(path)

    activation = run / "layer_error" / "activation_error.csv"
    if activation.exists():
        frame = pd.read_csv(activation)
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.lineplot(data=frame, x="layer", y="relative_l2_error", hue="bits", marker="o", palette="viridis", ax=ax)
        ax.set(title="Layerwise activation error propagation", xlabel="Transformer layer", ylabel="Relative L2 error")
        path = out / "figure5_layer_error.png"; _save(fig, path); created.append(path)
    return created


def plot_aggregate(results_dir: str | Path) -> list[Path]:
    root = Path(results_dir)
    aggregate = root / "aggregate"
    out = aggregate / "figures"
    out.mkdir(parents=True, exist_ok=True)
    created = []
    stability = aggregate / "q3_channel_rank_stability.csv"
    if stability.exists() and stability.stat().st_size:
        frame = pd.read_csv(stability)
        if not frame.empty:
            fig, ax = plt.subplots(figsize=(9, 4.8))
            sns.histplot(frame["spearman"], bins=25, ax=ax)
            ax.set(title="Cross-calibration channel-rank stability", xlabel="Spearman rho", ylabel="Module comparisons")
            path = out / "q3_rank_stability.png"; _save(fig, path); created.append(path)
    return created

