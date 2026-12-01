from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_summary(csv_path, output_dir):
    df = pd.read_csv(csv_path); out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.lineplot(data=df, x="layer", y="gini", hue="module_type", marker="o", ax=ax)
    ax.set(title="Salience inequality across depth", xlabel="Transformer layer", ylabel="Gini coefficient")
    fig.tight_layout(); fig.savefig(out / "figure3_depth_salience.png", dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=df, x="module_type", y="top_5pct_channel_share", ax=ax)
    ax.tick_params(axis="x", rotation=35); fig.tight_layout()
    fig.savefig(out / "figure4_module_salience.png", dpi=300); plt.close(fig)

