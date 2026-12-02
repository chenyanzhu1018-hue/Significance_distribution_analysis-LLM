from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr


def aggregate_runs(results_dir: str | Path) -> dict[str, Path]:
    root = Path(results_dir)
    aggregate = root / "aggregate"
    aggregate.mkdir(parents=True, exist_ok=True)
    summaries = []
    errors = []
    for run_dir in sorted((root / "runs").glob("n*_l*_s*")):
        summary_file = run_dir / "statistics" / "salience_summary.csv"
        error_file = run_dir / "layer_error" / "rtn_error.csv"
        if summary_file.exists():
            frame = pd.read_csv(summary_file)
            frame["run"] = run_dir.name
            summaries.append(frame)
        if error_file.exists():
            frame = pd.read_csv(error_file)
            frame["run"] = run_dir.name
            errors.append(frame)
    if not summaries:
        raise FileNotFoundError("No completed run summaries found")
    summary = pd.concat(summaries, ignore_index=True)
    summary_path = aggregate / "all_salience_runs.csv"
    summary.to_csv(summary_path, index=False)
    paths = {"summary": summary_path}
    if errors:
        error = pd.concat(errors, ignore_index=True)
        error_path = aggregate / "all_rtn_errors.csv"
        error.to_csv(error_path, index=False)
        paths["errors"] = error_path
        joined = summary.merge(error, on=["run", "seed", "num_samples", "seq_len", "layer", "module", "module_type"])
        rows = []
        for bit, part in joined.groupby("bits"):
            for metric in ("salience_mean", "gini", "top_5pct_channel_share"):
                corr = spearmanr(part[metric], part["expected_output_mse"], nan_policy="omit")
                rows.append({"bits": bit, "salience_metric": metric, "error_metric": "expected_output_mse",
                             "spearman": corr.statistic, "pvalue": corr.pvalue, "n": len(part)})
        correlation_path = aggregate / "q4_module_correlations.csv"
        pd.DataFrame(rows).to_csv(correlation_path, index=False)
        paths["q4_correlations"] = correlation_path
    stability_path = aggregate / "q3_channel_rank_stability.csv"
    _channel_rank_stability(root, stability_path)
    paths["q3_stability"] = stability_path
    return paths


def _channel_rank_stability(root: Path, output: Path) -> None:
    records = []
    run_dirs = sorted((root / "runs").glob("n*_l*_s*"))
    for i, left in enumerate(run_dirs):
        for right in run_dirs[i + 1:]:
            left_files = {p.name: p for p in (left / "salience").glob("*.pt")}
            right_files = {p.name: p for p in (right / "salience").glob("*.pt")}
            for name in sorted(left_files.keys() & right_files.keys()):
                a = torch.load(left_files[name], map_location="cpu", weights_only=True)["channel_main"].numpy()
                b = torch.load(right_files[name], map_location="cpu", weights_only=True)["channel_main"].numpy()
                if a.shape != b.shape:
                    continue
                corr = spearmanr(a, b, nan_policy="omit")
                records.append({"run_a": left.name, "run_b": right.name, "artifact": name,
                                "spearman": corr.statistic, "pvalue": corr.pvalue, "channels": a.size})
    pd.DataFrame(records).to_csv(output, index=False)

