from __future__ import annotations

import argparse
import importlib.util
import json
import platform
from pathlib import Path


def _ensure_manifest(cfg, seed: int, run_dir: Path) -> None:
    keys = ("model_name", "dataset_name", "dataset_config", "dataset_split", "num_samples",
            "seq_len", "batch_size", "group_size", "bits", "damp", "model_dtype")
    current = {key: getattr(cfg, key) for key in keys} | {"seed": seed}
    current = json.loads(json.dumps(current))
    path = run_dir / "manifest.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous != current:
            raise RuntimeError(f"Run directory {run_dir.name} already contains incompatible settings. "
                               "Use a different results directory or remove that run explicitly.")
    else:
        path.write_text(json.dumps(current, indent=2), encoding="utf-8")


def check_env() -> int:
    packages = ["torch", "transformers", "datasets", "accelerate", "numpy", "scipy", "matplotlib", "pandas", "seaborn"]
    print("Python:", platform.python_version())
    missing = []
    for package in packages:
        available = importlib.util.find_spec(package) is not None
        print(f"{package}: {available}")
        if not available:
            missing.append(package)
    if "torch" not in missing:
        import torch
        print("PyTorch:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            print("GPU:", torch.cuda.get_device_name(0))
            print("GPU memory:", round(props.total_memory / 1024 ** 3, 2), "GB")
    return 1 if missing else 0


def _load_model(cfg, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    if cfg.model_dtype not in dtype_map:
        raise ValueError(f"Unsupported model dtype: {cfg.model_dtype}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    kwargs = {"torch_dtype": dtype_map[cfg.model_dtype], "low_cpu_mem_usage": True}
    if device.type == "cuda":
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, **kwargs).eval()
    return model, tokenizer


def _hessian_device(cfg, hessian):
    import torch
    if cfg.hessian_device != "auto":
        return cfg.hessian_device
    if torch.cuda.is_available():
        required = hessian.numel() * 4 * 5
        free, _ = torch.cuda.mem_get_info()
        if free > required + 1024 ** 3:
            return "cuda"
    return "cpu"


def run_salience(cfg, seed: int) -> Path:
    import pandas as pd
    import torch
    from analyze_layer_error import module_error_statistics
    from calibration import iter_batches, load_wikitext2, set_seed
    from collect_hessian import collect_block_hessians, linear_modules, transformer_blocks
    from compute_salience import compute_salience, concentration_metrics, downsample_matrix, group_salience

    cfg.validate()
    run_dir = cfg.prepare_dirs(seed)
    _ensure_manifest(cfg, seed, run_dir)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = _load_model(cfg, device)
    samples = load_wikitext2(tokenizer, cfg.num_samples, cfg.seq_len, seed,
                             cfg.dataset_name, cfg.dataset_config, cfg.dataset_split)
    blocks = transformer_blocks(model)
    layer_end = len(blocks) if cfg.layer_end is None else min(cfg.layer_end, len(blocks))
    for layer_index in range(cfg.layer_start, layer_end):
        layer_csv = run_dir / "statistics" / f"layer_{layer_index:02d}.csv"
        error_csv = run_dir / "layer_error" / f"layer_{layer_index:02d}.csv"
        if cfg.resume and layer_csv.exists() and error_csv.exists():
            print(f"skip completed layer {layer_index}")
            continue
        hessians = collect_block_hessians(model, blocks[layer_index], iter_batches(samples, cfg.batch_size), device)
        modules = linear_modules(blocks[layer_index])
        rows, errors = [], []
        for module_name, hessian in hessians.items():
            module = modules[module_name]
            salience_device = _hessian_device(cfg, hessian)
            main, appendix, numerical = compute_salience(module.weight.detach().cpu(), hessian, cfg.damp, salience_device)
            channels, groups = group_salience(main, cfg.group_size)
            stem = f"layer_{layer_index:02d}_{module_name.replace('.', '_')}"
            error_rows, channel_errors = module_error_statistics(module, hessian, channels, cfg.bits, cfg.group_size)
            torch.save({"channel_main": channels, "group_main": groups,
                        "channel_appendix": group_salience(appendix, cfg.group_size)[0],
                        "heatmap_main": downsample_matrix(main, cfg.heatmap_rows, cfg.heatmap_cols),
                        "channel_error_proxy": channel_errors}, run_dir / "salience" / f"{stem}.pt")
            if cfg.save_hessian:
                torch.save(hessian, run_dir / "hessian" / f"{stem}.pt")
            common = {"seed": seed, "num_samples": cfg.num_samples, "seq_len": cfg.seq_len,
                      "layer": layer_index, "module": module_name, "module_type": module_name.split(".")[-1]}
            rows.append({**common, **concentration_metrics(main, cfg.group_size), **numerical})
            errors.extend([{**common, **entry} for entry in error_rows])
            del main, appendix
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        pd.DataFrame(rows).to_csv(layer_csv, index=False)
        pd.DataFrame(errors).to_csv(error_csv, index=False)
        del hessians
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"completed layer {layer_index}")
    summary_files = sorted((run_dir / "statistics").glob("layer_*.csv"))
    error_files = sorted((run_dir / "layer_error").glob("layer_*.csv"))
    pd.concat([pd.read_csv(path) for path in summary_files], ignore_index=True).to_csv(run_dir / "statistics" / "salience_summary.csv", index=False)
    pd.concat([pd.read_csv(path) for path in error_files], ignore_index=True).to_csv(run_dir / "layer_error" / "rtn_error.csv", index=False)
    (run_dir / "statistics" / "config.json").write_text(json.dumps(cfg.to_dict() | {"active_seed": seed}, indent=2), encoding="utf-8")
    return run_dir


def run_activation_error(cfg, seed: int, bits: int, keep_cache: bool) -> Path:
    import pandas as pd
    import torch
    from activation_error import cleanup_activation_cache, compare_quantized_activations, quantize_model_inplace, save_reference_activations
    from calibration import load_wikitext2, set_seed
    cfg.validate()
    run_dir = cfg.prepare_dirs(seed)
    _ensure_manifest(cfg, seed, run_dir)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = _load_model(cfg, device)
    samples = load_wikitext2(tokenizer, cfg.num_samples, cfg.seq_len, seed,
                             cfg.dataset_name, cfg.dataset_config, cfg.dataset_split)
    cache = run_dir / "activation_cache"
    save_reference_activations(model, samples, device, cache, cfg.batch_size)
    quantize_model_inplace(model, bits, cfg.group_size)
    frame = compare_quantized_activations(model, samples, device, cache, bits, cfg.batch_size)
    output = run_dir / "layer_error" / "activation_error.csv"
    if output.exists():
        previous = pd.read_csv(output)
        previous = previous[previous["bits"] != bits]
        frame = pd.concat([previous, frame], ignore_index=True)
    frame.sort_values(["bits", "layer"]).to_csv(output, index=False)
    if not keep_cache:
        cleanup_activation_cache(cache)
    return output


def build_parser():
    parser = argparse.ArgumentParser(description="Qwen3 weight-salience experiment")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("env")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--num-samples", type=int, default=32)
    common.add_argument("--seq-len", type=int, default=512)
    common.add_argument("--seed", type=int, default=42)
    common.add_argument("--batch-size", type=int, default=1)
    common.add_argument("--layer-start", type=int, default=0)
    common.add_argument("--layer-end", type=int)
    common.add_argument("--hessian-device", choices=("auto", "cpu", "cuda"), default="auto")
    common.add_argument("--model", default="Qwen/Qwen3-1.7B")
    common.add_argument("--model-dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    common.add_argument("--group-size", type=int, default=128)
    common.add_argument("--damp", type=float, default=0.01)
    common.add_argument("--save-hessian", action="store_true")
    common.add_argument("--no-resume", action="store_true")
    sub.add_parser("salience", parents=[common])
    suite = sub.add_parser("suite", parents=[common])
    suite.add_argument("--sample-sizes", type=int, nargs="+", default=(32, 64, 128))
    suite.add_argument("--seeds", type=int, nargs="+", default=(42, 43, 44))
    activation = sub.add_parser("activation-error", parents=[common])
    activation.add_argument("--bits", type=int, choices=(2, 3, 4), required=True)
    activation.add_argument("--keep-cache", action="store_true")
    plot = sub.add_parser("plot")
    plot.add_argument("--run", required=True, help="Run name, e.g. n32_l512_s42")
    sub.add_parser("aggregate")
    return parser


def config_from_args(args):
    from config import ExperimentConfig
    cfg = ExperimentConfig()
    for name in ("num_samples", "seq_len", "batch_size", "layer_start", "layer_end", "hessian_device",
                 "model_dtype", "group_size", "damp", "save_hessian"):
        if hasattr(args, name):
            setattr(cfg, name, getattr(args, name))
    cfg.resume = not getattr(args, "no_resume", False)
    if hasattr(args, "model"):
        cfg.model_name = args.model
    return cfg


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "env":
        return check_env()
    cfg = config_from_args(args)
    if args.command == "salience":
        print(run_salience(cfg, args.seed))
    elif args.command == "suite":
        for size in args.sample_sizes:
            for seed in args.seeds:
                cfg.num_samples = size
                print(run_salience(cfg, seed))
        from statistics_analysis import aggregate_runs
        print(aggregate_runs(cfg.results_dir))
    elif args.command == "activation-error":
        print(run_activation_error(cfg, args.seed, args.bits, args.keep_cache))
    elif args.command == "plot":
        from config import ExperimentConfig
        from visualize import plot_run
        print(plot_run(ExperimentConfig().results_dir / "runs" / args.run))
    elif args.command == "aggregate":
        from statistics_analysis import aggregate_runs
        from visualize import plot_aggregate
        paths = aggregate_runs(cfg.results_dir)
        print(paths)
        print(plot_aggregate(cfg.results_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

