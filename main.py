import argparse, importlib.util, json, platform
from pathlib import Path
import pandas as pd
import torch
from config import ExperimentConfig


def check_env():
    print("Python:", platform.python_version()); print("PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print("GPU:", torch.cuda.get_device_name(0)); print("GPU Memory:", round(p.total_memory / 1024**3, 2), "GB")
    for pkg in ["transformers", "datasets", "accelerate", "numpy", "scipy", "matplotlib", "pandas", "seaborn"]:
        print(pkg, importlib.util.find_spec(pkg) is not None)


def run_salience(cfg):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from calibration import load_wikitext2, set_seed
    from collect_hessian import collect_block_hessians, transformer_blocks
    from compute_salience import compute_salience, concentration_metrics, group_salience
    from analyze_layer_error import module_error_statistics
    cfg.prepare_dirs(); set_seed(cfg.seeds[0]); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name, torch_dtype=torch.float16, device_map={"": 0} if device.type == "cuda" else None).eval()
    batches = load_wikitext2(tok, cfg.num_samples, cfg.seq_len, cfg.seeds[0]); rows = []; errors = []
    for layer_idx, block in enumerate(transformer_blocks(model)):
        hessians = collect_block_hessians(model, block, batches, device)
        modules = dict(block.named_modules())
        for name, h in hessians.items():
            module = modules[name]; main, appendix = compute_salience(module.weight.detach().cpu(), h, cfg.damp)
            channels, groups = group_salience(main, cfg.group_size)
            stem = f"layer_{layer_idx:02d}_{name.replace('.', '_')}"
            torch.save({"channel_main": channels, "group_main": groups,
                        "channel_appendix": group_salience(appendix, cfg.group_size)[0]}, cfg.results_dir / "salience" / f"{stem}.pt")
            row = {"layer": layer_idx, "module": name, "module_type": name.split(".")[-1], **concentration_metrics(main, cfg.group_size)}
            rows.append(row)
            for e in module_error_statistics(module, h, cfg.bits, cfg.group_size): errors.append({"layer": layer_idx, "module": name, **e})
        pd.DataFrame(rows).to_csv(cfg.results_dir / "statistics" / "salience_summary.csv", index=False)
        pd.DataFrame(errors).to_csv(cfg.results_dir / "layer_error" / "rtn_error.csv", index=False)
        del hessians
        if device.type == "cuda": torch.cuda.empty_cache()
        print(f"completed layer {layer_idx}")
    (cfg.results_dir / "statistics" / "config.json").write_text(json.dumps(vars(cfg), default=str, indent=2), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("env"); run = sub.add_parser("salience")
    run.add_argument("--num-samples", type=int, default=32); run.add_argument("--seq-len", type=int, default=512)
    sub.add_parser("plot"); a = p.parse_args(); cfg = ExperimentConfig()
    if a.cmd == "env": check_env()
    elif a.cmd == "salience": cfg.num_samples, cfg.seq_len = a.num_samples, a.seq_len; run_salience(cfg)
    else:
        from visualize import plot_summary
        plot_summary(cfg.results_dir / "statistics" / "salience_summary.csv", cfg.results_dir / "figures")


if __name__ == "__main__": main()

