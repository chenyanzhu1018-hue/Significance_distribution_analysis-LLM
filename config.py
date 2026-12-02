from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ExperimentConfig:
    model_name: str = "Qwen/Qwen3-1.7B"
    dataset_name: str = "wikitext"
    dataset_config: str = "wikitext-2-raw-v1"
    dataset_split: str = "train"
    num_samples: int = 32
    seq_len: int = 512
    batch_size: int = 1
    group_size: int = 128
    bits: tuple[int, ...] = (4, 3, 2)
    seeds: tuple[int, ...] = (42, 43, 44)
    damp: float = 0.01
    model_dtype: str = "float16"
    hessian_device: str = "auto"
    layer_start: int = 0
    layer_end: int | None = None
    save_hessian: bool = False
    resume: bool = True
    heatmap_rows: int = 256
    heatmap_cols: int = 256
    results_dir: Path = field(default_factory=lambda: Path(__file__).parent / "results")

    def run_name(self, seed: int | None = None) -> str:
        actual_seed = self.seeds[0] if seed is None else seed
        return f"n{self.num_samples}_l{self.seq_len}_s{actual_seed}"

    def run_dir(self, seed: int | None = None) -> Path:
        return self.results_dir / "runs" / self.run_name(seed)

    def prepare_dirs(self, seed: int | None = None) -> Path:
        run = self.run_dir(seed)
        for name in ("salience", "statistics", "layer_error", "figures", "hessian", "activation_cache"):
            (run / name).mkdir(parents=True, exist_ok=True)
        (self.results_dir / "aggregate").mkdir(parents=True, exist_ok=True)
        return run

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["results_dir"] = str(self.results_dir)
        return data

    def validate(self) -> None:
        if self.num_samples < 1 or self.seq_len < 1 or self.batch_size < 1:
            raise ValueError("num_samples, seq_len and batch_size must be positive")
        if self.group_size < 1:
            raise ValueError("group_size must be positive")
        if self.damp < 0:
            raise ValueError("damp must be non-negative")
        if self.layer_start < 0 or (self.layer_end is not None and self.layer_end <= self.layer_start):
            raise ValueError("layer range must satisfy 0 <= layer_start < layer_end")
        if not set(self.bits).issubset({2, 3, 4}):
            raise ValueError("bits must contain only 2, 3 or 4")

