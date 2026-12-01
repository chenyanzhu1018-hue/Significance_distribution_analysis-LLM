from dataclasses import dataclass, field
from pathlib import Path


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
    results_dir: Path = field(default_factory=lambda: Path(__file__).parent / "results")

    def prepare_dirs(self) -> None:
        for name in ("salience", "statistics", "layer_error", "figures"):
            (self.results_dir / name).mkdir(parents=True, exist_ok=True)

