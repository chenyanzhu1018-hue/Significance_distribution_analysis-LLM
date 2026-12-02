import tempfile
import unittest
from pathlib import Path

from config import ExperimentConfig


class ConfigTests(unittest.TestCase):
    def test_run_name_is_reproducible(self):
        cfg = ExperimentConfig(num_samples=64, seq_len=1024)
        self.assertEqual(cfg.run_name(43), "n64_l1024_s43")

    def test_directory_layout(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            cfg = ExperimentConfig(results_dir=Path(directory))
            run = cfg.prepare_dirs(42)
            self.assertTrue((run / "salience").is_dir())
            self.assertTrue((run / "layer_error").is_dir())

    def test_invalid_range_is_rejected(self):
        cfg = ExperimentConfig(layer_start=5, layer_end=5)
        with self.assertRaises(ValueError):
            cfg.validate()


if __name__ == "__main__":
    unittest.main()
