# Qwen3-1.7B Significance Distribution Analysis

Independent experiment for weight-salience concentration and layerwise RTN error analysis.

## Quick start (Kaggle / T4)

```bash
pip install -r requirements.txt
python main.py env
python main.py salience --num-samples 32 --seq-len 512
python main.py plot
```

Results are written to `results/`. The salience pass processes one Transformer block at a time and releases its Hessians before moving to the next block.

