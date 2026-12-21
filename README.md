# quant-circuits

**What actually breaks inside an LLM when you quantize it?**

Standard quantization evals stop at perplexity and MMLU ("INT4 only loses 0.5%"). This repo is an open, day-by-day mechanistic interpretability + systems lab log testing whether *internal circuits, sparse features, and steering/refusal geometry* survive BF16 → FP8 → INT4/NF4/NVFP4—or quietly break long before benchmarks notice.

[![Open Runner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arshgill01/quant-circuits/blob/master/notebooks/runner.ipynb)

## Series Roadmap

| Day | Experiment | Core Question |
| --- | --- | --- |
| **Day 0** | `experiments/day00_gpu_probe.py` | Hardware, HBM bandwidth, BF16/FP8 roofline & stack probe |
| **Day 1** | `day01_silent_drift.py` *(next)* | Quantization 101: benchmark accuracy vs silent next-token flip rate & KL divergence on Qwen3 |
| **Day 2** | `day02_logit_lens.py` | Residual stream & Logit Lens: where does quantization error enter, and do later layers self-correct? |
| **Day 3** | `day03_activation_patching.py` | Causal circuits (IOI / factual recall / retrieval): same heads in 4-bit, or backup heads? |
| **Day 4** | `day04_transcoders.py` | Sparse transcoder features + random-feature controls across bit-widths |
| **Day 5** | `day05_refusal_steering.py` | Safety & steering geometry: does quantization rotate refusal/honesty directions? |
| **Day 6** | `day06_surgical_mixed_precision.py` | Systems fix: keep the ~1–5% circuit-critical layers/channels in BF16 and measure recovery |
| **Day 7** | `day07_kv_cache_circuits.py` | KV-cache quantization (FP8/INT4): retrieval heads & attention sinks at long context |

## Repo Layout

```text
quant-circuits/
├── notebooks/
│   └── runner.ipynb          # 1-click Google Colab launcher for any experiment
├── experiments/
│   └── day00_gpu_probe.py    # Standalone reproducible scripts (one per day)
├── src/quant_circuits/
│   └── plot_style.py         # Shared dark-mode chart style for clean plots
├── results/                  # Compact JSON receipts committed per run
└── plots/                    # Generated figures
```

## Quick Run (Colab)

1. Open [notebooks/runner.ipynb](https://colab.research.google.com/github/Arshgill01/quant-circuits/blob/master/notebooks/runner.ipynb).
2. Choose your GPU under **Runtime → Change runtime type** (`G4` RTX PRO 6000 96GB / `H100` / `A100` / `L4`).
3. Set `EXPERIMENT` in Cell 2 and click **Run All**.
