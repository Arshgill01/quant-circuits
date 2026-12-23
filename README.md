# quant-circuits

**What actually breaks inside an LLM when you quantize it?**

Standard quantization evaluations stop at perplexity and headline benchmarks (*"4-bit only loses 0.5%!"*). This repository is an open, reproducible mechanistic interpretability + systems autopsy of **`BF16 → INT8 / FP8 → NVFP4 (FP4 E2M1 g16) / NF4 / AWQ INT4 / RTN INT4`** across **6 open models and 3 frontier architectures** (`Qwen3-0.6B / 1.7B / 4B / 8B`, `Llama-3.1-8B-Instruct`, and `Gemma-3-4B-IT`).

Every claim below is backed by committed JSON receipts (`results/`), reproducible standalone scripts (`experiments/`), random-feature/random-head/noise-matched controls, and explicit falsified-hypothesis integrity checks.

[![Open Runner in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arshgill01/quant-circuits/blob/master/notebooks/runner.ipynb)

---

## Key Empirical Findings (Verified Across 3 Frontier Architectures)

![Cross-Architecture Universality Audit](plots/exp08_cross_arch_universality.png)

### 1. The Perplexity Illusion & Universal Precision Hierarchy (`exp01`, `exp08`)
- **PPL hides silent drift:** On `Qwen3-4B`, Blackwell-style **NVFP4 (`FP4 E2M1 g16`) *improves* WikiText-2 PPL by `-1.71%`** (`21.46 → 21.09`), while silently flipping **`13.52%`** of argmax tokens and cutting single-digit Arithmetic logit margin by **`-24.1%`**. The same PPL illusion reproduces on `Gemma-3-4B` (`32.77 → 32.48` PPL while flipping **`15.59%`** of tokens).
- **`INT8` beats `FP8 E4M3` by `2.1×–3.0×` on KL everywhere** (`0.0046 vs 0.0098` on `Qwen3-4B`, `0.0020 vs 0.0045` on `Llama-3.1-8B`, `0.0057 vs 0.0171` on `Gemma-3-4B`) — a 7-bit uniform mantissa beats FP8's 3-bit mantissa on channel-scaled weights.
- **Real train-calibrated `AWQ INT4` cuts `RTN INT4` KL by `45%–47%` across all 3 families** (`-47.2%` Qwen3, `-44.8%` Llama-3.1, `-46.1%` Gemma-3) and nearly matches 5-bit NVFP4 (`0.0833 vs 0.0788` at `Qwen3-8B`).
- **Control check:** Matched-RMSE i.i.d. Gaussian noise hurts *more* than `RTN INT4` at every scale (`KL 0.333 vs 0.259` on 4B; `0.886 vs 0.432` on 0.6B) because quantization error is strictly bounded (`±Δ/2`).

### 2. The Mid-Network Boomerang & The 5.6% Final-Brake Trick (`exp01`, `exp07a`, `exp08`)
![Causal Boomerang Dissection](plots/exp07a_boomerang_causal.png)
- **Universal self-healing (`1.7×–1.8×`):** Residual drift compounds through the network, then later layers actively repair Logit-Lens KL before the final output across all 3 architectures.
- **Causal injection proof:** Quantizing *only* `Early L0–11` or `Mid L12–21` on `Qwen3-4B` spikes KL (`0.309` / `0.197`), which downstream BF16 layers **erase by 77% (`4.3×` healing)**.
- **5.6% BF16 brake rescue:** Keeping *only* the final 2 layers (`L34–35`, 5.6% of model) in BF16 cuts WikiText KL **`-15%`** (nearly 2× more effective per layer than 2 random layers `-9%`) and **beats keeping all 12 late layers (`L22–33`, 33.3%)** on final logit-lens KL (`0.199 vs 0.207`).
- **Architectural fingerprint:** Non-QK-Norm (`Llama-3.1-8B`) peaks early (`d = 0.35`, Layer 11) and heals gradually across the final 65% of depth; both **QK-Norm** families (`Qwen3-4B`, `Gemma-3-4B`) peak late (`d = 0.88–0.91`) and slam on a sharp final-layer brake.

### 3. Circuits Scramble, Mega-Heads Survive, Features Collapse at L18 (`exp02`, `exp03`)
- **1,152-head causal patching (`Qwen3-4B`):** Backbone mega-heads (`L23H6`, `L24H28`, `L23H26`, `L24H26`) survive 4-bit (`r > 0.92`), while supporting circuits scramble (`Top-20 Jaccard → 0.60`, `Spearman ρ → 0.37`) and backup heads jump `+31%` to `+120%`. Transplanting BF16 activations of **only 20 heads (1.7%)** rescues **84%–90%** of lost causal margin vs 5-seed random-head controls.
- **1.15M open-weight transcoder features (`mwhanna/qwen3-4b-transcoders`):** Feature survival hits a sharp V-shaped nadir at **Layer 18** (`RTN INT4`: `30.5%` dead, `27.8%` phantom, `Jaccard 0.550`; `NVFP4`: `20.3%` dead, `21.4%` phantom, `0.656`), rebounding into L35. Causal ablation of top-16 L18 arithmetic features (`0.01%` of features) drops margin `+10.9%` in BF16 vs `+0.1%` random, cut in half (`+5.6%`) under 4-bit.

### 4. Truthfulness Breaks First — Driven by Early Layers (`exp04`, `exp07a`, `exp08`)
- Across **all 3 architectures**, **Truthfulness** is the #1 most fragile behavioral direction under quantization (before Refusal, Sycophancy, and Language): `54.1°` peak rotation on `Qwen3-4B`, `38.8°` on `Llama-3.1-8B`, and `67.5°` on `Gemma-3-4B` (`-0.40` sign flip under NVFP4).
- **Causal origin:** Keeping `Mid L12–21` in BF16 barely moves Truthfulness (`0.636 → 0.682`), whereas keeping **`Early L0–11`** in BF16 jumps it to **`0.861`** (`Early` alone causes `47.0°` rotation).
- **Steering transfer breaks on NF4:** Cross-precision BF16→quant refusal steering flips sign under `NF4` (`+3.00 → -0.95`).

### 5. CoT Self-Healing Attractor & The Hidden `+40%` `<think>` Token Tax (`exp06`)
![CoT Branching & Self-Recovery](plots/exp06_reasoning_rollouts.png)
![Hidden <think> Token Tax](plots/exp06b_think_tax.png)
- **900 clean GSM8K CoT rollouts (`BF16 = 96.0%`, `0%` trunc):** `INT8`/`FP8` branch `72%–91%` of greedy chains (median tok `#45–52`) yet recover `98.5%–98.8%`; 4-bit (`NVFP4`/`NF4`/`AWQ`/`RTN g128`) branches **100%** by tokens **`#6–15`** yet self-recovers **`93.8%–97.9%`**. Teacher-forced flip rates drop **>2× from Q1 (setup) to Q3 (late math)** — early stylistic ties force a paraphrase branch while downstream arithmetic pulls the trajectory back to the right answer.
- **120 full `<think>` @ 2048 rollouts:** Clean CoT adds ~0% length, *but* `<think>` mode bloats thinking tokens **`+25.9%` (`NVFP4`)** and **`+40.1%` (`RTN INT4`)** and nearly doubles unterminated 2K loops (`16.7% → 29.2%`). **`AWQ` cuts the tax back to `+9.6%`** and halves loops to `8.3%` (`91.7%` acc, 0 regressions).
- **Falsified hypothesis:** At BF16's exact stop position, the `</think>` stop-gate logit margin is **100% intact (`+10.3` to `+12.3`, 100% top-1)** across all precisions. The `+40%` tax comes from early-branching self-doubt loops, *not* a broken stop token.

### 6. The AWQ Calibration-Domain Trap & 4-Token Attention-Sink KV Rescue (`exp05`, `exp07b`, `exp08`)
![AWQ Calibration-Domain Trap](plots/exp07b_awq_calib_trap.png)
- **Calibration mismatch:** Prose (`WikiText`) and Python `Code` outlier-channel scales have only **`0.904` cosine similarity**. Default WikiText AWQ is the *worst* AWQ corpus on Code (`-11%` vs RTN); **GSM8K-math AWQ beats WikiText AWQ on Prose (`-29%`), Math (`-42%`), AND Code (`-28%`)**; **Code-only AWQ drops Truthfulness below uncalibrated RTN (`0.695 vs 0.703`)**. A free **25/25/25/25 Mixed** calibration aligns `0.968–0.988` across every domain.
- **Double dissociation (`exp05`):** Keeping top 15% circuit modules in BF16 hits `99.9%` task margin *but degrades WikiText KL worse than random*; keeping top 15% `act_outlier` modules (all top-5 are `mlp.down_proj`) cuts WikiText KL **`-33%` to `-46%`**.
- **4-token KV attention-sink rescue:** Keeping **only the first 4 tokens (0.2% of 2K context)** in BF16 cuts 2-bit KIVI KV `PPL@2K` by **`6.8×` on `Qwen3-4B` (`132.3 → 19.4`)**, **`3.2×` on `Gemma-3-4B` (`77.6 → 24.6`; 4-bit KIVI `49.1 → 16.1`)**, and **`1.6×` on `Llama-3.1-8B` (`20.6 → 12.9`)** — while raw 2-bit KV on Qwen3 still scores `100%` on NIAH even at `PPL = 132`.

---

## Experiment & Receipt Index

| Phase | Script | Receipt JSON | Plot(s) |
| :--- | :--- | :--- | :--- |
| **Day 0** | [day00_gpu_probe.py](experiments/day00_gpu_probe.py) | [a100](results/day00_gpu_probe_a100.json), [t4](results/day00_gpu_probe_t4.json) | — |
| **Day 1** | [day01_silent_drift.py](experiments/day01_silent_drift.py) | [day01_silent_drift.json](results/day01_silent_drift.json) | [silent_drift](plots/day01_silent_drift.png), [layer_error](plots/day01_layer_error.png) |
| **Exp 01** | [exp01_scale_and_residual_lens.py](experiments/exp01_scale_and_residual_lens.py) | [0.6b](results/exp01_scale_0.6b.json), [1.7b](results/exp01_scale_1.7b.json), [4b](results/exp01_scale_4b.json), [8b](results/exp01_scale_8b.json) | [scaling_laws](plots/exp01_scaling_laws.png), [lens_4b](plots/exp01_residual_lens_4b.png), [lens_8b](plots/exp01_residual_lens_8b.png) |
| **Exp 02** | [exp02_causal_circuits.py](experiments/exp02_causal_circuits.py) | [exp02_causal_circuits_4b.json](results/exp02_causal_circuits_4b.json) | [head_heatmaps](plots/exp02_head_heatmaps_4b.png), [faithfulness](plots/exp02_circuit_faithfulness_4b.png) |
| **Exp 03** | [exp03_transcoder_circuits.py](experiments/exp03_transcoder_circuits.py) | [exp03_transcoder_circuits.json](results/exp03_transcoder_circuits.json) | [transcoder_features](plots/exp03_transcoder_features.png) |
| **Exp 04** | [exp04_steering_geometry.py](experiments/exp04_steering_geometry.py) | [exp04_steering_geometry.json](results/exp04_steering_geometry.json) | [steering_rotation](plots/exp04_steering_rotation.png) |
| **Exp 05** | [exp05_surgical_and_kv.py](experiments/exp05_surgical_and_kv.py) | [exp05_surgical_and_kv.json](results/exp05_surgical_and_kv.json) | [surgical_and_kv](plots/exp05_surgical_and_kv.png) |
| **Exp 06** | [exp06_reasoning_rollouts.py](experiments/exp06_reasoning_rollouts.py) | [exp06_reasoning_rollouts.json](results/exp06_reasoning_rollouts.json) | [reasoning_rollouts](plots/exp06_reasoning_rollouts.png), [think_tax](plots/exp06b_think_tax.png) |
| **Exp 07** | [exp07_boomerang_and_calib.py](experiments/exp07_boomerang_and_calib.py) | [exp07_boomerang_and_calib.json](results/exp07_boomerang_and_calib.json) | [boomerang_causal](plots/exp07a_boomerang_causal.png), [awq_calib_trap](plots/exp07b_awq_calib_trap.png) |
| **Exp 08** | [exp08_cross_arch_universality.py](experiments/exp08_cross_arch_universality.py) | [exp08_cross_arch_universality.json](results/exp08_cross_arch_universality.json) | [cross_arch_universality](plots/exp08_cross_arch_universality.png) |

---

## Reproducing Any Experiment

All runs were executed on a single `NVIDIA A100-SXM4-80GB` (PyTorch `2.14+cu130`, `transformers 5.24`, `datasets 5.0`) using strictly leak-free splits (`Salesforce/wikitext` `train` for AWQ calibration, `test` for evaluation; `openai/gsm8k` `train` vs `test`).

```bash
git clone https://github.com/Arshgill01/quant-circuits.git
cd quant-circuits
pip install torch transformers datasets matplotlib numpy huggingface_hub

# Run any experiment (example: Deep Dive C across Qwen3-4B, Llama-3.1-8B, Gemma-3-4B)
PYTHONPATH=src HF_HUB_DISABLE_IMPLICIT_TOKEN=1 python3 experiments/exp08_cross_arch_universality.py

# Re-render dark-mode figures from committed JSON receipts (CPU-only, <5s)
PYTHONPATH=src python3 experiments/plot_exp08.py
```

Or launch directly on Google Colab via [notebooks/runner.ipynb](https://colab.research.google.com/github/Arshgill01/quant-circuits/blob/master/notebooks/runner.ipynb).
