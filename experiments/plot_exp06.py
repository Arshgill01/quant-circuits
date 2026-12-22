"""Render Deep Dive A dark-mode X-ready figure from results/exp06_reasoning_rollouts.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quant_circuits.plot_style import PALETTE, apply_dark_style

RESULTS_PATH = Path("results/exp06_reasoning_rollouts.json")
PLOTS_DIR = Path("plots")


def main() -> None:
    apply_dark_style()
    d = json.loads(RESULTS_PATH.read_text())
    cfgs = d["configs"]
    q_cfgs = [c for c in cfgs if c["name"] != "bf16"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.0, 5.8))

    # Panel 1: GSM8K Accuracy vs Branched-Trace Rate & First Divergence Token
    labels = [c["label"] for c in cfgs]
    x = np.arange(len(cfgs))
    accs = [c["gsm8k_acc_pct"] for c in cfgs]
    branched = [c["branched_trace_pct"] for c in cfgs]

    b1 = ax1.bar(x - 0.19, accs, width=0.36, color=PALETTE["fp8"], alpha=0.9, label="GSM8K Accuracy (%)")
    b2 = ax1.bar(x + 0.19, branched, width=0.36, color=PALETTE["int4"], alpha=0.9, label="Branched <think> Trace (%)")
    for b, val in zip(b1, accs):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=8, color=PALETTE["fp8"], fontweight="bold")
    for b, val in zip(b2, branched):
        if val > 0:
            ax1.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=8, color=PALETTE["int4"], fontweight="bold")
    ax1.set_ylim(0, 114)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=24, ha="right", fontsize=8.4)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Accuracy Holds While Almost Every <think> Branches", pad=10)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.3)

    # Panel 2: First Branching Token Index (Median & IQR across 64 GSM8K problems)
    q_labels = [c["label"] for c in q_cfgs]
    qx = np.arange(len(q_cfgs))
    medians = [c["first_div_median_tok"] or 0.0 for c in q_cfgs]
    p25 = [c["first_div_p25_tok"] or 0.0 for c in q_cfgs]
    p75 = [c["first_div_p75_tok"] or 0.0 for c in q_cfgs]
    yerr_low = [max(0.0, m - lo) for m, lo in zip(medians, p25)]
    yerr_hi = [max(0.0, hi - m) for m, hi in zip(medians, p75)]

    ax2.bar(qx, medians, color=PALETTE["nvfp4"], alpha=0.88, width=0.52)
    ax2.errorbar(qx, medians, yerr=[yerr_low, yerr_hi], fmt="none", ecolor=PALETTE["text"], capsize=5, linewidth=1.6)
    for i, (m, hi) in enumerate(zip(medians, p75)):
        ax2.text(i, hi + max(p75) * 0.04, f"tok #{m:.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=PALETTE["text"])
    ax2.set_ylim(0, max(p75) * 1.24 if p75 else 100)
    ax2.set_xticks(qx)
    ax2.set_xticklabels(q_labels, rotation=24, ha="right", fontsize=8.4)
    ax2.set_ylabel("Token # of First Divergence from BF16 (Median ± IQR)")
    ax2.set_title("How Fast Does Quantized CoT Branch Away?", pad=10)

    # Panel 3: Teacher-Forced Flip Rate Along BF16's Exact Reasoning Chain (Early -> Mid -> Late -> Answer)
    phases = ["early_think", "mid_think", "late_think", "post_think"]
    phase_labels = ["Early\n<think>", "Mid\n<think>", "Late\n<think>", "Post-</think>\nAnswer"]
    px = np.arange(len(phases))
    styles = {
        "int8_pc": ("INT8", "#58a6ff", "o", "-"),
        "fp8_e4m3_pc": ("FP8 E4M3", "#3fb950", "s", "-"),
        "fp4_e2m1_g16": ("NVFP4 (g16)", "#bc8cff", "D", "-"),
        "nf4_g64": ("NF4 (g64)", "#d29922", "^", "-"),
        "awq_int4_g128": ("AWQ INT4", "#39c5cf", "P", "-"),
        "int4_g128": ("RTN INT4", "#f85149", "X", "--"),
    }
    for c in q_cfgs:
        if c["name"] not in styles:
            continue
        lbl, col, mk, ls = styles[c["name"]]
        pf = c["teacher_forced_audit"].get("phase_flip_pct", {})
        ys = [pf.get(ph, 0.0) for ph in phases]
        ax3.plot(px, ys, marker=mk, color=col, linestyle=ls, linewidth=2.1, markersize=6.5, label=lbl)
    ax3.set_xticks(px)
    ax3.set_xticklabels(phase_labels, fontsize=9)
    ax3.set_ylabel("Teacher-Forced Top-1 Flip Rate (%)")
    ax3.set_title("Where Along <think> Do Silent Flips Spike?", pad=10)
    ax3.legend(frameon=True, fontsize=8.2, ncol=2)

    fig.suptitle(
        f"Deep Dive A: Autoregressive <think> Reasoning Chains Under Quantization ({d['model_id']}, {d['num_problems']} GSM8K Problems)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "exp06_reasoning_rollouts.png"
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    main()
