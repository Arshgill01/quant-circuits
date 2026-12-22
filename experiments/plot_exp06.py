"""Render Deep Dive A dark-mode X-ready figures from results/exp06_reasoning_rollouts.json."""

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
    cot = d["part_6a_cot"]["configs"]
    q_cot = [c for c in cot if c["name"] != "bf16"]
    think = d["part_6b_think"]["configs"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.5, 6.0))

    # Panel 1: 100 GSM8K Step-by-Step CoT — Accuracy vs Branched-Trace %
    labels = [c["label"] for c in cot]
    x = np.arange(len(cot))
    accs = [c["acc_pct"] for c in cot]
    branched = [c["branched_trace_pct"] for c in cot]

    b1 = ax1.bar(x - 0.19, accs, width=0.36, color=PALETTE["fp8"], alpha=0.9, label="GSM8K Accuracy (%)")
    b2 = ax1.bar(x + 0.19, branched, width=0.36, color=PALETTE["int4"], alpha=0.9, label="Branched CoT Trace (%)")
    for b, val in zip(b1, accs):
        ax1.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.8, color=PALETTE["fp8"], fontweight="bold")
    for b, val in zip(b2, branched):
        if val > 0:
            ax1.text(b.get_x() + b.get_width() / 2, val + 1.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.8, color=PALETTE["int4"], fontweight="bold")
    ax1.set_ylim(0, 115)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.0)
    ax1.set_ylabel("Percentage (%)")
    n_cot = d["part_6a_cot"]["num_problems"]
    n_think = d["part_6b_think"]["num_problems"]
    ax1.set_title(f"{n_cot} GSM8K Rollouts: Accuracy Holds as Traces Branch", pad=10)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.2)

    # Panel 2: Median First Branching Token Index (IQR error bars)
    q_labels = [c["label"] for c in q_cot]
    qx = np.arange(len(q_cot))
    meds = [c["first_div_median_tok"] or 0.0 for c in q_cot]
    p25 = [c["first_div_p25_tok"] or 0.0 for c in q_cot]
    p75 = [c["first_div_p75_tok"] or 0.0 for c in q_cot]
    ax2.bar(qx, meds, color=PALETTE["nvfp4"], alpha=0.88, width=0.55)
    ax2.errorbar(
        qx,
        meds,
        yerr=[[max(0.0, m - lo) for m, lo in zip(meds, p25)], [max(0.0, hi - m) for m, hi in zip(meds, p75)]],
        fmt="none",
        ecolor=PALETTE["text"],
        capsize=4,
        linewidth=1.5,
    )
    ymax2 = max(p75) if p75 else 100
    for i, (m, hi) in enumerate(zip(meds, p75)):
        ax2.text(i, hi + ymax2 * 0.035, f"#{m:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=PALETTE["text"])
    ax2.set_ylim(0, ymax2 * 1.24)
    ax2.set_xticks(qx)
    ax2.set_xticklabels(q_labels, rotation=28, ha="right", fontsize=8.0)
    ax2.set_ylabel("Token # of First Divergence from BF16 (Median ± IQR)")
    ax2.set_title("How Quickly Does Greedy CoT Branch Away?", pad=10)

    # Panel 3: Teacher-Forced Flip Rate across 4 Quartiles of BF16 CoT + </think> Gate callout
    qs = ["q1", "q2", "q3", "q4"]
    qlbl = ["Q1\n(Setup)", "Q2\n(Mid Math)", "Q3\n(Late Math)", "Q4\n(Final Box)"]
    px = np.arange(4)
    styles = {
        "int8_pc": ("INT8", "#58a6ff", "o", "-"),
        "fp8_e4m3_pc": ("FP8 E4M3", "#3fb950", "s", "-"),
        "fp4_e2m1_g16": ("NVFP4 (g16)", "#bc8cff", "D", "-"),
        "nf4_g64": ("NF4 (g64)", "#d29922", "^", "-"),
        "awq_int4_g128": ("AWQ INT4", "#39c5cf", "P", "-"),
        "int4_g128": ("RTN INT4", "#f85149", "X", "--"),
        "int4_pc": ("INT4 per-ch", "#ff7b72", "v", ":"),
    }
    for c in q_cot:
        if c["name"] not in styles:
            continue
        lbl, col, mk, ls = styles[c["name"]]
        qf = c["teacher_forced"]["quartile_flip_pct"]
        ax3.plot(px, [qf[q] for q in qs], marker=mk, color=col, linestyle=ls, linewidth=2.1, markersize=6.5, label=lbl)
    ax3.set_xticks(px)
    ax3.set_xticklabels(qlbl, fontsize=8.8)
    ax3.set_ylabel("Teacher-Forced Top-1 Flip Rate (%)")
    ax3.set_title("Where Along the Reasoning Chain Do Flips Spike?", pad=10)
    ax3.legend(frameon=True, fontsize=8.0, ncol=2, loc="upper right")

    bf16_acc = cot[0]["acc_pct"]
    t_bf16 = think[0]
    t_int4 = think[-1]
    fig.suptitle(
        f"Deep Dive A: Autoregressive GSM8K CoT Branching & Self-Recovery ({d['model_id']}, {n_cot * len(cot)} Clean Rollouts + {n_think * len(think)} <think> Rollouts)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.012,
        (
            f"Part 6A BF16 Ref: {bf16_acc:.1f}% Acc ({cot[0]['mean_total_tokens']:.0f} tok, {cot[0]['truncated_pct']:.0f}% trunc)  |  "
            f"Part 6B Full <think> @2048: BF16 </think> gate margin = {t_bf16['end_think_gate']['end_think_margin']:+.2f} vs "
            f"INT4 = {t_int4['end_think_gate']['end_think_margin']:+.2f} (Unterm: {t_bf16['unterminated_think_pct']:.0f}% → {t_int4['unterminated_think_pct']:.0f}%)"
        ),
        ha="center",
        fontsize=8.5,
        color=PALETTE["muted"],
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "exp06_reasoning_rollouts.png"
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)

    # --- Figure 2: Part 6B Full <think> Token Tax & </think> Gate Integrity Check ---
    fig2, (bx1, bx2, bx3) = plt.subplots(1, 3, figsize=(18.5, 5.6))
    t_labels = [c["label"] for c in think]
    tx = np.arange(len(think))
    cot_map = {c["name"]: c for c in cot}

    # Panel 1: <think> Token Tax (%) vs Clean CoT Length Delta (%)
    think_delta = [c["delta_think_pct"] for c in think]
    cot_delta = [cot_map[c["name"]]["delta_tokens_pct"] for c in think]
    bars_t = bx1.bar(tx - 0.19, think_delta, width=0.36, color=PALETTE["int4"], alpha=0.92, label="Full <think> Mode (Δ Think Tokens %)")
    bars_c = bx1.bar(tx + 0.19, cot_delta, width=0.36, color="#39c5cf", alpha=0.9, label="Clean CoT Mode (Δ Total Tokens %)")
    bx1.axhline(0, color=PALETTE["muted"], linewidth=0.9, linestyle="--")
    for b, val in zip(bars_t, think_delta):
        if abs(val) > 0.05:
            bx1.text(b.get_x() + b.get_width() / 2, val + (1.4 if val >= 0 else -3.0), f"{val:+.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=PALETTE["int4"])
    for b, val in zip(bars_c, cot_delta):
        if abs(val) > 0.05:
            bx1.text(b.get_x() + b.get_width() / 2, val + (1.4 if val >= 0 else -3.5), f"{val:+.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#39c5cf")
    bx1.set_ylim(-10, max(think_delta) + 12)
    bx1.set_xticks(tx)
    bx1.set_xticklabels(t_labels, rotation=24, ha="right", fontsize=8.4)
    bx1.set_ylabel("Token Length Change vs BF16 (%)")
    bx1.set_title("The Hidden <think> Token Tax (+26% to +40%)", pad=10)
    bx1.legend(loc="upper left", frameon=True, fontsize=8.2)

    # Panel 2: <think> Accuracy vs Unterminated Thinking Loop %
    t_accs = [c["acc_pct"] for c in think]
    unterm = [c["unterminated_think_pct"] for c in think]
    b_acc = bx2.bar(tx - 0.19, t_accs, width=0.36, color=PALETTE["fp8"], alpha=0.9, label="GSM8K Accuracy (%)")
    b_unt = bx2.bar(tx + 0.19, unterm, width=0.36, color="#d29922", alpha=0.92, label="Unterminated <think> @2048 (%)")
    for b, val in zip(b_acc, t_accs):
        bx2.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["fp8"])
    for b, val in zip(b_unt, unterm):
        bx2.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#d29922")
    bx2.set_ylim(0, 122)
    bx2.set_xticks(tx)
    bx2.set_xticklabels(t_labels, rotation=24, ha="right", fontsize=8.4)
    bx2.set_ylabel("Percentage (%)")
    bx2.set_title("AWQ Cuts Loops; RTN/NVFP4 Nearly Double Them", pad=10)
    bx2.legend(loc="upper right", frameon=True, fontsize=8.0)

    # Panel 3: </think> Stop-Gate Logit Margin (Falsified Hypothesis Integrity Check)
    margins = [c["end_think_gate"]["end_think_margin"] for c in think]
    top1s = [c["end_think_gate"]["end_think_top1_pct"] for c in think]
    b_mrg = bx3.bar(tx, margins, width=0.52, color=PALETTE["nvfp4"], alpha=0.88)
    for b, m, t1 in zip(b_mrg, margins, top1s):
        bx3.text(b.get_x() + b.get_width() / 2, m + 0.35, f"+{m:.2f}\n({t1:.0f}% top-1)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["text"])
    bx3.set_ylim(0, max(margins) * 1.28)
    bx3.set_xticks(tx)
    bx3.set_xticklabels(t_labels, rotation=24, ha="right", fontsize=8.4)
    bx3.set_ylabel("</think> Logit Margin at BF16 Stop Step")
    bx3.set_title("Integrity Check: </think> Gate Is 100% Intact!", pad=10)

    fig2.suptitle(
        f"Deep Dive A (Part 6B): Quantization's Hidden <think> Token Tax & Falsified Stop-Gate Hypothesis ({d['model_id']}, {n_think} GSM8K × 5 Precisions @2048)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    fig2.text(
        0.5,
        0.012,
        (
            f"Mean <think> tokens: BF16 {t_bf16['mean_think_tokens']:.0f} → FP8 {think[1]['mean_think_tokens']:.0f} (+7.6%) → AWQ {think[3]['mean_think_tokens']:.0f} (+9.6%) "
            f"→ NVFP4 {think[2]['mean_think_tokens']:.0f} (+25.9%) → RTN INT4 {t_int4['mean_think_tokens']:.0f} (+40.1%)  |  "
            f"Cause: early branching (med tok #4–10) triggers self-doubt loops, NOT a broken </think> token gate"
        ),
        ha="center",
        fontsize=8.3,
        color=PALETTE["muted"],
    )
    plt.tight_layout(rect=[0, 0.045, 1, 0.93])
    out2 = PLOTS_DIR / "exp06b_think_tax.png"
    fig2.savefig(out2)
    plt.close(fig2)
    print("Saved", out2)


if __name__ == "__main__":
    main()
