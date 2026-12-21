"""Render X-ready dark-mode figures from results/day01_silent_drift.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quant_circuits.plot_style import PALETTE, apply_dark_style

RESULTS_PATH = Path("results/day01_silent_drift.json")
PLOTS_DIR = Path("plots")


def plot_hero(data: dict) -> Path:
    apply_dark_style()
    configs = [c for c in data["configs"] if c["name"] != "bf16"]

    # Order cleanly for visual storytelling
    order = [
        "fp8_e4m3_pc",
        "int8_pc",
        "fp4_e2m1_g16",
        "nf4_g64",
        "int4_g32",
        "int4_g128",
        "int4_g128_lmhead",
        "noise_matched_int4_g128",
        "int4_pc",
    ]
    by_name = {c["name"]: c for c in configs}
    ordered = [by_name[n] for n in order if n in by_name]

    labels = [c["label"] for c in ordered]
    delta_ppl = [c["wikitext2"]["delta_ppl_pct"] for c in ordered]
    top1_flip = [c["wikitext2"]["top1_flip_pct"] for c in ordered]
    hc_flip = [c["wikitext2"]["high_conf_flip_pct"] for c in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    y = np.arange(len(ordered))
    h = 0.34

    # Left Panel: Delta PPL (%) vs Top-1 Token Flip Rate (%)
    bars_ppl = ax1.barh(y + h / 2, delta_ppl, height=h, color=PALETTE["bf16"], alpha=0.9, label="Δ Perplexity (%)")
    bars_flip = ax1.barh(y - h / 2, top1_flip, height=h, color=PALETTE["int4"], alpha=0.92, label="Top-1 Token Flip Rate (%)")

    # Highlight matched-noise control row subtly
    for i, c in enumerate(ordered):
        if c["name"] == "noise_matched_int4_g128":
            ax1.axhspan(i - 0.48, i + 0.48, color=PALETTE["control"], alpha=0.14, zorder=0)
            ax2.axhspan(i - 0.48, i + 0.48, color=PALETTE["control"], alpha=0.14, zorder=0)

    max_x1 = max(max(delta_ppl), max(top1_flip), 10.0)
    ax1.set_xlim(0, max_x1 * 1.28)
    for b, val in zip(bars_ppl, delta_ppl):
        ax1.text(
            max(val, 0) + max_x1 * 0.015,
            b.get_y() + b.get_height() / 2,
            f"{val:+.2f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            color=PALETTE["bf16"],
            fontweight="bold",
        )
    for b, val, hc in zip(bars_flip, top1_flip, hc_flip):
        ax1.text(
            val + max_x1 * 0.015,
            b.get_y() + b.get_height() / 2,
            f"{val:.1f}%  (HC: {hc:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.5,
            color=PALETTE["int4"],
            fontweight="bold",
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.5, color=PALETTE["text"])
    ax1.invert_yaxis()
    ax1.set_xlabel("Percentage (%)", fontsize=10.5)
    ax1.set_title("WikiText-2: Δ Perplexity vs Silent Top-1 Token Flips", pad=12)
    ax1.legend(loc="upper right", frameon=True, fontsize=9)

    # Right Panel: Logit-Diff Retained (%) across 3 Mechanistic Task Suites
    task_styles = [
        ("factual", "Factual Recall", PALETTE["fp8"], "o"),
        ("ioi", "IOI (Copy/Name Circuit)", PALETTE["nvfp4"], "s"),
        ("arithmetic", "Arithmetic", PALETTE["int8"], "^"),
    ]
    ax2.axvline(100.0, color=PALETTE["muted"], linestyle=":", linewidth=1.2, alpha=0.8)
    for tkey, tlabel, color, marker in task_styles:
        vals = [c["tasks"][tkey]["logit_diff_retained_pct"] for c in ordered]
        ax2.plot(vals, y, marker=marker, markersize=7, linewidth=1.8, color=color, label=tlabel, alpha=0.92)

    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(ordered))
    ax2.invert_yaxis()
    all_ld = [c["tasks"][tk]["logit_diff_retained_pct"] for c in ordered for tk in ("factual", "ioi", "arithmetic")]
    ax2.set_xlim(min(min(all_ld) - 8, 55), max(max(all_ld) + 8, 138))
    ax2.set_xlabel("Logit Difference Retained vs BF16 (%)", fontsize=10.5)
    ax2.set_title("Causal Margin Erosion Across Clean Tasks", pad=12)
    ax2.legend(loc="lower right", frameon=True, fontsize=9)

    bf16_ppl = next(c["wikitext2"]["ppl"] for c in data["configs"] if c["name"] == "bf16")
    ic = data["integrity_check"]
    fig.suptitle(
        f"Day 1: What Silently Breaks Under Quantization?  ({data['model_id']})",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.015,
        (
            f"BF16 Ref PPL = {bf16_ppl:.3f} across {data['wikitext_shape'][0]*data['wikitext_shape'][1]:,} WikiText-2 tokens  |  "
            f"HC = High-Confidence tokens (P_BF16 >= 0.80)  |  "
            f"Integrity Check (restored BF16): {ic['restored_bf16_flip_pct']}% flip, KL={ic['restored_bf16_kl_nats']}  |  "
            f"GPU: {data['gpu']}"
        ),
        ha="center",
        fontsize=8.5,
        color=PALETTE["muted"],
    )
    plt.tight_layout(rect=[0, 0.045, 1, 0.93])

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PLOTS_DIR / "day01_silent_drift.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_layer_error(data: dict) -> Path:
    apply_dark_style()
    by_name = {c["name"]: c for c in data["configs"]}
    series = [
        ("fp8_e4m3_pc", "FP8 E4M3 (per-ch)", PALETTE["fp8"]),
        ("int8_pc", "INT8 (per-ch)", PALETTE["bf16"]),
        ("fp4_e2m1_g16", "FP4 E2M1 (g16 / NVFP4)", PALETTE["nvfp4"]),
        ("nf4_g64", "NF4 (g64)", PALETTE["int8"]),
        ("int4_g128", "INT4 (g128)", PALETTE["int4"]),
        ("int4_pc", "INT4 (per-ch)", "#ff7b72"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    for key, label, color in series:
        if key not in by_name:
            continue
        pl = by_name[key]["weight_error"]["per_layer_rel_rmse"]
        layers = sorted(int(k) for k in pl.keys())
        vals = [100.0 * pl[str(k)] for k in layers]
        ls = "--" if key == "int4_pc" else "-"
        ax1.plot(layers, vals, label=label, color=color, linewidth=2.0, linestyle=ls, alpha=0.92)

    ax1.set_ylim(0, 24.5)
    ax1.set_xlabel("Transformer Layer Index", fontsize=10.5)
    ax1.set_ylabel("Weight Relative RMSE (%)", fontsize=10.5)
    ax1.set_title("Per-Layer Quantization Weight Error", pad=10)
    ax1.legend(loc="upper center", frameon=True, fontsize=8.5, ncol=3)

    # Right panel: by projection type for INT4 g128 vs NF4 g64 vs FP4 E2M1 g16
    projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    x = np.arange(len(projs))
    w = 0.25
    compare = [
        ("fp4_e2m1_g16", "FP4 E2M1 (g16)", PALETTE["nvfp4"]),
        ("nf4_g64", "NF4 (g64)", PALETTE["int8"]),
        ("int4_g128", "INT4 (g128)", PALETTE["int4"]),
    ]
    for offset, (key, label, color) in zip([-w, 0.0, w], compare):
        bp = by_name[key]["weight_error"]["by_proj"]
        vals = [100.0 * bp.get(p, 0.0) for p in projs]
        ax2.bar(x + offset, vals, width=w, label=label, color=color, alpha=0.9)

    ax2.set_ylim(0, 15.0)
    ax2.set_xticks(x)
    ax2.set_xticklabels(projs, rotation=28, ha="right", fontsize=9.5)
    ax2.set_ylabel("Mean Relative RMSE (%)", fontsize=10.5)
    ax2.set_title("Which Weight Matrices Absorb the Most Error?", pad=10)
    ax2.legend(loc="upper center", frameon=True, fontsize=8.5, ncol=3)

    fig.suptitle(
        f"Day 1 Weight-Space Autopsy: Layer & Projection Error Profile ({data['model_id']})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.93])

    out_path = PLOTS_DIR / "day01_layer_error.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main() -> None:
    data = json.loads(RESULTS_PATH.read_text())
    p1 = plot_hero(data)
    p2 = plot_layer_error(data)
    print(f"Saved {p1} and {p2}")


if __name__ == "__main__":
    main()
