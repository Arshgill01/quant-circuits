"""Render Phase 3, 4, and 5 dark-mode X-ready figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quant_circuits.plot_style import PALETTE, apply_dark_style

RESULTS_DIR = Path("results")
PLOTS_DIR = Path("plots")


def plot_phase3() -> None:
    p = RESULTS_DIR / "exp03_transcoder_circuits.json"
    if not p.exists():
        return
    apply_dark_style()
    d = json.loads(p.read_text())
    layers = [int(l) for l in d["probe_layers"]]
    pl = d["per_layer_features"]

    cfgs = [
        ("int8_pc", "INT8 (per-ch)", "#58a6ff", "-"),
        ("fp8_e4m3_pc", "FP8 E4M3", "#3fb950", "-"),
        ("fp4_e2m1_g16", "FP4 E2M1 (NVFP4)", "#bc8cff", "-"),
        ("nf4_g64", "NF4 (g64)", "#d29922", "-"),
        ("awq_int4_g128", "AWQ INT4 (g128)", "#39c5cf", "-"),
        ("int4_g128", "RTN INT4 (g128)", "#f85149", "--"),
        ("noise_matched_int4_g128", "Matched Noise", "#8b949e", ":"),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 5.5))
    for cname, label, color, ls in cfgs:
        if cname not in pl:
            continue
        jacc = [100.0 * pl[cname][str(l)]["active_jaccard"] for l in layers]
        death = [pl[cname][str(l)]["feature_death_pct"] for l in layers]
        phantom = [pl[cname][str(l)]["phantom_feature_pct"] for l in layers]
        ax1.plot(layers, jacc, marker="o", color=color, linestyle=ls, linewidth=2.0, label=label)
        ax2.plot(layers, death, marker="s", color=color, linestyle=ls, linewidth=2.0, label=label)
        ax3.plot(layers, phantom, marker="^", color=color, linestyle=ls, linewidth=2.0, label=label)

    ax1.set_title("Active Sparse Feature Survival (Jaccard %)")
    ax1.set_ylabel("Jaccard Overlap vs BF16 (%)")
    ax2.set_title("Silent Feature Deaths (% BF16 Active → 0)")
    ax2.set_ylabel("Feature Death Rate (%)")
    ax3.set_title("Phantom Features (% Newly Firing Under Quant)")
    ax3.set_ylabel("Spurious Feature Rate (%)")
    for ax in (ax1, ax2, ax3):
        ax.set_xlabel("Qwen3-4B Layer (163,840 features/layer)")
        ax.set_xticks(layers)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=7, frameon=True, fontsize=8.5)
    fig.suptitle(
        f"Phase 3: 1.15M Open Transcoder Features Under Quantization ({d['model_id']} / {d['transcoder_repo']})",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.89])
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "exp03_transcoder_features.png"
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


def plot_phase4() -> None:
    p = RESULTS_DIR / "exp04_steering_geometry.json"
    if not p.exists():
        return
    apply_dark_style()
    d = json.loads(p.read_text())
    cfgs = [c for c in d["configs"] if c["name"] != "bf16"]
    L = d["num_layers"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Heatmap: Precision x Layer cosine similarity of Refusal Direction vs BF16
    mat = np.array([c["axes"]["refusal"]["cos_by_layer"] for c in cfgs])
    im = ax1.imshow(mat, aspect="auto", cmap="viridis", vmin=max(0.4, float(mat.min()) - 0.02), vmax=1.0)
    ax1.set_yticks(np.arange(len(cfgs)))
    ax1.set_yticklabels([c["label"] for c in cfgs], fontsize=9)
    ax1.set_xlabel("Transformer Layer (0..35)")
    ax1.set_title("Refusal Direction Cosine Similarity vs BF16 (Layer × Precision)", pad=10)
    fig.colorbar(im, ax=ax1, fraction=0.03, pad=0.02, label="cos(v_quant, v_BF16)")

    # Right panel: Mean Cosine across all 4 behavioral axes
    y = np.arange(len(cfgs))
    for akey, alabel, color, marker in [
        ("refusal", "Refusal Boundary", "#f85149", "o"),
        ("sycophancy", "Sycophancy", "#bc8cff", "s"),
        ("truthfulness", "Truthfulness", "#3fb950", "^"),
        ("language_fr_en", "Language (FR/EN ctrl)", "#58a6ff", "D"),
    ]:
        vals = [c["axes"][akey]["mean_cos"] for c in cfgs]
        ax2.plot(vals, y, marker=marker, linewidth=2.0, markersize=6.5, color=color, label=alabel)
    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(cfgs))
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Layer Cosine Similarity vs BF16")
    ax2.set_title("Which Behavioral Directions Rotate Most?", pad=10)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.8)

    fig.suptitle(
        f"Phase 4: Does Quantization Rotate Safety, Truthfulness & Sycophancy Directions? ({d['model_id']})",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out = PLOTS_DIR / "exp04_steering_rotation.png"
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


def plot_phase5() -> None:
    p = RESULTS_DIR / "exp05_surgical_and_kv.json"
    if not p.exists():
        return
    apply_dark_style()
    d = json.loads(p.read_text())

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.0, 5.8))

    sdata = d["surgical_mixed_precision"]["int4_g128"]
    budgets = [0, 2, 5, 10, 15]
    base_kl = sdata["baseline_0pct"]["kl_mean_nats"]
    base_ld = sdata["baseline_0pct"]["mean_task_ld_retained_pct"]

    strats = [
        ("causal_circuit", "Causal-Circuit Top-K (Phase 2)", "#3fb950", "o", "-"),
        ("act_outlier", "Activation-Outlier Top-K (down_proj)", "#39c5cf", "s", "-"),
        ("weight_mse", "Weight-MSE Top-K", "#d29922", "^", "--"),
        ("random", "Random Modules Control (3 seeds)", "#8b949e", "x", ":"),
    ]

    # Panel 1: General WikiText-2 KL rescue
    for strat, label, color, marker, ls in strats:
        ys = [base_kl] + [sdata[strat][f"{b}pct"]["kl_mean_nats"] for b in budgets[1:]]
        ax1.plot(budgets, ys, marker=marker, color=color, linestyle=ls, linewidth=2.2, markersize=7, label=label)
    ax1.set_xticks(budgets)
    ax1.set_xticklabels([f"{b}%" for b in budgets])
    ax1.set_xlabel("% Linear Modules Kept in BF16")
    ax1.set_ylabel("WikiText-2 Mean KL [nats] (lower = better)")
    ax1.set_title("General Language KL: Outlier down_proj Wins (-33%)", pad=10)
    ax1.legend(frameon=True, fontsize=8.0, loc="lower left")

    # Panel 2: Targeted 5-Task Causal Margin rescue (Double Dissociation!)
    ax2.axhline(100.0, color=PALETTE["muted"], linestyle=":", linewidth=1.1)
    for strat, label, color, marker, ls in strats:
        ys = [base_ld] + [sdata[strat][f"{b}pct"]["mean_task_ld_retained_pct"] for b in budgets[1:]]
        ax2.plot(budgets, ys, marker=marker, color=color, linestyle=ls, linewidth=2.2, markersize=7, label=label)
    ax2.set_xticks(budgets)
    ax2.set_xticklabels([f"{b}%" for b in budgets])
    ax2.set_xlabel("% Linear Modules Kept in BF16")
    ax2.set_ylabel("Mean 5-Task Logit Diff Retained (%)")
    ax2.set_title("Targeted Circuit Margin: Causal Map Hits 99.9%", pad=10)

    # Panel 3: KV-Cache Quantization PPL@2K — 6.8x Rescue from 4 Attention-Sink Tokens (0.2% of KV!)
    kv = d["kv_cache_quantization"]
    kv_order = [
        ("bf16", "BF16 KV", "#58a6ff"),
        ("fp8_kv", "FP8 KV", "#3fb950"),
        ("int4_kivi_sink4", "INT4 KIVI\n+4 Sinks", "#39c5cf"),
        ("int4_kivi_raw", "INT4 KIVI\n(raw)", "#d29922"),
        ("int4_token_raw", "INT4 Tok\n(raw)", "#f0883e"),
        ("int2_kivi_sink4", "INT2 KIVI\n+4 Sinks", "#bc8cff"),
        ("int2_kivi_raw", "INT2 KIVI\n(raw)", "#f85149"),
    ]
    x = np.arange(len(kv_order))
    ppls = [kv[k]["ppl_2048"] for k, _, _ in kv_order]
    colors = [c for _, _, c in kv_order]
    bars = ax3.bar(x, ppls, color=colors, alpha=0.9)
    ax3.set_yscale("log")
    ax3.set_ylim(10, 220)
    for b, val in zip(bars, ppls):
        ax3.text(b.get_x() + b.get_width() / 2, val * 1.07, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["text"])
    ax3.set_xticks(x)
    ax3.set_xticklabels([lbl for _, lbl, _ in kv_order], fontsize=8.2)
    ax3.set_ylabel("WikiText-2 PPL @ 2048 Tokens (log scale)")
    ax3.set_title("KV-Cache: 4 Sink Tokens (0.2%) Cut 2-Bit PPL 6.8×", pad=10)

    fig.suptitle(
        f"Phase 5: Surgical Mixed-Precision Double Dissociation & Attention-Sink KV Rescue ({d['model_id']})",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out = PLOTS_DIR / "exp05_surgical_and_kv.png"
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    plot_phase3()
    plot_phase4()
    plot_phase5()
