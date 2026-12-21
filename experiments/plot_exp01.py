"""Render Phase 1 X-ready dark-mode figures:
1. plots/exp01_scaling_laws.png — 0.6B -> 1.7B -> 4B -> 8B scaling curves across formats + real AWQ
2. plots/exp01_residual_lens.png — 36-layer Residual Stream Drift & Logit Lens trajectories on 4B & 8B
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quant_circuits.plot_style import PALETTE, apply_dark_style

RESULTS_DIR = Path("results")
PLOTS_DIR = Path("plots")


def plot_scaling_laws() -> Path:
    apply_dark_style()
    tags = [("0.6b", 0.6), ("1.7b", 1.7), ("4b", 4.0), ("8b", 8.0)]
    loaded = []
    for tag, params_b in tags:
        p = RESULTS_DIR / f"exp01_scale_{tag}.json"
        if p.exists():
            loaded.append((tag, params_b, json.loads(p.read_text())))

    x_vals = [p for _, p, _ in loaded]
    x_labels = [t.upper() for t, _, _ in loaded]

    methods = [
        ("int8_pc", "INT8 (per-ch)", "#58a6ff", "o", "-"),
        ("fp8_e4m3_pc", "FP8 E4M3 (per-ch)", "#3fb950", "s", "-"),
        ("fp4_e2m1_g16", "FP4 E2M1 (g16 / NVFP4)", "#bc8cff", "D", "-"),
        ("nf4_g64", "NF4 (g64)", "#d29922", "^", "-"),
        ("awq_int4_g128", "AWQ INT4 (asym g128)", "#39c5cf", "P", "-"),
        ("int4_asym_g128", "RTN INT4 (asym g128)", "#f0883e", "v", "--"),
        ("int4_g128", "RTN INT4 (sym g128)", "#f85149", "X", "--"),
        ("noise_matched_int4_g128", "Noise (=INT4 g128 MSE)", "#8b949e", "*", ":"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
    ax_ppl, ax_flip, ax_kl, ax_task = axes.flat

    def get_series(mname: str, getter):
        ys = []
        for _, _, d in loaded:
            by_name = {c["name"]: c for c in d["configs"]}
            ys.append(getter(by_name[mname]))
        return ys

    for mname, label, color, marker, ls in methods:
        ys_ppl = get_series(mname, lambda c: c["wikitext2"]["delta_ppl_pct"])
        ys_flip = get_series(mname, lambda c: c["wikitext2"]["top1_flip_pct"])
        ys_kl = get_series(mname, lambda c: c["wikitext2"]["kl_mean_nats"])
        ys_ld = get_series(
            mname,
            lambda c: np.mean(
                [c["tasks"][k]["logit_diff_retained_pct"] for k in ("factual", "ioi", "arithmetic", "multihop", "code_copy")]
            ),
        )
        kw = dict(color=color, marker=marker, linestyle=ls, linewidth=2.1, markersize=6.5, label=label, alpha=0.92)
        ax_ppl.plot(x_vals, ys_ppl, **kw)
        ax_flip.plot(x_vals, ys_flip, **kw)
        ax_kl.plot(x_vals, ys_kl, **kw)
        ax_task.plot(x_vals, ys_ld, **kw)

    from matplotlib.ticker import NullFormatter
    for ax in axes.flat:
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticks(x_vals)
        ax.set_xticklabels(x_labels, fontsize=10)
        ax.set_xlabel("Model Scale (Qwen3 Parameters)", fontsize=10)

    ax_ppl.set_ylabel("Δ Perplexity vs BF16 (%)")
    ax_ppl.set_title("Benchmark Perplexity Inflation Across Scale", pad=10)

    ax_flip.set_ylabel("Top-1 Next-Token Flip Rate (%)")
    ax_flip.set_title("Silent Argmax Token Flips (24,576 WikiText-2 Tokens)", pad=10)

    ax_kl.set_ylabel("Mean KL(P_BF16 || P_quant) [nats]")
    ax_kl.set_title("Distributional Drift Across Scale", pad=10)

    ax_task.axhline(100.0, color=PALETTE["muted"], linestyle=":", linewidth=1.1)
    ax_task.set_ylabel("Mean Logit-Diff Retained vs BF16 (%)")
    ax_task.set_title("Causal Margin Retention (Mean of 5 Cognitive Tasks)", pad=10)

    handles, labels = ax_ppl.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, frameon=True, fontsize=9.2)
    fig.suptitle(
        "Phase 1A: Quantization Scaling Laws — RTN vs Real AWQ vs NVFP4 vs NF4 (Qwen3 0.6B → 8B)",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.89])

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "exp01_scaling_laws.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_residual_lens(tag: str = "8b") -> Path:
    apply_dark_style()
    p = RESULTS_DIR / f"exp01_scale_{tag}.json"
    data = json.loads(p.read_text())
    by_name = {c["name"]: c for c in data["configs"]}
    L = data["num_layers"]
    layers = np.arange(L)

    configs_plot = [
        ("bf16", "BF16 (ref)", "#e6edf3", "-"),
        ("fp8_e4m3_pc", "FP8 E4M3", "#3fb950", "-"),
        ("fp4_e2m1_g16", "FP4 E2M1 (NVFP4)", "#bc8cff", "-"),
        ("nf4_g64", "NF4 (g64)", "#d29922", "-"),
        ("awq_int4_g128", "AWQ INT4 (g128)", "#39c5cf", "-"),
        ("int4_g128", "RTN INT4 (g128)", "#f85149", "--"),
        ("noise_matched_int4_g128", "Matched Noise", "#8b949e", ":"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.6))

    # Row 0: Residual stream cosine similarity, Relative L2 drift, Logit Lens KL (averaged across 5 tasks)
    tasks = ["factual", "ioi", "arithmetic", "multihop", "code_copy"]
    ax_cos, ax_l2, ax_kl = axes[0]

    for cname, label, color, ls in configs_plot:
        if cname == "bf16" or cname not in by_name or "residual_lens" not in by_name[cname]:
            continue
        rl = by_name[cname]["residual_lens"]
        cos_mean = np.mean([rl[t]["res_cos_vs_bf16"] for t in tasks], axis=0)
        l2_mean = 100.0 * np.mean([rl[t]["res_rel_l2_vs_bf16"] for t in tasks], axis=0)
        kl_mean = np.mean([rl[t]["logit_lens_kl_vs_bf16"] for t in tasks], axis=0)

        ax_cos.plot(layers, cos_mean, label=label, color=color, linestyle=ls, linewidth=2.0)
        ax_l2.plot(layers, l2_mean, label=label, color=color, linestyle=ls, linewidth=2.0)
        ax_kl.plot(layers, kl_mean, label=label, color=color, linestyle=ls, linewidth=2.0)

    ax_cos.set_title("Residual Stream Cosine Sim vs BF16")
    ax_cos.set_ylabel("Cosine Similarity")
    ax_cos.set_xlabel("Layer")

    ax_l2.set_title("Residual Stream Relative L2 Drift (%)")
    ax_l2.set_ylabel("||h_q - h_bf16|| / ||h_bf16|| (%)")
    ax_l2.set_xlabel("Layer")

    ax_kl.set_title("Logit Lens KL(P_BF16 || P_quant) by Layer")
    ax_kl.set_ylabel("KL Divergence (nats)")
    ax_kl.set_xlabel("Layer")

    # Row 1: Logit Lens logit_diff trajectories on 3 contrasting tasks: IOI, Arithmetic, Multi-Hop
    for ax, (tkey, ttitle) in zip(
        axes[1],
        [
            ("ioi", "Logit Lens: IOI (Name-Mover Circuit)"),
            ("arithmetic", "Logit Lens: Arithmetic Circuit"),
            ("multihop", "Logit Lens: Two-Hop Reasoning"),
        ],
    ):
        for cname, label, color, ls in configs_plot:
            if cname not in by_name or "residual_lens" not in by_name[cname]:
                continue
            vals = by_name[cname]["residual_lens"][tkey]["logit_lens_ld"]
            lw = 2.6 if cname == "bf16" else 1.8
            ax.plot(layers, vals, label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.92)
        ax.axhline(0.0, color=PALETTE["muted"], linestyle=":", linewidth=1.0)
        ax.set_title(ttitle)
        ax.set_xlabel("Layer")
        ax.set_ylabel("Logit Diff (Correct - Distractor)")

    handles, labels = axes[1][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=7, frameon=True, fontsize=8.8)
    fig.suptitle(
        f"Phase 1B: Inside the Residual Stream — Where Quantization Error Enters & Compounds ({data['model_id']})",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.90])

    out = PLOTS_DIR / f"exp01_residual_lens_{tag}.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    p1 = plot_scaling_laws()
    print("Saved", p1)
    for tag in ("4b", "8b"):
        if (RESULTS_DIR / f"exp01_scale_{tag}.json").exists():
            p = plot_residual_lens(tag)
            print("Saved", p)


if __name__ == "__main__":
    main()
