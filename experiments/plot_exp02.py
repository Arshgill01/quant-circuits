"""Render Phase 2 dark-mode figures from results/exp02_causal_circuits_<tag>.json:
1. plots/exp02_head_heatmaps_<tag>.png — 36x32 Head Causal Importance maps: BF16 vs NVFP4 vs AWQ vs RTN INT4
2. plots/exp02_circuit_faithfulness_<tag>.png — Head Correlation, Top-20 Overlap, Knockout vs Random Control, and Cross-Precision Transplant!
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quant_circuits.plot_style import PALETTE, apply_dark_style

RESULTS_DIR = Path("results")
PLOTS_DIR = Path("plots")


def render_for_tag(tag: str) -> None:
    path = RESULTS_DIR / f"exp02_causal_circuits_{tag}.json"
    if not path.exists():
        print(f"Missing {path}")
        return
    data = json.loads(path.read_text())
    by_name = {c["name"]: c for c in data["configs"]}
    apply_dark_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 2D (Layer x Head) Heatmaps for IOI across 4 configs + Difference map (INT4 - BF16)
    show_cfgs = [
        ("bf16", "BF16 Reference Circuit"),
        ("fp4_e2m1_g16", "FP4 E2M1 (NVFP4 g16)"),
        ("awq_int4_g128", "AWQ INT4 (g128)"),
        ("int4_g128", "RTN INT4 (g128)"),
    ]
    fig, axes = plt.subplots(1, 5, figsize=(19.0, 5.2))
    bf16_grid = np.array(by_name["bf16"]["tasks"]["ioi"]["head_effects_grid"])
    vmax = max(0.15, float(np.percentile(np.abs(bf16_grid), 99.5)))

    for ax, (cname, title) in zip(axes[:4], show_cfgs):
        grid = np.array(by_name[cname]["tasks"]["ioi"]["head_effects_grid"])
        im = ax.imshow(grid, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        r_val = by_name[cname]["tasks"]["ioi"]["head_pearson_vs_bf16"]
        j_val = by_name[cname]["tasks"]["ioi"]["top20_jaccard_vs_bf16"]
        ax.set_title(f"{title}\nr={r_val:.3f} | Top20 Jacc={j_val:.2f}", fontsize=10, pad=8)
        ax.set_xlabel("Head Index (0..31)", fontsize=9)
        if ax is axes[0]:
            ax.set_ylabel("Layer Index (0..35)", fontsize=9.5)

    # Panel 5: Shift map (INT4 - BF16) showing dying heads (blue) & backup heads (red)
    int4_grid = np.array(by_name["int4_g128"]["tasks"]["ioi"]["head_effects_grid"])
    diff = int4_grid - bf16_grid
    dmax = max(0.08, float(np.percentile(np.abs(diff), 99.5)))
    im_diff = axes[4].imshow(diff, aspect="auto", cmap="PiYG", vmin=-dmax, vmax=dmax, origin="lower")
    axes[4].set_title("Circuit Shift (INT4 - BF16)\nGreen = Backup Head Gain", fontsize=10, pad=8)
    axes[4].set_xlabel("Head Index (0..31)", fontsize=9)

    fig.colorbar(im, ax=axes[:4].tolist(), fraction=0.015, pad=0.015, label="Normalized Causal Effect")
    fig.colorbar(im_diff, ax=axes[4], fraction=0.046, pad=0.04, label="Δ Causal Effect")
    fig.suptitle(
        f"Phase 2: Exhaustive {data['num_layers']*data['num_heads']:,}-Head Activation Patching on IOI ({data['model_id']})",
        fontsize=14.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0.01, 0.98, 0.93])
    out1 = PLOTS_DIR / f"exp02_head_heatmaps_{tag}.png"
    fig.savefig(out1)
    plt.close(fig)

    # 2. Summary Panel: Head Correlation vs BF16, Knockout Drop vs Random Control, Cross-Precision Transplant
    order = ["fp8_e4m3_pc", "fp4_e2m1_g16", "nf4_g64", "awq_int4_g128", "int4_g128"]
    labels = [by_name[k]["label"] for k in order]
    x = np.arange(len(order))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17.5, 5.6))

    for tkey, tlabel, color, marker in [
        ("ioi", "IOI", "#bc8cff", "o"),
        ("code_copy", "Code Copy", "#39c5cf", "s"),
        ("factual", "Factual", "#3fb950", "^"),
    ]:
        rs = [by_name[k]["tasks"][tkey]["head_pearson_vs_bf16"] for k in order]
        ax1.plot(x, rs, marker=marker, linewidth=2.2, markersize=7, color=color, label=tlabel)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.8)
    ax1.set_ylabel("Head Causal Map Pearson r vs BF16")
    ax1.set_title("Do the Same Heads Still Do the Work?", pad=10)
    ax1.set_ylim(0, 1.05)
    ax1.legend(frameon=True, fontsize=8.8)

    # Panel 2: Causal Knockout Faithfulness (Top-20 BF16 heads vs 5 Random-Head Control Seeds) on IOI
    ko_order = ["bf16"] + order
    ko_labels = [by_name[k]["label"] for k in ko_order]
    kx = np.arange(len(ko_order))
    c_drops = [by_name[k]["tasks"]["ioi"]["knockout"]["top20"]["ld_drop_circuit_pct"] for k in ko_order]
    r_drops = [by_name[k]["tasks"]["ioi"]["knockout"]["top20"]["ld_drop_random_pct"] for k in ko_order]
    ax2.bar(kx - 0.18, c_drops, width=0.35, color=PALETTE["int4"], label="Ablate Top-20 BF16 Circuit Heads")
    ax2.bar(kx + 0.18, r_drops, width=0.35, color=PALETTE["control"], label="Ablate 20 Random Heads (5 seeds)")
    ax2.set_xticks(kx)
    ax2.set_xticklabels(ko_labels, rotation=22, ha="right", fontsize=8.5)
    ax2.set_ylabel("IOI Logit-Diff Drop (%)")
    ax2.set_title("Causal Faithfulness vs Random-Head Control", pad=10)
    ax2.legend(frameon=True, fontsize=8.5)

    # Panel 3: Cross-Precision Activation Transplant (injecting BF16 top-20 heads into quantized model!)
    bf16_ld = by_name["bf16"]["tasks"]["ioi"]["ld_clean"]
    q_lds = [by_name[k]["tasks"]["ioi"]["transplant"]["quant_clean_ld"] for k in order]
    t20_lds = [by_name[k]["tasks"]["ioi"]["transplant"]["after_bf16_top20_transplant_ld"] for k in order]
    tr_lds = [by_name[k]["tasks"]["ioi"]["transplant"]["after_bf16_rand20_transplant_ld"] for k in order]

    ax3.axhline(bf16_ld, color="#e6edf3", linestyle="--", linewidth=1.4, label=f"BF16 Clean LD ({bf16_ld:.2f})")
    ax3.bar(x - 0.24, q_lds, width=0.23, color=PALETTE["int4"], alpha=0.85, label="Quantized (untouched)")
    ax3.bar(x, t20_lds, width=0.23, color=PALETTE["fp8"], alpha=0.92, label="+ BF16 Top-20 Heads")
    ax3.bar(x + 0.24, tr_lds, width=0.23, color=PALETTE["control"], alpha=0.85, label="+ BF16 20 Random Heads")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.8)
    ax3.set_ylabel("IOI Clean Logit Diff")
    ax3.set_title("Cross-Precision Head Transplant (BF16 → Quant)", pad=10)
    ax3.legend(frameon=True, fontsize=8.2)

    fig.suptitle(
        f"Phase 2: Circuit Survival, Random Controls & Cross-Precision Head Transplants ({data['model_id']})",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    out2 = PLOTS_DIR / f"exp02_circuit_faithfulness_{tag}.png"
    fig.savefig(out2)
    plt.close(fig)
    print(f"Saved {out1} and {out2}")


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "4b"
    render_for_tag(tag)
