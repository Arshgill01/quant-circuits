"""Render Deep Dive C cross-architecture universality figure from results/exp08_cross_arch_universality.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quant_circuits.plot_style import PALETTE, apply_dark_style

RESULTS_PATH = Path("results/exp08_cross_arch_universality.json")
PLOTS_DIR = Path("plots")

ARCH_COLORS = {
    "qwen3_4b": "#58a6ff",
    "llama31_8b": "#f85149",
    "gemma3_4b": "#3fb950",
}


def main() -> None:
    apply_dark_style()
    d = json.loads(RESULTS_PATH.read_text())
    archs = d["architectures"]
    slugs = [s for s in ("qwen3_4b", "llama31_8b", "gemma3_4b") if s in archs]

    fig, axes = plt.subplots(2, 2, figsize=(18.0, 11.2))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel A: Law 2 — Mid-Network Boomerang on Normalized Depth [0, 1] (RTN INT4 g128) ---
    for slug in slugs:
        a = archs[slug]
        row = next(r for r in a["precisions"] if r["name"] == "int4_g128")
        kls = row["boomerang"]["logit_lens_kl_by_layer"]
        depth = np.linspace(0.0, 1.0, len(kls))
        heal = row["boomerang"]["healing_ratio"]
        pk_d = row["boomerang"]["peak_kl_rel_depth"]
        ax1.plot(
            depth,
            kls,
            color=ARCH_COLORS[slug],
            linewidth=2.4,
            marker="o",
            markersize=3.5,
            label=f"{a['label']} (peak d={pk_d:.2f}, {heal:.1f}× heal)",
        )
    ax1.set_xlabel("Normalized Network Depth (Layer / (L − 1))")
    ax1.set_ylabel("Logit Lens KL vs BF16 (nats, RTN INT4 g128)")
    ax1.set_title("Law 2: Mid-Network Boomerang Across 3 Model Families", pad=10)
    ax1.legend(loc="upper left", frameon=True, fontsize=8.5)

    # --- Panel B: Law 1 — Precision Hierarchy (WikiText KL across 5 quant formats) ---
    p_order = ["int8_pc", "fp8_e4m3_pc", "fp4_e2m1_g16", "awq_int4_g128", "int4_g128"]
    p_lbls = ["INT8\n(per-ch)", "FP8 E4M3\n(per-ch)", "NVFP4\n(E2M1 g16)", "AWQ INT4\n(g128)", "RTN INT4\n(g128)"]
    px = np.arange(len(p_order))
    w = 0.25
    offsets = np.linspace(-w, w, len(slugs)) if len(slugs) > 1 else [0.0]
    ymax_b = 0.0
    for off, slug in zip(offsets, slugs):
        a = archs[slug]
        pmap = {r["name"]: r for r in a["precisions"]}
        vals = [pmap[p]["wikitext"]["kl_nats"] for p in p_order]
        ymax_b = max(ymax_b, max(vals))
        bars = ax2.bar(px + off, vals, width=w * 0.92, color=ARCH_COLORS[slug], alpha=0.9, label=a["label"])
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=ARCH_COLORS[slug])
    ax2.set_ylim(0, ymax_b * 1.24)
    ax2.set_xticks(px)
    ax2.set_xticklabels(p_lbls, fontsize=8.6)
    ax2.set_ylabel("WikiText-2 Test KL vs BF16 (nats, lower = better)")
    ax2.set_title("Law 1: INT8 > FP8 and AWQ ≈ NVFP4 Across Architectures", pad=10)
    ax2.legend(loc="upper left", frameon=True, fontsize=8.2)

    # --- Panel C: Law 3 — Steering Axis Fragility (Peak Rotation Degrees under RTN INT4 g128) ---
    ax_order = ["truthfulness", "refusal", "sycophancy", "language"]
    ax_lbls = ["Truthfulness\n(True vs False)", "Refusal\n(Harm vs Safe)", "Sycophancy\n(Nudge vs Neutral)", "Language\n(EN vs FR)"]
    sx = np.arange(len(ax_order))
    ymax_c = 0.0
    for off, slug in zip(offsets, slugs):
        a = archs[slug]
        row = next(r for r in a["precisions"] if r["name"] == "int4_g128")
        degs = [float(np.degrees(np.arccos(np.clip(row["steering"][k]["min_cos"], -1.0, 1.0)))) for k in ax_order]
        ymax_c = max(ymax_c, max(degs))
        bars = ax3.bar(sx + off, degs, width=w * 0.92, color=ARCH_COLORS[slug], alpha=0.9, label=a["label"])
        for b, v in zip(bars, degs):
            ax3.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}°", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=ARCH_COLORS[slug])
    ax3.set_ylim(0, ymax_c * 1.24)
    ax3.set_xticks(sx)
    ax3.set_xticklabels(ax_lbls, fontsize=8.6)
    ax3.set_ylabel("Peak Steering Vector Rotation (Degrees, lower = better)")
    ax3.set_title("Law 3: Behavioral Direction Fragility Under 4-Bit Quantization", pad=10)
    ax3.legend(loc="upper right", frameon=True, fontsize=8.2)

    # --- Panel D: Law 4 — 4-Token Attention-Sink KV-Cache Rescue (2K Context PPL, log scale) ---
    kv_order = ["bf16", "int4_kivi_raw", "int4_kivi_sink4", "int2_kivi_raw", "int2_kivi_sink4"]
    kv_lbls = ["BF16 KV\n(ref)", "INT4 KIVI\n(raw)", "INT4 KIVI\n(+4 sinks)", "INT2 KIVI\n(raw)", "INT2 KIVI\n(+4 sinks)"]
    kx = np.arange(len(kv_order))
    ymax_d = 0.0
    for off, slug in zip(offsets, slugs):
        a = archs[slug]
        vals = [a["kv_sinks"][k]["ppl_2048"] for k in kv_order]
        ymax_d = max(ymax_d, max(vals))
        bars = ax4.bar(kx + off, vals, width=w * 0.92, color=ARCH_COLORS[slug], alpha=0.9, label=a["label"])
        for b, v in zip(bars, vals):
            lbl_v = f"{v:.0f}" if v >= 100 else f"{v:.1f}"
            ax4.text(b.get_x() + b.get_width() / 2, v * 1.08, lbl_v, ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=ARCH_COLORS[slug])
    ax4.set_yscale("log")
    ax4.set_ylim(1.0, ymax_d * 2.3)
    ax4.set_xticks(kx)
    ax4.set_xticklabels(kv_lbls, fontsize=8.6)
    ax4.set_ylabel("WikiText-2 PPL @ 2048 Context (log scale, lower = better)")
    ax4.set_title("Law 4: 4-Token Attention-Sink Rescue Across Full vs SWA Attention", pad=10)
    ax4.legend(loc="upper left", frameon=True, fontsize=8.2)

    fig.suptitle(
        "Deep Dive C: Cross-Architecture Universality Audit — Qwen3-4B vs Llama-3.1-8B vs Gemma-3-4B",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.015, 1, 0.955])
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out = PLOTS_DIR / "exp08_cross_arch_universality.png"
    fig.savefig(out)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    main()
