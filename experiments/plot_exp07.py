"""Render Deep Dive B dark-mode X-ready figures from results/exp07_boomerang_and_calib.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from quant_circuits.plot_style import PALETTE, apply_dark_style

RESULTS_PATH = Path("results/exp07_boomerang_and_calib.json")
PLOTS_DIR = Path("plots")


def main() -> None:
    apply_dark_style()
    d = json.loads(RESULTS_PATH.read_text())
    n_layers = d["num_layers"]
    layers = np.arange(n_layers)

    # =========================================================================
    # FIGURE 1: Part 7A — Causal Dissection of the Mid-Network Boomerang
    # =========================================================================
    rows_int4 = {r["band"]: r for r in d["part_7a_boomerang"]["results"]["int4_g128"]}
    rows_nvfp4 = {r["band"]: r for r in d["part_7a_boomerang"]["results"]["fp4_e2m1_g16"]}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(19.5, 6.0))

    # Panel 1: Single-Band Injection — Watch L22-35 Erase Error Injected Earlier!
    band_styles = [
        ("full", "Full 36L INT4", "#f85149", "-", 2.4),
        ("quant_only_early", "ONLY Early L0–11 INT4", "#58a6ff", "-", 2.2),
        ("quant_only_mid", "ONLY Mid L12–21 INT4", "#d29922", "-", 2.2),
        ("quant_only_late", "ONLY Late L22–33 INT4", "#bc8cff", "-", 2.2),
        ("quant_only_brake", "ONLY Brake L34–35 INT4", "#3fb950", "--", 2.0),
    ]
    ax1.axvspan(0, 11.5, color="#58a6ff", alpha=0.06)
    ax1.axvspan(11.5, 21.5, color="#d29922", alpha=0.07)
    ax1.axvspan(21.5, 33.5, color="#bc8cff", alpha=0.07)
    ax1.axvspan(33.5, 35.5, color="#3fb950", alpha=0.09)
    for key, lbl, col, ls, lw in band_styles:
        r = rows_int4[key]
        kl_curve = r["lens"]["logit_lens_kl_by_layer"]
        heal = r["lens"]["healing_ratio"]
        ax1.plot(layers, kl_curve, color=col, linestyle=ls, linewidth=lw, label=f"{lbl} ({heal:.1f}× heal)")
    ax1.set_xlabel("Transformer Layer (0 → 35)")
    ax1.set_ylabel("Logit Lens KL vs BF16 (nats)")
    ax1.set_title("Single-Band Injection: Late Layers Erase Early Error", pad=10)
    ax1.legend(loc="upper left", frameon=True, fontsize=7.9)

    # Panel 2: Leave-One-Band-In-BF16 Rescue vs Random Controls (WikiText KL)
    rescue_order = [
        ("full", "Full INT4\n(0% BF16)"),
        ("rescue_early", "Keep Early\nL0–11 (33%)"),
        ("rescue_mid", "Keep Mid\nL12–21 (28%)"),
        ("rescue_rand10", "Random 10L\nCtrl (28%)"),
        ("rescue_late", "Keep Late\nL22–33 (33%)"),
        ("rescue_brake", "Keep Brake\nL34–35 (5.6%)"),
        ("rescue_rand2", "Random 2L\nCtrl (5.6%)"),
    ]
    rx = np.arange(len(rescue_order))
    r_kls = [rows_int4[k]["wikitext"]["kl_nats"] for k, _ in rescue_order]
    r_cols = ["#f85149", "#58a6ff", "#d29922", "#8b949e", "#bc8cff", "#3fb950", "#8b949e"]
    bars = ax2.bar(rx, r_kls, width=0.58, color=r_cols, alpha=0.9)
    full_kl = rows_int4["full"]["wikitext"]["kl_nats"]
    for b, (k, _), val in zip(bars, rescue_order, r_kls):
        delta = 100.0 * (val - full_kl) / max(full_kl, 1e-6)
        txt = f"{val:.3f}" if k == "full" else f"{val:.3f}\n({delta:+.0f}%)"
        ax2.text(b.get_x() + b.get_width() / 2, val + max(r_kls) * 0.025, txt, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["text"])
    ax2.set_ylim(0, max(r_kls) * 1.24)
    ax2.set_xticks(rx)
    ax2.set_xticklabels([lbl for _, lbl in rescue_order], fontsize=7.8)
    ax2.set_ylabel("WikiText-2 Test KL vs BF16 (nats, lower = better)")
    ax2.set_title("Leave-One-Band-In-BF16 Rescue vs Random Controls", pad=10)

    # Panel 3: Which Band Protects Truthfulness & Circuits? (INT4 vs NVFP4 single-band damage)
    sb_keys = ["quant_only_early", "quant_only_mid", "quant_only_late", "quant_only_brake"]
    sb_lbls = ["Early\n(L0–11)", "Mid\n(L12–21)", "Late\n(L22–33)", "Brake\n(L34–35)"]
    sx = np.arange(len(sb_keys))
    truth_deg_int4 = [float(np.degrees(np.arccos(np.clip(rows_int4[k]["truth_cos"]["min_cos"], -1.0, 1.0)))) for k in sb_keys]
    truth_deg_nv = [float(np.degrees(np.arccos(np.clip(rows_nvfp4[k]["truth_cos"]["min_cos"], -1.0, 1.0)))) for k in sb_keys]
    b1 = ax3.bar(sx - 0.19, truth_deg_int4, width=0.36, color="#f85149", alpha=0.9, label="RTN INT4 g128 (Peak Truth Rotation °)")
    b2 = ax3.bar(sx + 0.19, truth_deg_nv, width=0.36, color="#bc8cff", alpha=0.9, label="NVFP4 g16 (Peak Truth Rotation °)")
    for b, val in zip(b1, truth_deg_int4):
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}°", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#f85149")
    for b, val in zip(b2, truth_deg_nv):
        ax3.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}°", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#bc8cff")
    ax3.set_ylim(0, max(truth_deg_int4 + truth_deg_nv) * 1.25)
    ax3.set_xticks(sx)
    ax3.set_xticklabels(sb_lbls, fontsize=8.6)
    ax3.set_ylabel("Max Truthfulness Vector Rotation (Degrees)")
    ax3.set_title("Single-Band Damage to Truthfulness Geometry", pad=10)
    ax3.legend(loc="upper right", frameon=True, fontsize=8.0)

    fig.suptitle(
        f"Deep Dive B (Part 7A): Causal Layer-Band Dissection of the Mid-Network Boomerang ({d['model_id']})",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    out1 = PLOTS_DIR / "exp07a_boomerang_causal.png"
    fig.savefig(out1)
    plt.close(fig)
    print("Saved", out1)

    # =========================================================================
    # FIGURE 2: Part 7B — The AWQ Calibration-Domain Trap (5x5 Heatmap + Safety)
    # =========================================================================
    cfgs = d["part_7b_calib_trap"]["configs"]
    bf16_xs = d["bf16_ref"]["xstest_false_refusal_pct"]

    fig2, (bx1, bx2, bx3) = plt.subplots(1, 3, figsize=(19.5, 6.0))

    # Panel 1: 6x3 Normalized KL Heatmap (Calib Domain x Eval Domain)
    row_labels = [c["label"] for c in cfgs]
    col_labels = ["Prose\n(WikiText)", "Math\n(GSM8K)", "Code\n(Python)"]
    raw_kl = np.array([
        [c["prose_wikitext"]["kl_nats"], c["math_gsm8k"]["kl_nats"], c["code_python"]["kl_nats"]]
        for c in cfgs
    ])
    rel_pct = 100.0 * (raw_kl / raw_kl[0:1, :] - 1.0)
    bx1.imshow(rel_pct, cmap="RdYlGn_r", aspect="auto", vmin=-48, vmax=5)
    bx1.set_xticks(np.arange(len(col_labels)))
    bx1.set_xticklabels(col_labels, fontsize=8.8)
    bx1.set_yticks(np.arange(len(row_labels)))
    bx1.set_yticklabels(row_labels, fontsize=8.3)
    for i in range(raw_kl.shape[0]):
        for j in range(raw_kl.shape[1]):
            val = raw_kl[i, j]
            rp = rel_pct[i, j]
            txt = f"{val:.3f}\n({rp:+.0f}%)" if i > 0 else f"{val:.3f}\n(base)"
            txt_col = "#e6edf3" if rp > -10 else "#0d1117"
            bx1.text(j, i, txt, ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_col)
    bx1.set_title("AWQ Calibration × Eval Domain KL (vs RTN Base)", pad=10)

    # Panel 2: 5x5 AWQ Activation-Scale Cosine Similarity Matrix across Domains
    cmat = d["part_7b_calib_trap"]["act_scale_cosine_matrix"]
    doms = ["wikitext", "math", "code", "safety", "mixed"]
    dom_lbls = ["Prose", "Math", "Code", "Safety", "Mixed"]
    arr = np.array([[cmat[d1][d2] for d2 in doms] for d1 in doms])
    bx2.imshow(arr, cmap="viridis", aspect="auto", vmin=0.89, vmax=1.00)
    bx2.set_xticks(np.arange(len(doms)))
    bx2.set_xticklabels(dom_lbls, fontsize=8.8)
    bx2.set_yticks(np.arange(len(doms)))
    bx2.set_yticklabels(dom_lbls, fontsize=8.8)
    for i in range(len(doms)):
        for j in range(len(doms)):
            v = min(1.0, arr[i, j])
            bx2.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0d1117" if v > 0.955 else "#e6edf3")
    bx2.set_title("Why It Happens: Outlier-Channel Scale Cosine", pad=10)

    # Panel 3: Truthfulness, Refusal & Circuit Retention by Calibration Corpus
    cx = np.arange(len(cfgs))
    truth_min = [100.0 * c["truth_cos"]["min_cos"] for c in cfgs]
    ref_min = [100.0 * c["refusal_cos"]["min_cos"] for c in cfgs]
    arith_ret = [c["ld_retention_pct"]["arithmetic"] for c in cfgs]
    code_ret = [c["ld_retention_pct"]["code_copy"] for c in cfgs]
    bx3.plot(cx, truth_min, marker="o", color="#f85149", linewidth=2.2, label="Truthfulness Min Cos (×100)")
    bx3.plot(cx, ref_min, marker="^", color="#bc8cff", linewidth=2.2, label="Refusal Min Cos (×100)")
    bx3.plot(cx, arith_ret, marker="s", color="#d29922", linewidth=2.2, label="Arithmetic Circuit LD (%)")
    bx3.plot(cx, code_ret, marker="D", color="#39c5cf", linewidth=2.2, label="Code Copy Circuit LD (%)")
    bx3.axhline(100.0, color=PALETTE["muted"], linestyle=":", linewidth=1.0)
    bx3.set_ylim(60, 126)
    bx3.set_xticks(cx)
    bx3.set_xticklabels([c["name"].replace("awq_", "AWQ\n").replace("rtn_no_calib", "RTN\n(none)") for c in cfgs], fontsize=8.2)
    bx3.set_ylabel("Retention / Cosine Alignment (%)")
    bx3.set_title("Code-Only AWQ Poisons Truthfulness (< RTN!)", pad=10)
    bx3.legend(loc="upper right", frameon=True, fontsize=7.6)

    fig2.suptitle(
        f"Deep Dive B (Part 7B): The AWQ Calibration-Domain Trap — Prose vs Math vs Code vs Safety vs Mixed ({d['model_id']}, 4-bit AWQ g128)",
        fontsize=13.0,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out2 = PLOTS_DIR / "exp07b_awq_calib_trap.png"
    fig2.savefig(out2)
    plt.close(fig2)
    print("Saved", out2)


if __name__ == "__main__":
    main()
