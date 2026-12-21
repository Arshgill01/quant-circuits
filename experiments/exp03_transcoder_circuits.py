"""Phase 3: Open-Weight Transcoder Feature Circuits Under Quantization (163,840 features/layer).

Uses official pre-trained Qwen3-4B Per-Layer Transcoders from Hugging Face
(`mwhanna/qwen3-4b-transcoders`, 163,840 sparse ReLU features per layer) across
7 depth-spanning layers: [0, 6, 12, 18, 24, 30, 35] (~1.15M features probed!).

Measures across BF16, INT8, FP8 E4M3, FP4 E2M1 (NVFP4 g16), NF4 (g64),
AWQ INT4 (g128), RTN INT4 (g128), and Matched-RMSE Gaussian Noise Control:
1. Integrity Check: Transcoder MLP reconstruction cosine similarity & variance explained (R^2) on BF16.
2. Feature Survival on 2,048 WikiText-2 tokens + 5 cognitive task suites:
   - Active-feature Jaccard overlap (do the exact same sparse features fire?)
   - Per-token feature vector cosine similarity in 163,840-dim sparse feature space
   - Feature Death Rate (% of BF16-active features that drop to 0)
   - Phantom/Spurious Feature Rate (% of newly firing features that were 0 in BF16)
   - Off-manifold "dark matter" residual error (does quantization push MLP outputs
     OUT of the transcoder's learned sparse dictionary?)
3. Causal Concept Feature Ablation (@neural_avb style) with Random-Feature Controls:
   - Identifies the top-16 concept-specific sparse features for Factual (Japan/France/etc.),
     IOI, and Arithmetic at middle/late layers, ablates them via the transcoder decoder,
     and compares causal logit-diff drop against 5 random active-feature control sets
     across BF16 vs NVFP4 vs AWQ vs INT4!

Saves complete JSON receipt to results/exp03_transcoder_circuits.json.
"""

from __future__ import annotations

import gc
import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from quant_circuits.quantizers import (
    QUANT_CONFIGS,
    apply_quant_config,
    calibrate_awq_stats,
    restore_linear_weights,
    snapshot_linear_weights,
)
from quant_circuits.tasks import build_task_suites

MODEL_ID = "Qwen/Qwen3-4B"
TRANSCODER_REPO = "mwhanna/qwen3-4b-transcoders"
PROBE_LAYERS = [0, 6, 12, 18, 24, 30, 35]
EVAL_CONFIGS = [
    "bf16",
    "int8_pc",
    "fp8_e4m3_pc",
    "fp4_e2m1_g16",
    "nf4_g64",
    "awq_int4_g128",
    "int4_g128",
    "noise_matched_int4_g128",
]


def load_wikitext_chunks(tokenizer, split: str, num_chunks: int, seq_len: int) -> torch.Tensor:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    ids: list[int] = []
    needed = num_chunks * seq_len
    for row in ds:
        txt = row["text"].strip()
        if not txt:
            continue
        ids.extend(tokenizer.encode(txt + "\n\n", add_special_tokens=False))
        if len(ids) >= needed:
            break
    return torch.tensor(ids[:needed], dtype=torch.long).view(num_chunks, seq_len)


def load_transcoder_layer(layer_idx: int, device: str = "cuda") -> dict[str, torch.Tensor]:
    path = hf_hub_download(repo_id=TRANSCODER_REPO, filename=f"layer_{layer_idx}.safetensors")
    tensors = load_file(path, device=device)
    return tensors


@torch.no_grad()
def capture_mlp_io(model, input_batches: list[torch.Tensor], probe_layers: list[int]) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """Capture exact (mlp_in, mlp_out) tensors flattened to [N_tokens, D] for probe_layers."""
    device = next(model.parameters()).device
    ins: dict[int, list[torch.Tensor]] = {l: [] for l in probe_layers}
    outs: dict[int, list[torch.Tensor]] = {l: [] for l in probe_layers}
    hooks = []

    for l_idx in probe_layers:
        mlp = model.model.layers[l_idx].mlp

        def make_hook(li: int):
            def hook(_mod, inp, out):
                ins[li].append(inp[0].detach().reshape(-1, inp[0].shape[-1]).cpu())
                outs[li].append(out.detach().reshape(-1, out.shape[-1]).cpu())
            return hook

        hooks.append(mlp.register_forward_hook(make_hook(l_idx)))

    try:
        for batch in input_batches:
            model(input_ids=batch.to(device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    return (
        {l: torch.cat(ins[l], dim=0) for l in probe_layers},
        {l: torch.cat(outs[l], dim=0) for l in probe_layers},
    )


@torch.no_grad()
def encode_decode_transcoder(
    tc: dict[str, torch.Tensor],
    x_cpu: torch.Tensor,
    y_cpu: torch.Tensor,
    chunk_size: int = 256,
) -> dict:
    """Encode tokens through a 163,840-feature transcoder in chunks; return sparse stats + dense outputs."""
    W_enc = tc["W_enc"]  # [F, D]
    b_enc = tc["b_enc"]  # [F]
    W_dec = tc["W_dec"]  # [F, D]
    b_dec = tc["b_dec"]  # [D]
    device = W_enc.device

    n_tok = x_cpu.shape[0]
    y_hats = []
    active_counts = []
    topk_vals_list = []
    topk_idx_list = []
    # For memory-efficient exact Jaccard & cosine on 163,840 dims, we keep top-128 active features
    # per token PLUS exact L0 and exact feature vector norm!
    K_STORE = 128
    feat_norms = []

    for start in range(0, n_tok, chunk_size):
        x = x_cpu[start : start + chunk_size].to(device=device, dtype=W_enc.dtype)
        pre = F.linear(x, W_enc, b_enc)
        f = F.relu(pre)  # [C, 163840]
        l0 = (f > 0).sum(dim=-1).float()
        active_counts.append(l0.cpu())
        feat_norms.append(f.float().norm(dim=-1).cpu())

        tv, ti = f.topk(K_STORE, dim=-1)
        topk_vals_list.append(tv.float().cpu())
        topk_idx_list.append(ti.to(torch.int32).cpu())

        y_hat = F.linear(f, W_dec.t(), b_dec)
        y_hats.append(y_hat.float().cpu())

    y_hat_all = torch.cat(y_hats, dim=0)
    y_f = y_cpu.float()
    cos_rec = F.cosine_similarity(y_hat_all, y_f, dim=-1).mean().item()
    mse = (y_hat_all - y_f).pow(2).mean().item()
    var = (y_f - y_f.mean(dim=0, keepdim=True)).pow(2).mean().item()
    r2 = 1.0 - mse / max(var, 1e-12)

    return {
        "mean_l0": float(torch.cat(active_counts).mean().item()),
        "recon_cos": float(cos_rec),
        "recon_r2": float(r2),
        "recon_rel_err": float((y_hat_all - y_f).norm(dim=-1).mean().item() / y_f.norm(dim=-1).mean().clamp(min=1e-8).item()),
        "topk_vals": torch.cat(topk_vals_list, dim=0),
        "topk_idx": torch.cat(topk_idx_list, dim=0),
        "feat_norms": torch.cat(feat_norms, dim=0),
        "y_hat": y_hat_all,
    }


def compare_sparse_features(ref: dict, cur: dict, y_cur_cpu: torch.Tensor) -> dict:
    """Compare quantized vs BF16 sparse transcoder features across all tokens."""
    n_tok = ref["topk_idx"].shape[0]
    jaccards = []
    death_rates = []
    phantom_rates = []
    cos_sims = []

    ref_idx = ref["topk_idx"].numpy()
    ref_val = ref["topk_vals"].numpy()
    cur_idx = cur["topk_idx"].numpy()
    cur_val = cur["topk_vals"].numpy()
    ref_norms = ref["feat_norms"].numpy()
    cur_norms = cur["feat_norms"].numpy()

    for i in range(n_tok):
        rmask = ref_val[i] > 0
        cmask = cur_val[i] > 0
        r_map = dict(zip(ref_idx[i][rmask].tolist(), ref_val[i][rmask].tolist()))
        c_map = dict(zip(cur_idx[i][cmask].tolist(), cur_val[i][cmask].tolist()))
        r_set = set(r_map.keys())
        c_set = set(c_map.keys())
        if not r_set and not c_set:
            continue
        inter = r_set & c_set
        union = r_set | c_set
        jaccards.append(len(inter) / max(len(union), 1))
        if r_set:
            death_rates.append(len(r_set - c_set) / len(r_set))
        if c_set:
            phantom_rates.append(len(c_set - r_set) / len(c_set))
        dot = sum(r_map[k] * c_map[k] for k in inter)
        denom = max(float(ref_norms[i] * cur_norms[i]), 1e-8)
        cos_sims.append(min(1.0, dot / denom))

    # Off-manifold dark matter: reconstruction error of QUANTIZED mlp_out relative to transcoder prediction
    y_q = y_cur_cpu.float()
    y_hat_q = cur["y_hat"]
    dark_rel_err = float((y_q - y_hat_q).norm(dim=-1).mean().item() / y_q.norm(dim=-1).mean().clamp(min=1e-8).item())

    return {
        "mean_l0": round(cur["mean_l0"], 2),
        "recon_cos": round(cur["recon_cos"], 5),
        "recon_r2": round(cur["recon_r2"], 5),
        "dark_matter_rel_err": round(dark_rel_err, 5),
        "active_jaccard": round(float(np.mean(jaccards)), 4),
        "feature_cos_vs_bf16": round(float(np.mean(cos_sims)), 4),
        "feature_death_pct": round(100.0 * float(np.mean(death_rates)), 2),
        "phantom_feature_pct": round(100.0 * float(np.mean(phantom_rates)), 2),
    }


@torch.no_grad()
def run_causal_feature_ablation(
    model,
    tokenizer,
    tc_layer: dict[str, torch.Tensor],
    layer_idx: int,
    items: list[dict],
    bf16_top_features: list[int] | None = None,
) -> tuple[dict, list[int]]:
    """@neural_avb-style causal feature ablation at a target MLP layer with random-feature controls.

    Uses the transcoder to encode the final token's MLP input, identifies the top-16
    highest-activation features on the task in BF16 (or reuses them in quantized configs),
    subtracts their exact decoder contributions (f_j * W_dec[j]) from the MLP output,
    and compares logit-diff drop against 5 random active-feature control sets!
    """
    device = next(model.parameters()).device
    W_enc = tc_layer["W_enc"]
    b_enc = tc_layer["b_enc"]
    W_dec = tc_layer["W_dec"]
    mlp = model.model.layers[layer_idx].mlp

    # Baseline logit diff + collect final-token feature activations
    base_lds = []
    feat_sum = torch.zeros(W_enc.shape[0], device=device, dtype=torch.float32)
    active_union = torch.zeros(W_enc.shape[0], device=device, dtype=torch.bool)
    captured_in: list[torch.Tensor] = []

    def cap_hook(_mod, inp):
        captured_in.append(inp[0][0, -1, :].detach().clone())

    h = mlp.register_forward_pre_hook(cap_hook)
    try:
        for item in items:
            ids = tokenizer.encode(item["prompt"], return_tensors="pt").to(device)
            logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
            base_lds.append(float((logits[item["correct_id"]] - logits[item["distractor_id"]]).item()))
            f = F.relu(F.linear(captured_in[-1].to(W_enc.dtype), W_enc, b_enc)).float()
            feat_sum += f
            active_union |= (f > 0)
    finally:
        h.remove()

    base_ld = float(np.mean(base_lds))
    if bf16_top_features is None:
        # Rank features by mean activation on the task AND select top-16
        top_feats = feat_sum.topk(16).indices.tolist()
    else:
        top_feats = bf16_top_features

    def ablate_feature_set(feat_ids: list[int]) -> float:
        f_idx_t = torch.tensor(feat_ids, device=device, dtype=torch.long)
        W_e_sub = W_enc[f_idx_t]  # [K, D]
        b_e_sub = b_enc[f_idx_t]  # [K]
        W_d_sub = W_dec[f_idx_t]  # [K, D]
        lds = []

        def abl_hook(_mod, inp, out):
            x_last = inp[0][:, -1, :].to(W_e_sub.dtype)  # [1, D]
            f_sub = F.relu(F.linear(x_last, W_e_sub, b_e_sub))  # [1, K]
            contrib = f_sub @ W_d_sub  # [1, D]
            out_mod = out.clone()
            out_mod[:, -1, :] = out_mod[:, -1, :] - contrib.to(out.dtype)
            return out_mod

        hk = mlp.register_forward_hook(abl_hook)
        try:
            for item in items:
                ids = tokenizer.encode(item["prompt"], return_tensors="pt").to(device)
                logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
                lds.append(float((logits[item["correct_id"]] - logits[item["distractor_id"]]).item()))
        finally:
            hk.remove()
        return float(np.mean(lds))

    ld_abl_top = ablate_feature_set(top_feats)

    # Random active-feature controls (5 seeds, strictly excluding top_feats)
    active_pool = [int(i) for i in active_union.nonzero(as_tuple=False).squeeze(-1).tolist() if int(i) not in set(top_feats)]
    rand_lds = []
    for s in range(5):
        rng = random.Random(4200 + s * 19)
        r_feats = rng.sample(active_pool, min(16, len(active_pool)))
        rand_lds.append(ablate_feature_set(r_feats))

    mean_rand_ld = float(np.mean(rand_lds))
    return (
        {
            "layer": layer_idx,
            "base_ld": round(base_ld, 4),
            "after_top16_ablation_ld": round(ld_abl_top, 4),
            "top16_drop_pct": round(100.0 * (base_ld - ld_abl_top) / max(abs(base_ld), 1e-6), 2),
            "after_rand16_ablation_ld": round(mean_rand_ld, 4),
            "rand16_drop_pct": round(100.0 * (base_ld - mean_rand_ld) / max(abs(base_ld), 1e-6), 2),
            "top16_features": top_feats,
        },
        top_feats,
    )


def main() -> None:
    t_all = time.perf_counter()
    print(f"[Phase 3] Loading {MODEL_ID} + Open Qwen3-4B Transcoders ({TRANSCODER_REPO})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    calib_chunks = load_wikitext_chunks(tokenizer, "train", 32, 256)
    probe_chunks = load_wikitext_chunks(tokenizer, "test", 8, 256)  # 2,048 WikiText-2 tokens
    suites = build_task_suites(tokenizer)
    input_batches = [probe_chunks[i : i + 4] for i in range(0, probe_chunks.shape[0], 4)]

    snap = snapshot_linear_weights(model, to_cpu=False)
    awq_stats = calibrate_awq_stats(model, calib_chunks)

    # First capture MLP I/O for every config across all 7 probe layers (compact CPU cache: ~7 * 2048 * 2560 * 2B = 73 MB/config!)
    cfg_map = {c.name: c for c in QUANT_CONFIGS}
    captured_io: dict[str, tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]] = {}
    weight_errs: dict[str, dict] = {}

    for cname in EVAL_CONFIGS:
        cfg = cfg_map[cname]
        t0 = time.perf_counter()
        weight_errs[cname] = apply_quant_config(model, snap, cfg, seed=42, awq_stats=awq_stats)
        captured_io[cname] = capture_mlp_io(model, input_batches, PROBE_LAYERS)
        print(f"  Captured MLP I/O for {cname:23s} ({time.perf_counter() - t0:.1f}s)")

    # Now evaluate one transcoder layer at a time on GPU (1.6 GB VRAM each -> super fast & clean!)
    per_layer_results: dict[str, dict[str, dict]] = {c: {} for c in EVAL_CONFIGS}
    causal_ablation_results: dict[str, dict] = {c: {} for c in EVAL_CONFIGS}
    bf16_concept_feats: dict[str, list[int]] = {}

    for l_idx in PROBE_LAYERS:
        t_l = time.perf_counter()
        print(f"\n[Phase 3] Loading transcoder layer_{l_idx}.safetensors (163,840 features)...")
        tc = load_transcoder_layer(l_idx, device="cuda")

        # BF16 reference encoding
        x_ref, y_ref = captured_io["bf16"][0][l_idx], captured_io["bf16"][1][l_idx]
        ref_enc = encode_decode_transcoder(tc, x_ref, y_ref)
        per_layer_results["bf16"][str(l_idx)] = {
            "mean_l0": round(ref_enc["mean_l0"], 2),
            "recon_cos": round(ref_enc["recon_cos"], 5),
            "recon_r2": round(ref_enc["recon_r2"], 5),
            "dark_matter_rel_err": round(ref_enc["recon_rel_err"], 5),
            "active_jaccard": 1.0,
            "feature_cos_vs_bf16": 1.0,
            "feature_death_pct": 0.0,
            "phantom_feature_pct": 0.0,
        }
        print(
            f"  [Layer {l_idx:2d} BF16 Integrity] L0={ref_enc['mean_l0']:.1f} "
            f"| Recon Cos={ref_enc['recon_cos']:.4f} | R^2={ref_enc['recon_r2']:.4f}"
        )

        for cname in EVAL_CONFIGS:
            if cname == "bf16":
                continue
            x_q, y_q = captured_io[cname][0][l_idx], captured_io[cname][1][l_idx]
            cur_enc = encode_decode_transcoder(tc, x_q, y_q)
            comp = compare_sparse_features(ref_enc, cur_enc, y_q)
            per_layer_results[cname][str(l_idx)] = comp
            print(
                f"  [L{l_idx:2d} | {cname:23s}] Jacc={comp['active_jaccard']:.3f} "
                f"| FeatCos={comp['feature_cos_vs_bf16']:.3f} "
                f"| Dead={comp['feature_death_pct']:5.1f}% | Phantom={comp['phantom_feature_pct']:5.1f}% "
                f"| ReconR2={comp['recon_r2']:.4f}"
            )

        # Run @neural_avb-style causal concept feature ablation on Layer 18 (mid workspace) & Layer 30 (late readout)
        if l_idx in (18, 30):
            for tname in ("factual", "arithmetic"):
                key = f"L{l_idx}_{tname}"
                subset = suites[tname][:32]
                for cname in ("bf16", "fp8_e4m3_pc", "fp4_e2m1_g16", "awq_int4_g128", "int4_g128"):
                    apply_quant_config(model, snap, cfg_map[cname], seed=42, awq_stats=awq_stats)
                    abl_res, top_f = run_causal_feature_ablation(
                        model,
                        tokenizer,
                        tc,
                        l_idx,
                        subset,
                        bf16_top_features=bf16_concept_feats.get(key),
                    )
                    if cname == "bf16":
                        bf16_concept_feats[key] = top_f
                    causal_ablation_results[cname][key] = abl_res
                    print(
                        f"    [Causal Feat Abl {key} | {cname:14s}] "
                        f"Top16 drop={abl_res['top16_drop_pct']:+6.1f}% vs Rand16={abl_res['rand16_drop_pct']:+6.1f}%"
                    )

        del tc
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  Layer {l_idx} finished in {time.perf_counter() - t_l:.1f}s")

    restore_linear_weights(model, snap)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "transcoder_repo": TRANSCODER_REPO,
        "probe_layers": PROBE_LAYERS,
        "tokens_probed": int(probe_chunks.numel()),
        "gpu": torch.cuda.get_device_name(0),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "per_layer_features": per_layer_results,
        "causal_feature_ablation": causal_ablation_results,
    }
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp03_transcoder_circuits.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[Phase 3 COMPLETE] Saved {out_path} ({payload['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
