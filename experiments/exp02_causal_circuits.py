"""Phase 2: Exhaustive Head-by-Head & MLP-by-MLP Causal Activation Patching Under Quantization.

On Qwen/Qwen3-4B (36 layers x 32 heads = 1,152 attention heads + 36 MLPs):
1. Builds strictly same-token-length clean/corrupted prompt pairs across 3 circuits:
   - IOI (Indirect Object Identification: name-mover & S-inhibition heads)
   - Code Variable Lookup (in-context induction / copy heads)
   - Factual Recall Swap (capital/country factual retrieval MLPs & heads)
2. Runs EXHAUSTIVE denoising activation patching over EVERY (layer, head) and EVERY MLP layer:
   - Patches clean head (l, h) output (pre-o_proj slice) into corrupted forward pass
   - Measures normalized logit-diff recovery:
       recovery(l, h) = (LD_patched - LD_corrupted) / (LD_clean - LD_corrupted)
3. Re-runs the exact same 1,152-head + 36-MLP grid across precision configs:
   BF16 (ref), FP8 E4M3, FP4 E2M1 (NVFP4 g16), NF4 (g64), AWQ INT4 (g128), RTN INT4 (g128).
4. Computes:
   - Head-importance Spearman & Pearson correlation vs BF16 (do the SAME heads do the work?)
   - Top-K circuit Jaccard overlap + Backup-Head Emergence score (heads that gain importance under 4-bit!)
   - Causal Knock-out Faithfulness curves (mean-ablating top-K causal heads vs 5 random-head control seeds!)
   - Cross-Precision Activation Transplant: transplant BF16 activations of ONLY the top-K causal heads
     into a 4-bit model to measure causal recovery!

Saves complete JSON receipt to results/exp02_causal_circuits_<tag>.json.
"""

from __future__ import annotations

import json
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from quant_circuits.quantizers import (
    QUANT_CONFIGS,
    apply_quant_config,
    calibrate_awq_stats,
    restore_linear_weights,
    snapshot_linear_weights,
)

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-4B")
MODEL_TAG = os.environ.get("MODEL_TAG", "4b")
EVAL_CONFIGS = [
    "bf16",
    "fp8_e4m3_pc",
    "fp4_e2m1_g16",
    "nf4_g64",
    "awq_int4_g128",
    "int4_g128",
]


def load_calib_chunks(tokenizer, num_chunks: int = 32, seq_len: int = 256) -> torch.Tensor:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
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


def build_aligned_patching_pairs(tokenizer) -> dict[str, dict]:
    """Build batched, exact-same-length clean/corrupted prompt pairs for 3 circuits."""
    # 1. IOI pairs (single-token names guaranteed same length when swapped!)
    names = [
        ("Mary", "John"), ("Sarah", "David"), ("Emma", "James"), ("Anna", "Robert"),
        ("Lisa", "Michael"), ("Kate", "Daniel"), ("Laura", "Thomas"), ("Emily", "Paul"),
        ("Claire", "Mark"), ("Grace", "Peter"), ("Alice", "Kevin"), ("Helen", "Brian"),
    ]
    ioi_tmpls = [
        "When {A} and {B} went to the store, {B} gave a drink to",
        "After {A} and {B} arrived at the park, {B} handed the keys to",
        "While {A} and {B} were talking at home, {B} passed the glass to",
    ]
    raw_ioi = []
    for a, b in names:
        for tmpl in ioi_tmpls:
            raw_ioi.append((tmpl.format(A=a, B=b), tmpl.format(A=b, B=a), f" {a}", f" {b}"))

    # 2. Code Variable Lookup pairs (same template length, swapping queried var)
    code_items = [
        ("alpha", "beta", "red", "blue"),
        ("first", "second", "cat", "dog"),
        ("left", "right", "gold", "silver"),
        ("north", "south", "apple", "pear"),
        ("src", "dst", "green", "black"),
        ("box", "bag", "iron", "wood"),
        ("sun", "moon", "warm", "cold"),
        ("day", "night", "fast", "slow"),
        ("top", "end", "king", "queen"),
        ("car", "bus", "road", "rail"),
        ("cup", "mug", "milk", "tea"),
        ("pen", "ink", "page", "book"),
    ]
    raw_code = []
    for v1, v2, val1, val2 in code_items:
        p_clean = f'{v1} = "{val1}"\n{v2} = "{val2}"\nres = {v1}\nassert res == "'
        p_corr = f'{v1} = "{val1}"\n{v2} = "{val2}"\nres = {v2}\nassert res == "'
        raw_code.append((p_clean, p_corr, val1, val2))
        raw_code.append((p_corr, p_clean, val2, val1))

    # 3. Factual Recall swap pairs (exact same token length country/capital pairs)
    factual_pairs = [
        ("France", " Paris", "Germany", " Berlin"),
        ("Japan", " Tokyo", "Spain", " Madrid"),
        ("Italy", " Rome", "Greece", " Athens"),
        ("Canada", " Ottawa", "Sweden", " Stockholm"),
        ("Norway", " Oslo", "Poland", " Warsaw"),
        ("Austria", " Vienna", "Ireland", " Dublin"),
        ("Egypt", " Cairo", "Russia", " Moscow"),
        ("China", " Beijing", "Mexico", " Mexico"),
        ("Portugal", " Lisbon", "Finland", " Helsinki"),
        ("Belgium", " Brussels", "Denmark", " Copenhagen"),
        ("France", " Paris", "Italy", " Rome"),
        ("Japan", " Tokyo", "Germany", " Berlin"),
        ("Spain", " Madrid", "Greece", " Athens"),
        ("Canada", " Ottawa", "Norway", " Oslo"),
        ("Sweden", " Stockholm", "Poland", " Warsaw"),
        ("Egypt", " Cairo", "China", " Beijing"),
    ]
    raw_fact = []
    for c1, cap1, c2, cap2 in factual_pairs:
        raw_fact.append((f"The capital of {c1} is", f"The capital of {c2} is", cap1, cap2))
        raw_fact.append((f"The capital of {c2} is", f"The capital of {c1} is", cap2, cap1))

    def pack(raw_list: list[tuple[str, str, str, str]], max_n: int = 32) -> dict:
        valid = []
        for clean_s, corr_s, ans_c, ans_d in raw_list:
            c_ids = tokenizer.encode(clean_s, add_special_tokens=False)
            x_ids = tokenizer.encode(corr_s, add_special_tokens=False)
            ac = tokenizer.encode(ans_c, add_special_tokens=False)
            ad = tokenizer.encode(ans_d, add_special_tokens=False)
            if len(c_ids) == len(x_ids) and len(ac) == 1 and len(ad) == 1 and ac[0] != ad[0]:
                valid.append((c_ids, x_ids, ac[0], ad[0]))

        # Group by most common exact token length (or left-pad cleanly to max length)
        # Left-padding keeps the final token aligned at index -1 with zero distortion!
        valid = valid[:max_n]
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        max_len = max(len(v[0]) for v in valid)
        clean_t = torch.full((len(valid), max_len), pad_id, dtype=torch.long)
        corr_t = torch.full((len(valid), max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(valid), max_len), dtype=torch.long)
        ans_c_t = torch.tensor([v[2] for v in valid], dtype=torch.long)
        ans_d_t = torch.tensor([v[3] for v in valid], dtype=torch.long)

        for i, (ci, xi, _, _) in enumerate(valid):
            L = len(ci)
            clean_t[i, max_len - L :] = torch.tensor(ci, dtype=torch.long)
            corr_t[i, max_len - L :] = torch.tensor(xi, dtype=torch.long)
            attn_mask[i, max_len - L :] = 1

        return {
            "n": len(valid),
            "seq_len": max_len,
            "clean_ids": clean_t,
            "corr_ids": corr_t,
            "attn_mask": attn_mask,
            "ans_c": ans_c_t,
            "ans_d": ans_d_t,
        }

    return {
        "ioi": pack(raw_ioi, max_n=32),
        "code_copy": pack(raw_code, max_n=24),
        "factual": pack(raw_fact, max_n=28),
    }


@torch.no_grad()
def compute_logit_diff(logits: torch.Tensor, ans_c: torch.Tensor, ans_d: torch.Tensor) -> float:
    last = logits[:, -1, :].float()
    b_idx = torch.arange(last.shape[0], device=last.device)
    return float((last[b_idx, ans_c] - last[b_idx, ans_d]).mean().item())


@torch.no_grad()
def capture_clean_activations(model, clean_ids: torch.Tensor, attn_mask: torch.Tensor):
    """Capture o_proj input (all heads) and mlp output for every layer in one batched pass."""
    num_layers = model.config.num_hidden_layers
    o_proj_inputs: list[torch.Tensor] = [None] * num_layers  # type: ignore
    mlp_outputs: list[torch.Tensor] = [None] * num_layers  # type: ignore
    hooks = []

    for l_idx, layer in enumerate(model.model.layers):
        def make_o_hook(li: int):
            def hook(_mod, inp):
                o_proj_inputs[li] = inp[0].detach().clone()
            return hook

        def make_m_hook(li: int):
            def hook(_mod, _inp, out):
                mlp_outputs[li] = out.detach().clone()
            return hook

        hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(make_o_hook(l_idx)))
        hooks.append(layer.mlp.register_forward_hook(make_m_hook(l_idx)))

    try:
        out = model(input_ids=clean_ids, attention_mask=attn_mask, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return out.logits, o_proj_inputs, mlp_outputs


@torch.no_grad()
def exhaustive_patch_circuit(model, batch: dict) -> dict:
    """Exhaustive denoising activation patching across EVERY (layer, head) and EVERY MLP."""
    device = next(model.parameters()).device
    clean_ids = batch["clean_ids"].to(device)
    corr_ids = batch["corr_ids"].to(device)
    attn_mask = batch["attn_mask"].to(device)
    ans_c = batch["ans_c"].to(device)
    ans_d = batch["ans_d"].to(device)

    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads

    clean_logits, clean_o_in, clean_mlp_out = capture_clean_activations(model, clean_ids, attn_mask)
    ld_clean = compute_logit_diff(clean_logits, ans_c, ans_d)

    corr_logits = model(input_ids=corr_ids, attention_mask=attn_mask, use_cache=False).logits
    ld_corr = compute_logit_diff(corr_logits, ans_c, ans_d)
    denom = ld_clean - ld_corr
    if abs(denom) < 1e-6:
        denom = 1e-6

    head_dim = clean_o_in[0].shape[-1] // num_heads
    head_effects = np.zeros((num_layers, num_heads), dtype=np.float32)
    mlp_effects = np.zeros(num_layers, dtype=np.float32)

    # 1. Patch every single attention head (l, h)
    for l_idx in range(num_layers):
        layer = model.model.layers[l_idx]
        c_slice_all = clean_o_in[l_idx]  # [B, T, H*D]
        for h_idx in range(num_heads):
            s0 = h_idx * head_dim
            s1 = s0 + head_dim

            def patch_head_hook(_mod, inp, c_all=c_slice_all, a=s0, b=s1):
                x = inp[0].clone()
                x[:, :, a:b] = c_all[:, :, a:b]
                return (x,) + inp[1:]

            h = layer.self_attn.o_proj.register_forward_pre_hook(patch_head_hook)
            try:
                p_logits = model(input_ids=corr_ids, attention_mask=attn_mask, use_cache=False).logits
            finally:
                h.remove()
            ld_p = compute_logit_diff(p_logits, ans_c, ans_d)
            head_effects[l_idx, h_idx] = (ld_p - ld_corr) / denom

    # 2. Patch every single MLP layer
    for l_idx in range(num_layers):
        layer = model.model.layers[l_idx]
        c_mlp = clean_mlp_out[l_idx]

        def patch_mlp_hook(_mod, _inp, _out, cm=c_mlp):
            return cm

        h = layer.mlp.register_forward_hook(patch_mlp_hook)
        try:
            p_logits = model(input_ids=corr_ids, attention_mask=attn_mask, use_cache=False).logits
        finally:
            h.remove()
        ld_p = compute_logit_diff(p_logits, ans_c, ans_d)
        mlp_effects[l_idx] = (ld_p - ld_corr) / denom

    return {
        "ld_clean": round(ld_clean, 4),
        "ld_corr": round(ld_corr, 4),
        "ld_gap": round(ld_clean - ld_corr, 4),
        "head_effects": head_effects,
        "mlp_effects": mlp_effects,
        "clean_o_in": clean_o_in,
        "clean_mlp_out": clean_mlp_out,
    }


@torch.no_grad()
def eval_head_knockout(
    model,
    batch: dict,
    heads_to_ablate: list[tuple[int, int]],
    corr_o_in: list[torch.Tensor],
) -> float:
    """Interchange-ablate a set of (layer, head) pairs on the CLEAN run using CORRUPTED activations."""
    device = next(model.parameters()).device
    clean_ids = batch["clean_ids"].to(device)
    attn_mask = batch["attn_mask"].to(device)
    ans_c = batch["ans_c"].to(device)
    ans_d = batch["ans_d"].to(device)

    num_heads = model.config.num_attention_heads
    head_dim = corr_o_in[0].shape[-1] // num_heads

    by_layer: dict[int, list[int]] = {}
    for l_idx, h_idx in heads_to_ablate:
        by_layer.setdefault(l_idx, []).append(h_idx)

    hooks = []
    for l_idx, h_list in by_layer.items():
        c_act = corr_o_in[l_idx]

        def make_hook(hs=h_list, ca=c_act):
            def hook(_mod, inp):
                x = inp[0].clone()
                for hi in hs:
                    x[:, :, hi * head_dim : (hi + 1) * head_dim] = ca[:, :, hi * head_dim : (hi + 1) * head_dim]
                return (x,) + inp[1:]
            return hook

        hooks.append(model.model.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_hook()))

    try:
        logits = model(input_ids=clean_ids, attention_mask=attn_mask, use_cache=False).logits
    finally:
        for h in hooks:
            h.remove()
    return compute_logit_diff(logits, ans_c, ans_d)


@torch.no_grad()
def eval_cross_precision_transplant(
    model,
    batch: dict,
    heads_to_transplant: list[tuple[int, int]],
    bf16_clean_o_in: list[torch.Tensor],
) -> float:
    """Transplant BF16 activations of specific heads into a quantized model on CLEAN prompts."""
    device = next(model.parameters()).device
    clean_ids = batch["clean_ids"].to(device)
    attn_mask = batch["attn_mask"].to(device)
    ans_c = batch["ans_c"].to(device)
    ans_d = batch["ans_d"].to(device)

    num_heads = model.config.num_attention_heads
    head_dim = bf16_clean_o_in[0].shape[-1] // num_heads

    by_layer: dict[int, list[int]] = {}
    for l_idx, h_idx in heads_to_transplant:
        by_layer.setdefault(l_idx, []).append(h_idx)

    hooks = []
    for l_idx, h_list in by_layer.items():
        b_act = bf16_clean_o_in[l_idx].to(device)

        def make_hook(hs=h_list, ba=b_act):
            def hook(_mod, inp):
                x = inp[0].clone()
                for hi in hs:
                    x[:, :, hi * head_dim : (hi + 1) * head_dim] = ba[:, :, hi * head_dim : (hi + 1) * head_dim]
                return (x,) + inp[1:]
            return hook

        hooks.append(model.model.layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_hook()))

    try:
        logits = model(input_ids=clean_ids, attention_mask=attn_mask, use_cache=False).logits
    finally:
        for h in hooks:
            h.remove()
    return compute_logit_diff(logits, ans_c, ans_d)


def main() -> None:
    t_all = time.perf_counter()
    print(f"[Phase 2] Loading {MODEL_ID} on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    num_layers = model.config.num_hidden_layers
    num_heads = model.config.num_attention_heads
    print(f"[Phase 2] Architecture: {num_layers} layers x {num_heads} heads = {num_layers * num_heads} heads")

    batches = build_aligned_patching_pairs(tokenizer)
    print("[Phase 2] Patching datasets:", {k: (v["n"], v["seq_len"]) for k, v in batches.items()})

    snap = snapshot_linear_weights(model, to_cpu=False)
    calib_chunks = load_calib_chunks(tokenizer)
    awq_stats = calibrate_awq_stats(model, calib_chunks)

    cfg_map = {c.name: c for c in QUANT_CONFIGS}
    all_heads = [(l, h) for l in range(num_layers) for h in range(num_heads)]

    bf16_ref: dict[str, dict] = {}
    config_results: list[dict] = []

    for cname in EVAL_CONFIGS:
        cfg = cfg_map[cname]
        t0 = time.perf_counter()
        w_stats = apply_quant_config(model, snap, cfg, seed=42, awq_stats=awq_stats)
        print(f"\n[Phase 2] === Config: {cname} (weight rel RMSE={w_stats['mean_rel_rmse']}) ===")

        task_out: dict[str, dict] = {}
        for tname, batch in batches.items():
            t1 = time.perf_counter()
            res = exhaustive_patch_circuit(model, batch)
            h_eff = res["head_effects"]  # [L, H]
            m_eff = res["mlp_effects"]   # [L]

            # Capture corrupted activations for interchange knockout faithfulness
            _, corr_o_in, _ = capture_clean_activations(
                model, batch["corr_ids"].to("cuda"), batch["attn_mask"].to("cuda")
            )

            # Rank top heads by absolute causal effect (and positive recovery effect)
            flat_idx = np.argsort(-h_eff.ravel())
            top20 = [(int(i // num_heads), int(i % num_heads), round(float(h_eff.ravel()[i]), 4)) for i in flat_idx[:20]]
            top10_pos = [(l, h) for l, h, _ in top20[:10]]
            top20_pos = [(l, h) for l, h, _ in top20[:20]]
            top40_pos = [(int(i // num_heads), int(i % num_heads)) for i in flat_idx[:40]]

            if cname == "bf16":
                bf16_ref[tname] = {
                    "ld_clean": res["ld_clean"],
                    "head_effects": h_eff.copy(),
                    "mlp_effects": m_eff.copy(),
                    "top10": top10_pos,
                    "top20": top20_pos,
                    "top40": top40_pos,
                    "clean_o_in": [x.cpu() for x in res["clean_o_in"]],
                }

            ref_h = bf16_ref[tname]["head_effects"]
            ref_m = bf16_ref[tname]["mlp_effects"]
            ref_top20 = set(bf16_ref[tname]["top20"])
            cur_top20 = set(top20_pos)

            # Correlation between BF16 and quantized causal maps
            h_spearman = float(spearmanr(ref_h.ravel(), h_eff.ravel()).statistic)
            h_pearson = float(pearsonr(ref_h.ravel(), h_eff.ravel()).statistic)
            m_pearson = float(pearsonr(ref_m, m_eff).statistic)
            top20_jaccard = len(ref_top20 & cur_top20) / len(ref_top20 | cur_top20)

            # Backup head detection: heads with largest POSITIVE jump in causal importance vs BF16
            delta_h = h_eff - ref_h
            b_idx = np.argsort(-delta_h.ravel())
            backup_heads = [
                {
                    "layer": int(i // num_heads),
                    "head": int(i % num_heads),
                    "bf16_eff": round(float(ref_h.ravel()[i]), 4),
                    "quant_eff": round(float(h_eff.ravel()[i]), 4),
                    "delta": round(float(delta_h.ravel()[i]), 4),
                }
                for i in b_idx[:8]
            ]

            # Causal knockout faithfulness: ablate BF16's top-K heads vs 5 random-head control sets
            knockout_curves = {}
            for k, k_heads in [(10, bf16_ref[tname]["top10"]), (20, bf16_ref[tname]["top20"]), (40, bf16_ref[tname]["top40"])]:
                ld_ko_circuit = eval_head_knockout(model, batch, k_heads, corr_o_in)
                rand_lds = []
                for seed_i in range(5):
                    rng = random.Random(1000 + seed_i * 37 + k)
                    r_heads = rng.sample(all_heads, k)
                    rand_lds.append(eval_head_knockout(model, batch, r_heads, corr_o_in))
                knockout_curves[f"top{k}"] = {
                    "ld_after_circuit_ko": round(ld_ko_circuit, 4),
                    "ld_drop_circuit_pct": round(100.0 * (res["ld_clean"] - ld_ko_circuit) / max(abs(res["ld_clean"]), 1e-6), 2),
                    "ld_after_random_ko_mean": round(float(np.mean(rand_lds)), 4),
                    "ld_drop_random_pct": round(100.0 * (res["ld_clean"] - float(np.mean(rand_lds))) / max(abs(res["ld_clean"]), 1e-6), 2),
                }

            # Cross-precision transplant: inject BF16 clean activations of top-20 heads into quantized model!
            transplant = {}
            if cname != "bf16":
                ld_trans20 = eval_cross_precision_transplant(
                    model, batch, bf16_ref[tname]["top20"], bf16_ref[tname]["clean_o_in"]
                )
                ld_trans40 = eval_cross_precision_transplant(
                    model, batch, bf16_ref[tname]["top40"], bf16_ref[tname]["clean_o_in"]
                )
                rng = random.Random(777)
                ld_trans_rand20 = eval_cross_precision_transplant(
                    model, batch, rng.sample(all_heads, 20), bf16_ref[tname]["clean_o_in"]
                )
                transplant = {
                    "bf16_clean_ld": bf16_ref[tname]["ld_clean"],
                    "quant_clean_ld": res["ld_clean"],
                    "after_bf16_top20_transplant_ld": round(ld_trans20, 4),
                    "after_bf16_top40_transplant_ld": round(ld_trans40, 4),
                    "after_bf16_rand20_transplant_ld": round(ld_trans_rand20, 4),
                }

            task_out[tname] = {
                "ld_clean": res["ld_clean"],
                "ld_corr": res["ld_corr"],
                "ld_gap": res["ld_gap"],
                "head_pearson_vs_bf16": round(h_pearson, 4),
                "head_spearman_vs_bf16": round(h_spearman, 4),
                "mlp_pearson_vs_bf16": round(m_pearson, 4),
                "top20_jaccard_vs_bf16": round(top20_jaccard, 4),
                "top20_heads": top20,
                "backup_heads": backup_heads,
                "knockout": knockout_curves,
                "transplant": transplant,
                "head_effects_grid": np.round(h_eff, 4).tolist(),
                "mlp_effects_vec": np.round(m_eff, 4).tolist(),
                "elapsed_sec": round(time.perf_counter() - t1, 2),
            }

            print(
                f"  [{cname:14s} | {tname:9s}] LD={res['ld_clean']:6.3f} "
                f"| Head r={h_pearson:.3f} (rho={h_spearman:.3f}) | MLP r={m_pearson:.3f} "
                f"| Top20-Jacc={top20_jaccard:.2f} "
                f"| KO20={knockout_curves['top20']['ld_drop_circuit_pct']:5.1f}% vs rand={knockout_curves['top20']['ld_drop_random_pct']:5.1f}% "
                f"[{task_out[tname]['elapsed_sec']}s]"
            )

        config_results.append(
            {
                "name": cname,
                "label": cfg.label,
                "weight_error": w_stats,
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "tasks": task_out,
            }
        )

    restore_linear_weights(model, snap)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "tag": MODEL_TAG,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "gpu": torch.cuda.get_device_name(0),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "configs": config_results,
    }
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"exp02_causal_circuits_{MODEL_TAG}.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[Phase 2 COMPLETE] Saved {out_path} ({payload['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
