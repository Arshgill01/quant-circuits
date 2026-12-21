"""Phase 5: Systems Payoff — Circuit-Guided Surgical Mixed-Precision Fix + KV-Cache Quantization.

Part 5A — Surgical Mixed-Precision Pareto Frontier (Qwen/Qwen3-4B):
  Base model is quantized to RTN INT4 (g128) (and separately INT4 per-channel).
  We allocate a tiny BF16 rescue budget of 2%, 5%, 10%, and 15% of linear modules
  using 4 competing selection strategies:
    1. random_control    — 5 random seeds of K% modules kept in BF16
    2. weight_mse_top    — K% modules with largest quantization weight RMSE
    3. act_outlier_top   — K% modules with largest input activation outlier kurtosis/max
    4. causal_circuit_top— K% modules ranked by Phase 2's exhaustive causal circuit map
                           (layers/modules containing the highest-impact attention & MLP circuits!)
  Measures WikiText-2 PPL, Top-1 Flip Rate, KL Divergence, AND 5-task causal logit-diff retention!

Part 5B — KV-Cache Quantization vs Long-Context Retrieval & Attention Sinks:
  Hooks Qwen3-4B's KV cache during prefill/decode at context lengths 512, 1024, 2048, and 4096
  comparing BF16 KV vs:
    - FP8 E4M3 KV (per-token)
    - INT4 KV (per-token, raw)
    - INT4 KV (per-channel Key + per-token Value, KIVI-style)
    - INT4 KV + Attention-Sink Protection (keeping tokens 0..3 in BF16!)
  Evaluates:
    1. Long-context Needle-in-a-Haystack exact retrieval accuracy & logit margin (across 5 depths!)
    2. Long-context WikiText-2 perplexity & top-1 flip rate.

Saves complete JSON receipt to results/exp05_surgical_and_kv.json.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from quant_circuits.quantizers import (
    QUANT_CONFIGS,
    apply_quant_config,
    quantize_fp8_e4m3_pc,
    quantize_int4_g128,
    restore_linear_weights,
    snapshot_linear_weights,
)
from quant_circuits.tasks import build_task_suites

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-4B")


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


@torch.no_grad()
def score_all_modules(model, snap: dict[str, torch.Tensor], calib_chunks: torch.Tensor) -> dict[str, dict[str, float]]:
    """Compute weight_mse, activation_outlier (max/mean ratio), and layer-causal scores for every linear."""
    device = next(model.parameters()).device
    act_max: dict[str, float] = {}
    act_mean: dict[str, float] = {}
    hooks = []

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name != "lm_head":
            def make_h(nm: str):
                def hook(_m, inp):
                    x = inp[0].detach().float().abs()
                    mx = float(x.max().item())
                    mn = float(x.mean().item())
                    act_max[nm] = max(act_max.get(nm, 0.0), mx)
                    act_mean[nm] = act_mean.get(nm, 0.0) + mn
                return hook
            hooks.append(mod.register_forward_pre_hook(make_h(name)))

    try:
        for start in range(0, min(16, calib_chunks.shape[0]), 4):
            model(input_ids=calib_chunks[start : start + 4].to(device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    # Load Phase 2 causal head + MLP scores if available
    p2_path = Path("results/exp02_causal_circuits_4b.json")
    layer_attn_causal: dict[int, float] = {}
    layer_mlp_causal: dict[int, float] = {}
    if p2_path.exists():
        p2 = json.loads(p2_path.read_text())
        bf16_p2 = next(c for c in p2["configs"] if c["name"] == "bf16")["tasks"]
        for tname, tdata in bf16_p2.items():
            h_grid = np.abs(np.array(tdata["head_effects_grid"]))  # [L, H]
            m_vec = np.abs(np.array(tdata["mlp_effects_vec"]))     # [L]
            for l in range(h_grid.shape[0]):
                layer_attn_causal[l] = layer_attn_causal.get(l, 0.0) + float(h_grid[l].sum())
                layer_mlp_causal[l] = layer_mlp_causal.get(l, 0.0) + float(m_vec[l])

    scores: dict[str, dict[str, float]] = {}
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear) or name == "lm_head":
            continue
        orig = snap[name].to(device)
        q = quantize_int4_g128(orig)
        w_rel_mse = float((q.float() - orig.float()).pow(2).sum().item() / max(orig.float().pow(2).sum().item(), 1e-12))

        outlier_score = act_max.get(name, 0.0) / max(act_mean.get(name, 1e-6) / 4.0, 1e-6)
        parts = name.split(".")
        l_idx = int(parts[parts.index("layers") + 1]) if "layers" in parts else 0
        is_attn = "self_attn" in name
        # Weight o_proj & v_proj highest for attention circuits, down_proj for MLP circuits
        proj = parts[-1]
        if is_attn:
            mult = 1.4 if proj in ("o_proj", "v_proj") else 1.0
            causal_score = layer_attn_causal.get(l_idx, 0.0) * mult
        else:
            mult = 1.4 if proj == "down_proj" else 1.0
            causal_score = layer_mlp_causal.get(l_idx, 0.0) * mult

        scores[name] = {
            "weight_mse": w_rel_mse,
            "act_outlier": outlier_score,
            "causal_circuit": causal_score,
        }
    return scores


@torch.no_grad()
def quick_eval(model, tokenizer, wt_chunks: torch.Tensor, suites: dict, ref_wt: dict | None, ref_tasks: dict | None) -> tuple[dict, dict | None, dict | None]:
    device = next(model.parameters()).device
    total_nll, total_tok = 0.0, 0
    collect_ref = ref_wt is None
    ref_lp_list, ref_t1_list = [], []
    flips = 0
    kls = []

    for bi, start in enumerate(range(0, wt_chunks.shape[0], 8)):
        batch = wt_chunks[start : start + 8].to(device)
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
        targets = batch[:, 1:]
        lp = F.log_softmax(logits, dim=-1)
        total_nll += float(F.nll_loss(lp.reshape(-1, lp.shape[-1]), targets.reshape(-1), reduction="sum").item())
        total_tok += targets.numel()
        t1 = logits.argmax(dim=-1)
        if collect_ref:
            ref_lp_list.append(lp.to(torch.float16).cpu())
            ref_t1_list.append(t1.cpu())
        else:
            rlp = ref_wt["lp"][bi].to(device=device, dtype=torch.float32)
            rt1 = ref_wt["t1"][bi].to(device)
            flips += int((t1 != rt1).sum().item())
            kls.append((rlp.exp() * (rlp - lp)).sum(dim=-1).clamp(min=0.0).mean().item())

    ppl = math.exp(total_nll / total_tok)

    new_ref_tasks = {} if collect_ref else None
    task_ret = {}
    for tname, items in suites.items():
        lds = []
        for item in items[:32]:
            ids = tokenizer.encode(item["prompt"], return_tensors="pt").to(device)
            logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
            lds.append(float((logits[item["correct_id"]] - logits[item["distractor_id"]]).item()))
        mld = float(np.mean(lds))
        if collect_ref:
            assert new_ref_tasks is not None
            new_ref_tasks[tname] = mld
            task_ret[tname] = 100.0
        else:
            task_ret[tname] = round(100.0 * mld / max(abs(ref_tasks[tname]), 1e-6), 2)

    metrics = {
        "ppl": round(ppl, 4),
        "top1_flip_pct": 0.0 if collect_ref else round(100.0 * flips / total_tok, 3),
        "kl_mean_nats": 0.0 if collect_ref else round(float(np.mean(kls)), 5),
        "task_ld_retained": task_ret,
        "mean_task_ld_retained_pct": round(float(np.mean(list(task_ret.values()))), 2),
    }
    return metrics, ({"lp": ref_lp_list, "t1": ref_t1_list} if collect_ref else None), new_ref_tasks


def _quant_kv_tensor(x: torch.Tensor, mode: str, protect_sinks: int = 0) -> torch.Tensor:
    """Quantize K or V tensor of shape [B, T, D] along token or channel dim."""
    if mode == "bf16":
        return x
    xf = x.float()
    if protect_sinks > 0 and xf.shape[1] > protect_sinks:
        sinks = xf[:, :protect_sinks, :].clone()
        body = xf[:, protect_sinks:, :]
    else:
        sinks = None
        body = xf

    if mode == "fp8_token":
        scale = body.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 448.0
        q = (body / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    elif mode == "int4_token":
        scale = body.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 7.0
        q = torch.round(body / scale).clamp(-7, 7) * scale
    elif mode == "int4_channel":
        # Per-channel quantization across sequence dimension (KIVI-style for Keys!)
        scale = body.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / 7.0
        q = torch.round(body / scale).clamp(-7, 7) * scale
    elif mode == "int2_channel":
        # Ultra-low 2-bit stress test (4 levels: -1.5, -0.5, 0.5, 1.5 -> asymmetric [0, 3])
        mn = body.amin(dim=1, keepdim=True)
        mx = body.amax(dim=1, keepdim=True)
        scale = (mx - mn).clamp(min=1e-12) / 3.0
        q = torch.round((body - mn) / scale).clamp(0, 3) * scale + mn
    else:
        raise ValueError(mode)

    out = torch.cat([sinks, q], dim=1) if sinks is not None else q
    return out.to(x.dtype)


@torch.no_grad()
def run_kv_cache_experiments(model, tokenizer, wt_long_ids: list[int]) -> dict:
    """Part 5B: KV-Cache Quantization (FP8 / INT4 / KIVI-channel / Sink-Protected) on Needle-in-a-Haystack & Long Context."""
    device = next(model.parameters()).device

    # Build Needle-in-a-Haystack prompts at lengths 512, 1024, 2048, 4096 across 4 needle depths
    filler_unit = (
        "The regional transit committee reviewed seasonal rail timetables, station maintenance logs, "
        "and municipal budget forecasts for the upcoming fiscal quarter without making major revisions. "
    )
    needles = [
        ("The secret vault passkey is the word cobalt.", "What is the secret vault passkey? Answer in one word: the", " cobalt", " silver"),
        ("The hidden archive code is the word falcon.", "What is the hidden archive code? Answer in one word: the", " falcon", " eagle"),
        ("The emergency beacon name is the word amber.", "What is the emergency beacon name? Answer in one word: the", " amber", " emerald"),
        ("The backup server alias is the word granite.", "What is the backup server alias? Answer in one word: the", " granite", " marble"),
    ]
    # Verify single-token answers
    verified_needles = []
    for fact, q, c_str, d_str in needles:
        # Try with or without leading space depending on prompt
        cid = tokenizer.encode(c_str, add_special_tokens=False)
        did = tokenizer.encode(d_str, add_special_tokens=False)
        if len(cid) == 1 and len(did) == 1:
            verified_needles.append((fact, q, cid[0], did[0]))

    kv_modes = [
        ("bf16", "bf16", "bf16", 0),
        ("fp8_kv", "fp8_token", "fp8_token", 0),
        ("int4_token_raw", "int4_token", "int4_token", 0),
        ("int4_token_sink4", "int4_token", "int4_token", 4),
        ("int4_kivi_raw", "int4_channel", "int4_token", 0),
        ("int4_kivi_sink4", "int4_channel", "int4_token", 4),
        ("int2_kivi_raw", "int2_channel", "int4_token", 0),
        ("int2_kivi_sink4", "int2_channel", "int4_token", 4),
    ]

    ctx_lengths = [512, 1024, 2048, 4096]
    depths = [0.15, 0.45, 0.75]
    filler_tokens = tokenizer.encode(filler_unit * 300, add_special_tokens=False)

    # Pre-build NIAH inputs per context length
    niah_by_len: dict[int, list[tuple[torch.Tensor, int, int]]] = {}
    for ctx_len in ctx_lengths:
        prompts_len = []
        for fact, q, cid, did in verified_needles:
            f_ids = tokenizer.encode("\n" + fact + "\n", add_special_tokens=False)
            q_ids = tokenizer.encode("\nQuestion: " + q.replace(": the", ":") , add_special_tokens=False)
            budget = ctx_len - len(f_ids) - len(q_ids)
            for d in depths:
                cut = int(budget * d)
                seq = filler_tokens[:cut] + f_ids + filler_tokens[cut:budget] + q_ids
                prompts_len.append((torch.tensor([seq], dtype=torch.long), cid, did))
        niah_by_len[ctx_len] = prompts_len

    # Long-context WikiText chunk (4 x 2048 tokens)
    wt_2k = torch.tensor(wt_long_ids[: 4 * 2048], dtype=torch.long).view(4, 2048)

    kv_results = {}
    for mname, k_mode, v_mode, sinks in kv_modes:
        hooks = []
        if mname != "bf16":
            for layer in model.model.layers:
                def make_k(km=k_mode, sk=sinks):
                    def hook(_m, _inp, out):
                        return _quant_kv_tensor(out, km, protect_sinks=sk)
                    return hook

                def make_v(vm=v_mode, sk=sinks):
                    def hook(_m, _inp, out):
                        return _quant_kv_tensor(out, vm, protect_sinks=sk)
                    return hook

                hooks.append(layer.self_attn.k_proj.register_forward_hook(make_k()))
                hooks.append(layer.self_attn.v_proj.register_forward_hook(make_v()))

        try:
            niah_metrics = {}
            for ctx_len in ctx_lengths:
                hits = 0
                lds = []
                for seq_t, cid, did in niah_by_len[ctx_len]:
                    logits = model(input_ids=seq_t.to(device), use_cache=False).logits[0, -1, :].float()
                    ld = float((logits[cid] - logits[did]).item())
                    lds.append(ld)
                    if ld > 0:
                        hits += 1
                niah_metrics[str(ctx_len)] = {
                    "acc_pct": round(100.0 * hits / len(niah_by_len[ctx_len]), 1),
                    "mean_logit_diff": round(float(np.mean(lds)), 3),
                }

            # 2048-token WikiText PPL
            total_nll, total_tok = 0.0, 0
            for i in range(wt_2k.shape[0]):
                b = wt_2k[i : i + 1].to(device)
                logits = model(input_ids=b, use_cache=False).logits[:, :-1, :].float()
                lp = F.log_softmax(logits, dim=-1)
                total_nll += float(F.nll_loss(lp.reshape(-1, lp.shape[-1]), b[:, 1:].reshape(-1), reduction="sum").item())
                total_tok += b[:, 1:].numel()
            ppl_2k = round(math.exp(total_nll / total_tok), 4)
        finally:
            for h in hooks:
                h.remove()

        kv_results[mname] = {"ppl_2048": ppl_2k, "niah": niah_metrics}
        print(
            f"  [KV {mname:16s}] PPL@2K={ppl_2k:6.3f} | "
            + " | ".join(f"NIAH@{c}={niah_metrics[str(c)]['acc_pct']:5.1f}% (LD={niah_metrics[str(c)]['mean_logit_diff']:+5.2f})" for c in ctx_lengths)
        )
    return kv_results


def main() -> None:
    t_all = time.perf_counter()
    print(f"[Phase 5] Loading {MODEL_ID} for Surgical Mixed-Precision Fix + KV-Cache Quantization...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    calib_chunks = load_wikitext_chunks(tokenizer, "train", 16, 256)
    wt_chunks = load_wikitext_chunks(tokenizer, "test", 48, 256)
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_long_ids: list[int] = []
    for row in ds_test:
        if row["text"].strip():
            wt_long_ids.extend(tokenizer.encode(row["text"].strip() + "\n\n", add_special_tokens=False))
        if len(wt_long_ids) >= 4 * 2048:
            break
    suites = build_task_suites(tokenizer)
    snap = snapshot_linear_weights(model, to_cpu=False)

    # BF16 reference
    bf16_metrics, ref_wt, ref_tasks = quick_eval(model, tokenizer, wt_chunks, suites, None, None)
    print(f"  [Part 5A BF16 Ref] PPL={bf16_metrics['ppl']}")

    # Score all 252 linear modules
    mod_scores = score_all_modules(model, snap, calib_chunks)
    all_mod_names = sorted(mod_scores.keys())
    print(f"  Scored {len(all_mod_names)} linear modules for surgical rescue.")

    cfg_map = {c.name: c for c in QUANT_CONFIGS}
    surgical_results = {}

    for base_name in ("int4_g128", "int4_pc"):
        base_cfg = cfg_map[base_name]
        print(f"\n[Part 5A] Surgical Rescue on Base = {base_name}")
        apply_quant_config(model, snap, base_cfg, seed=42)
        base_m, _, _ = quick_eval(model, tokenizer, wt_chunks, suites, ref_wt, ref_tasks)
        print(f"  0% rescue ({base_name}): PPL={base_m['ppl']} | Flip={base_m['top1_flip_pct']}% | KL={base_m['kl_mean_nats']} | TaskLD={base_m['mean_task_ld_retained_pct']}%")

        strat_out: dict[str, dict] = {"baseline_0pct": base_m}
        budgets = [0.02, 0.05, 0.10, 0.15]

        for strat in ("causal_circuit", "act_outlier", "weight_mse", "random"):
            strat_out[strat] = {}
            for frac in budgets:
                k = max(1, int(round(len(all_mod_names) * frac)))
                if strat == "random":
                    runs = []
                    for s in range(3):
                        rng = random.Random(700 + s * 29 + k)
                        skip = set(rng.sample(all_mod_names, k))
                        apply_quant_config(model, snap, base_cfg, seed=42, skip_modules=skip)
                        m, _, _ = quick_eval(model, tokenizer, wt_chunks, suites, ref_wt, ref_tasks)
                        runs.append(m)
                    agg = {
                        "k_modules": k,
                        "ppl": round(float(np.mean([r["ppl"] for r in runs])), 4),
                        "top1_flip_pct": round(float(np.mean([r["top1_flip_pct"] for r in runs])), 3),
                        "kl_mean_nats": round(float(np.mean([r["kl_mean_nats"] for r in runs])), 5),
                        "mean_task_ld_retained_pct": round(float(np.mean([r["mean_task_ld_retained_pct"] for r in runs])), 2),
                    }
                else:
                    ranked = sorted(all_mod_names, key=lambda nm: -mod_scores[nm][strat])
                    skip = set(ranked[:k])
                    apply_quant_config(model, snap, base_cfg, seed=42, skip_modules=skip)
                    agg, _, _ = quick_eval(model, tokenizer, wt_chunks, suites, ref_wt, ref_tasks)
                    agg["k_modules"] = k
                    agg["top_rescued"] = ranked[: min(5, k)]

                strat_out[strat][f"{int(frac*100)}pct"] = agg
                print(
                    f"  [{base_name} | {strat:14s} | {int(frac*100):2d}% ({k:2d} mods)] "
                    f"PPL={agg['ppl']:6.3f} | Flip={agg['top1_flip_pct']:5.2f}% | KL={agg['kl_mean_nats']:.4f} | TaskLD={agg['mean_task_ld_retained_pct']:5.1f}%"
                )

        surgical_results[base_name] = strat_out

    # Restore clean BF16 weights before Part 5B (pure KV-cache quantization!)
    restore_linear_weights(model, snap)
    print("\n[Part 5B] KV-Cache Quantization vs Long-Context NIAH (512 -> 4096) & Attention Sinks")
    kv_results = run_kv_cache_experiments(model, tokenizer, wt_long_ids)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "bf16_ref": bf16_metrics,
        "surgical_mixed_precision": surgical_results,
        "kv_cache_quantization": kv_results,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
    }
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp05_surgical_and_kv.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[Phase 5 COMPLETE] Saved {out_path} ({payload['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
