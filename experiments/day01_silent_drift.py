"""Day 1: Quantization 101 — Perplexity Looks Fine. What Silently Flipped?

Evaluates Qwen/Qwen3-4B across 10 precision configurations (BF16 reference,
FP8 E4M3, INT8, Blackwell FP4 E2M1 g16, NF4 g64, INT4 g32/g128/per-channel,
INT4 g128 + quantized lm_head ablation, and a matched-MSE Gaussian noise control).

Measures:
1. WikiText-2 Perplexity (PPL) & Delta-PPL (%)
2. Silent Next-Token Drift on the exact same 12,288 WikiText-2 tokens:
   - Top-1 argmax flip rate (%)
   - Top-5 candidate overlap (%)
   - Mean & P95 KL(P_bf16 || P_quant) in nats
   - High-confidence flip rate (tokens where P_bf16(top1) >= 0.80)
3. Clean single-token task suites (Factual Recall, IOI, Arithmetic):
   - Accuracy (%)
   - Mean logit difference (logit[correct] - logit[distractor]) & % retained vs BF16
   - Top-1 flip rate (%) vs BF16
4. Exact weight-space quantization RMSE per layer & per projection type.

Saves complete JSON receipt to results/day01_silent_drift.json.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from quant_circuits.quantizers import (
    QUANT_CONFIGS,
    apply_quant_config,
    restore_linear_weights,
    snapshot_linear_weights,
)
from quant_circuits.tasks import build_task_suites

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-4B")
NUM_CHUNKS = int(os.environ.get("NUM_CHUNKS", "48"))
SEQ_LEN = int(os.environ.get("SEQ_LEN", "256"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))


def load_wikitext_chunks(tokenizer, num_chunks: int, seq_len: int) -> torch.Tensor:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    ids = tokenizer.encode(text, add_special_tokens=False)
    needed = num_chunks * seq_len
    ids = ids[:needed]
    return torch.tensor(ids, dtype=torch.long).view(num_chunks, seq_len)


@torch.no_grad()
def eval_wikitext(
    model,
    chunks: torch.Tensor,
    tokenizer,
    ref_cache: dict | None = None,
) -> tuple[dict, dict | None]:
    """Run forward pass on WikiText-2 chunks, computing PPL and drift vs BF16 reference."""
    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0

    collect_ref = ref_cache is None
    if collect_ref:
        ref_log_probs_list = []
        ref_top1_list = []
        ref_top5_list = []
        ref_top1_prob_list = []

    kl_values = []
    top1_flips = 0
    high_conf_total = 0
    high_conf_flips = 0
    top5_overlap_sum = 0.0
    sample_flips: list[dict] = []

    num_chunks = chunks.shape[0]
    for b_idx, start in enumerate(range(0, num_chunks, BATCH_SIZE)):
        batch = chunks[start : start + BATCH_SIZE].to(device)
        out = model(input_ids=batch, use_cache=False)
        logits = out.logits[:, :-1, :].float()  # [B, T-1, V]
        targets = batch[:, 1:]  # [B, T-1]

        log_probs = F.log_softmax(logits, dim=-1)
        nll = F.nll_loss(
            log_probs.reshape(-1, log_probs.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        )
        total_nll += float(nll.item())
        n_tok = targets.numel()
        total_tokens += n_tok

        top5 = logits.topk(5, dim=-1).indices  # [B, T-1, 5]
        top1 = top5[..., 0]
        top1_prob = log_probs.gather(-1, top1.unsqueeze(-1)).squeeze(-1).exp()

        if collect_ref:
            # Keep compact reference on CPU (float16 log_probs for exact KL on 12K tokens)
            ref_log_probs_list.append(log_probs.to(torch.float16).cpu())
            ref_top1_list.append(top1.cpu())
            ref_top5_list.append(top5.cpu())
            ref_top1_prob_list.append(top1_prob.cpu())
        else:
            ref_lp = ref_cache["log_probs"][b_idx].to(device=device, dtype=torch.float32)
            ref_p = ref_lp.exp()
            ref_t1 = ref_cache["top1"][b_idx].to(device)
            ref_t5 = ref_cache["top5"][b_idx].to(device)
            ref_t1_p = ref_cache["top1_prob"][b_idx].to(device)

            # Exact KL(P_bf16 || P_quant) per token
            kl = (ref_p * (ref_lp - log_probs)).sum(dim=-1).clamp(min=0.0)
            kl_values.append(kl.reshape(-1).cpu())

            flipped = top1 != ref_t1
            top1_flips += int(flipped.sum().item())

            hc_mask = ref_t1_p >= 0.80
            high_conf_total += int(hc_mask.sum().item())
            high_conf_flips += int((flipped & hc_mask).sum().item())

            # Top-5 overlap fraction
            matches = (top5.unsqueeze(-1) == ref_t5.unsqueeze(-2)).any(dim=-1).float().mean(dim=-1)
            top5_overlap_sum += float(matches.sum().item())

            # Collect concrete high-confidence flip examples (first batch only)
            if b_idx == 0 and len(sample_flips) < 8:
                flip_coords = (flipped & (ref_t1_p >= 0.65)).nonzero(as_tuple=False)
                for coord in flip_coords[: 8 - len(sample_flips)]:
                    bi, ti = int(coord[0].item()), int(coord[1].item())
                    ctx_ids = batch[bi, max(0, ti - 10) : ti + 1].tolist()
                    sample_flips.append(
                        {
                            "context": tokenizer.decode(ctx_ids),
                            "bf16_tok": tokenizer.decode([int(ref_t1[bi, ti].item())]),
                            "bf16_prob": round(float(ref_t1_p[bi, ti].item()), 3),
                            "quant_tok": tokenizer.decode([int(top1[bi, ti].item())]),
                            "quant_prob": round(float(top1_prob[bi, ti].item()), 3),
                            "kl_nats": round(float(kl[bi, ti].item()), 4),
                        }
                    )

    ppl = math.exp(total_nll / total_tokens)
    metrics = {
        "tokens": total_tokens,
        "ppl": round(ppl, 4),
    }

    if collect_ref:
        metrics.update(
            {
                "top1_flip_pct": 0.0,
                "high_conf_flip_pct": 0.0,
                "high_conf_tokens": 0,
                "top5_overlap_pct": 100.0,
                "kl_mean_nats": 0.0,
                "kl_p95_nats": 0.0,
                "sample_flips": [],
            }
        )
        new_cache = {
            "log_probs": ref_log_probs_list,
            "top1": ref_top1_list,
            "top5": ref_top5_list,
            "top1_prob": ref_top1_prob_list,
        }
        return metrics, new_cache

    all_kl = torch.cat(kl_values)
    metrics.update(
        {
            "top1_flip_pct": round(100.0 * top1_flips / total_tokens, 3),
            "high_conf_flip_pct": round(
                100.0 * high_conf_flips / max(high_conf_total, 1), 3
            ),
            "high_conf_tokens": high_conf_total,
            "top5_overlap_pct": round(100.0 * top5_overlap_sum / total_tokens, 3),
            "kl_mean_nats": round(float(all_kl.mean().item()), 5),
            "kl_p95_nats": round(float(torch.quantile(all_kl, 0.95).item()), 5),
            "sample_flips": sample_flips,
        }
    )
    return metrics, None


@torch.no_grad()
def eval_tasks(
    model,
    tokenizer,
    suites: dict[str, list[dict]],
    ref_task_cache: dict | None = None,
) -> tuple[dict, dict | None]:
    """Evaluate single-token contrastive prompts (accuracy, logit diff, KL, flips)."""
    device = next(model.parameters()).device
    collect_ref = ref_task_cache is None
    new_cache: dict[str, dict] = {}
    out_metrics: dict[str, dict] = {}

    for task_name, items in suites.items():
        correct_count = 0
        logit_diffs = []
        top1_preds = []
        log_probs_list = []

        for item in items:
            ids = tokenizer.encode(item["prompt"], return_tensors="pt").to(device)
            logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            ld = float((logits[item["correct_id"]] - logits[item["distractor_id"]]).item())
            logit_diffs.append(ld)
            if ld > 0:
                correct_count += 1
            top1_preds.append(int(logits.argmax().item()))
            log_probs_list.append(lp.cpu())

        acc = 100.0 * correct_count / len(items)
        mean_ld = sum(logit_diffs) / len(logit_diffs)

        if collect_ref:
            new_cache[task_name] = {
                "mean_logit_diff": mean_ld,
                "top1": top1_preds,
                "log_probs": log_probs_list,
                "logit_diffs": logit_diffs,
            }
            out_metrics[task_name] = {
                "n": len(items),
                "acc_pct": round(acc, 2),
                "mean_logit_diff": round(mean_ld, 4),
                "logit_diff_retained_pct": 100.0,
                "top1_flip_pct": 0.0,
                "kl_mean_nats": 0.0,
            }
        else:
            ref = ref_task_cache[task_name]
            flips = sum(int(a != b) for a, b in zip(top1_preds, ref["top1"]))
            kls = []
            for lp_q, lp_ref in zip(log_probs_list, ref["log_probs"]):
                kl = float((lp_ref.exp() * (lp_ref - lp_q)).sum().clamp(min=0.0).item())
                kls.append(kl)
            retained = 100.0 * mean_ld / ref["mean_logit_diff"] if abs(ref["mean_logit_diff"]) > 1e-6 else 0.0
            out_metrics[task_name] = {
                "n": len(items),
                "acc_pct": round(acc, 2),
                "mean_logit_diff": round(mean_ld, 4),
                "logit_diff_retained_pct": round(retained, 2),
                "top1_flip_pct": round(100.0 * flips / len(items), 2),
                "kl_mean_nats": round(sum(kls) / len(kls), 5),
            }

    return out_metrics, (new_cache if collect_ref else None)


def main() -> None:
    t_start = time.perf_counter()
    print(f"[Day 1] Loading {MODEL_ID} in BF16 on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda",
    )
    model.eval()

    print("[Day 1] Preparing WikiText-2 chunks & contrastive task suites...")
    chunks = load_wikitext_chunks(tokenizer, NUM_CHUNKS, SEQ_LEN)
    suites = build_task_suites(tokenizer)
    print(
        f"[Day 1] WikiText-2: {chunks.shape[0]}x{chunks.shape[1]} tokens | "
        + ", ".join(f"{k}={len(v)}" for k, v in suites.items())
    )

    print("[Day 1] Snapshotting BF16 linear weights in VRAM...")
    snap = snapshot_linear_weights(model)
    print(f"[Day 1] Snapshotted {len(snap)} nn.Linear modules. VRAM used: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    results = []
    ref_wt_cache = None
    ref_task_cache = None
    ref_ppl = None

    for cfg in QUANT_CONFIGS:
        t0 = time.perf_counter()
        weight_stats = apply_quant_config(model, snap, cfg, seed=42)
        wt_metrics, new_wt_cache = eval_wikitext(model, chunks, tokenizer, ref_cache=ref_wt_cache)
        task_metrics, new_task_cache = eval_tasks(model, tokenizer, suites, ref_task_cache=ref_task_cache)

        if ref_wt_cache is None:
            ref_wt_cache = new_wt_cache
            ref_task_cache = new_task_cache
            ref_ppl = wt_metrics["ppl"]

        delta_ppl_pct = round(100.0 * (wt_metrics["ppl"] - ref_ppl) / ref_ppl, 3)
        wt_metrics["delta_ppl_pct"] = delta_ppl_pct
        elapsed = round(time.perf_counter() - t0, 2)

        row = {
            "name": cfg.name,
            "label": cfg.label,
            "bits_effective": cfg.bits_effective,
            "include_lm_head": cfg.include_lm_head,
            "elapsed_sec": elapsed,
            "weight_error": weight_stats,
            "wikitext2": wt_metrics,
            "tasks": task_metrics,
        }
        results.append(row)

        print(
            f"  {cfg.name:24s} | PPL={wt_metrics['ppl']:6.3f} ({delta_ppl_pct:+6.2f}%) "
            f"| Flip={wt_metrics['top1_flip_pct']:5.2f}% | HC-Flip={wt_metrics['high_conf_flip_pct']:5.2f}% "
            f"| KL={wt_metrics['kl_mean_nats']:.4f} "
            f"| Fact={task_metrics['factual']['acc_pct']:5.1f}% (LD {task_metrics['factual']['logit_diff_retained_pct']:5.1f}%) "
            f"| IOI={task_metrics['ioi']['acc_pct']:5.1f}% (LD {task_metrics['ioi']['logit_diff_retained_pct']:5.1f}%) "
            f"| Arith={task_metrics['arithmetic']['acc_pct']:5.1f}% (LD {task_metrics['arithmetic']['logit_diff_retained_pct']:5.1f}%) "
            f"[{elapsed}s]"
        )

    # Integrity check: restore BF16 and verify exact determinism (KL=0, Flip=0)
    restore_linear_weights(model, snap)
    wt_check, _ = eval_wikitext(model, chunks[:BATCH_SIZE], tokenizer, ref_cache={
        k: v[:1] for k, v in ref_wt_cache.items()
    })
    print(
        f"[Integrity Check] Restored BF16 determinism: "
        f"top1_flip={wt_check['top1_flip_pct']}%, kl={wt_check['kl_mean_nats']}"
    )

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "gpu": torch.cuda.get_device_name(0),
        "wikitext_shape": [NUM_CHUNKS, SEQ_LEN],
        "task_counts": {k: len(v) for k, v in suites.items()},
        "total_elapsed_sec": round(time.perf_counter() - t_start, 2),
        "integrity_check": {
            "restored_bf16_flip_pct": wt_check["top1_flip_pct"],
            "restored_bf16_kl_nats": wt_check["kl_mean_nats"],
        },
        "configs": results,
    }

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "day01_silent_drift.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[Day 1] Saved full receipt to {out_path} ({payload['total_elapsed_sec']}s total)")


if __name__ == "__main__":
    main()
