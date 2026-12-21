"""Phase 1: Multi-Scale Quantization Scaling Laws (0.6B -> 8B) + Residual Stream & Logit Lens.

Part 1A (Scaling Laws):
  Evaluates Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, and Qwen3-8B across 10 quantization
  configs (including real train-split calibrated AWQ INT4 g128, asymmetric RTN INT4,
  Blackwell FP4 E2M1 g16, NF4 g64, FP8 E4M3, INT8, per-channel INT4, and matched-RMSE
  Gaussian noise control) on:
    - 24,576 WikiText-2 test tokens (PPL, Top-1 Flip, High-Conf Flip, KL mean & P95)
    - 5 verified mechanistic task suites (~250+ prompts): Factual, IOI, Arithmetic,
      Multi-Hop Reasoning, and Code Variable Induction.

Part 1B (Residual Stream Drift & Layer-by-Layer Logit Lens on 4B & 8B):
  Hooks every transformer layer l = 0..L-1 to measure:
    - Residual stream cosine similarity & relative L2 drift vs BF16
    - Logit Lens trajectory (layer-by-layer logit_diff[correct - distractor]) per task
    - Layer-by-layer Logit Lens KL divergence vs BF16
  Reveals the exact layers where quantization error enters, amplifies, or self-corrects,
  and explains anomalies like NVFP4's arithmetic drop & NF4's IOI margin spike.

Checkpoints per-model JSON to results/exp01_<tag>.json so progress is always preserved.
"""

from __future__ import annotations

import gc
import json
import math
import os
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
    calibrate_awq_stats,
    restore_linear_weights,
    snapshot_linear_weights,
)
from quant_circuits.tasks import build_task_suites

MODELS = [
    ("0.6b", "Qwen/Qwen3-0.6B"),
    ("1.7b", "Qwen/Qwen3-1.7B"),
    ("4b", "Qwen/Qwen3-4B"),
    ("8b", "Qwen/Qwen3-8B"),
]
LENS_MODELS = {"4b", "8b"}
LENS_CONFIGS = {
    "bf16",
    "int8_pc",
    "fp8_e4m3_pc",
    "fp4_e2m1_g16",
    "nf4_g64",
    "awq_int4_g128",
    "int4_asym_g128",
    "int4_g128",
    "noise_matched_int4_g128",
}

CALIB_CHUNKS = 32   # 8,192 tokens from WikiText-2 TRAIN (zero leakage)
TEST_CHUNKS = 96    # 24,576 tokens from WikiText-2 TEST
SEQ_LEN = 256
BATCH_SIZE = 8


def load_wikitext_split(tokenizer, split: str, num_chunks: int, seq_len: int) -> torch.Tensor:
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    # Tokenize chunk-by-chunk to avoid max_len warning
    ids: list[int] = []
    needed = num_chunks * seq_len
    for para in text.split("\n\n"):
        if not para.strip():
            continue
        ids.extend(tokenizer.encode(para + "\n\n", add_special_tokens=False))
        if len(ids) >= needed:
            break
    ids = ids[:needed]
    return torch.tensor(ids, dtype=torch.long).view(num_chunks, seq_len)


@torch.no_grad()
def eval_wikitext(model, chunks: torch.Tensor, ref_cache: dict | None = None) -> tuple[dict, dict | None]:
    device = next(model.parameters()).device
    total_nll = 0.0
    total_tokens = 0
    collect_ref = ref_cache is None

    ref_lp_list, ref_t1_list, ref_t1p_list = [], [], []
    kl_chunks = []
    top1_flips = 0
    hc_total = 0
    hc_flips = 0

    for b_idx, start in enumerate(range(0, chunks.shape[0], BATCH_SIZE)):
        batch = chunks[start : start + BATCH_SIZE].to(device)
        logits = model(input_ids=batch, use_cache=False).logits[:, :-1, :].float()
        targets = batch[:, 1:]
        lp = F.log_softmax(logits, dim=-1)

        total_nll += float(F.nll_loss(lp.reshape(-1, lp.shape[-1]), targets.reshape(-1), reduction="sum").item())
        total_tokens += targets.numel()

        top1 = logits.argmax(dim=-1)
        top1_p = lp.gather(-1, top1.unsqueeze(-1)).squeeze(-1).exp()

        if collect_ref:
            ref_lp_list.append(lp.to(torch.float16).cpu())
            ref_t1_list.append(top1.cpu())
            ref_t1p_list.append(top1_p.cpu())
        else:
            ref_lp = ref_cache["lp"][b_idx].to(device=device, dtype=torch.float32)
            ref_p = ref_lp.exp()
            ref_t1 = ref_cache["t1"][b_idx].to(device)
            ref_t1p = ref_cache["t1p"][b_idx].to(device)

            kl = (ref_p * (ref_lp - lp)).sum(dim=-1).clamp(min=0.0)
            kl_chunks.append(kl.reshape(-1).cpu())

            flipped = top1 != ref_t1
            top1_flips += int(flipped.sum().item())
            hc_mask = ref_t1p >= 0.80
            hc_total += int(hc_mask.sum().item())
            hc_flips += int((flipped & hc_mask).sum().item())

    ppl = math.exp(total_nll / total_tokens)
    metrics = {"tokens": total_tokens, "ppl": round(ppl, 4)}
    if collect_ref:
        metrics.update(
            {
                "top1_flip_pct": 0.0,
                "high_conf_flip_pct": 0.0,
                "kl_mean_nats": 0.0,
                "kl_p95_nats": 0.0,
            }
        )
        return metrics, {"lp": ref_lp_list, "t1": ref_t1_list, "t1p": ref_t1p_list}

    all_kl = torch.cat(kl_chunks)
    metrics.update(
        {
            "top1_flip_pct": round(100.0 * top1_flips / total_tokens, 3),
            "high_conf_flip_pct": round(100.0 * hc_flips / max(hc_total, 1), 3),
            "kl_mean_nats": round(float(all_kl.mean().item()), 5),
            "kl_p95_nats": round(float(torch.quantile(all_kl, 0.95).item()), 5),
        }
    )
    return metrics, None


@torch.no_grad()
def eval_tasks_with_optional_lens(
    model,
    tokenizer,
    suites: dict[str, list[dict]],
    ref_task_cache: dict | None = None,
    collect_lens: bool = False,
    ref_residuals: dict | None = None,
) -> tuple[dict, dict | None, dict | None, dict | None]:
    """Evaluate all 5 contrastive task suites, optionally capturing full layer-by-layer
    residual stream drift and Logit Lens trajectories."""
    device = next(model.parameters()).device
    collect_ref = ref_task_cache is None
    new_task_cache: dict[str, dict] = {}
    out_metrics: dict[str, dict] = {}

    num_layers = model.config.num_hidden_layers
    final_norm = model.model.norm
    lm_head = model.lm_head

    new_ref_res: dict[str, list[torch.Tensor]] | None = {} if (collect_lens and collect_ref) else None
    lens_summary: dict[str, dict] | None = {} if collect_lens else None

    for task_name, items in suites.items():
        correct_count = 0
        logit_diffs = []
        top1_preds = []
        log_probs_list = []

        # Per-layer accumulators if collect_lens
        lens_ld_sum = torch.zeros(num_layers, dtype=torch.float64)
        lens_kl_sum = torch.zeros(num_layers, dtype=torch.float64)
        res_cos_sum = torch.zeros(num_layers, dtype=torch.float64)
        res_rel_l2_sum = torch.zeros(num_layers, dtype=torch.float64)
        res_norm_sum = torch.zeros(num_layers, dtype=torch.float64)
        ref_h_stack_list = []

        for idx, item in enumerate(items):
            ids = tokenizer.encode(item["prompt"], return_tensors="pt").to(device)
            out = model(input_ids=ids, use_cache=False, output_hidden_states=collect_lens)
            logits = out.logits[0, -1, :].float()
            lp = F.log_softmax(logits, dim=-1)
            ld = float((logits[item["correct_id"]] - logits[item["distractor_id"]]).item())
            logit_diffs.append(ld)
            if ld > 0:
                correct_count += 1
            top1_preds.append(int(logits.argmax().item()))
            log_probs_list.append(lp.cpu())

            if collect_lens:
                # hidden_states[1:] are post-block residual streams for layers 0..L-1
                # Stack final-token residual across all layers: [L, d_model]
                h_layers = torch.stack([h[0, -1, :] for h in out.hidden_states[1:]], dim=0)  # [L, D] bf16
                # Project all L layers through final RMSNorm + lm_head in one vectorized call!
                h_normed = final_norm(h_layers)
                lens_logits = lm_head(h_normed).float()  # [L, V]
                l_ld = lens_logits[:, item["correct_id"]] - lens_logits[:, item["distractor_id"]]
                lens_ld_sum += l_ld.double().cpu()
                res_norm_sum += h_layers.float().norm(dim=-1).double().cpu()

                if collect_ref:
                    ref_h_stack_list.append(h_layers.cpu())
                else:
                    ref_h = ref_residuals[task_name][idx].to(device=device, dtype=torch.float32)
                    cur_h = h_layers.float()
                    cos = F.cosine_similarity(cur_h, ref_h, dim=-1)
                    rel_l2 = (cur_h - ref_h).norm(dim=-1) / ref_h.norm(dim=-1).clamp(min=1e-8)
                    res_cos_sum += cos.double().cpu()
                    res_rel_l2_sum += rel_l2.double().cpu()

                    # Logit lens KL vs BF16 at every layer
                    ref_lens_logits = lm_head(final_norm(ref_h.to(h_layers.dtype))).float()
                    ref_lp_l = F.log_softmax(ref_lens_logits, dim=-1)
                    cur_lp_l = F.log_softmax(lens_logits, dim=-1)
                    kl_l = (ref_lp_l.exp() * (ref_lp_l - cur_lp_l)).sum(dim=-1).clamp(min=0.0)
                    lens_kl_sum += kl_l.double().cpu()

        n = len(items)
        acc = 100.0 * correct_count / n
        mean_ld = sum(logit_diffs) / n

        if collect_ref:
            new_task_cache[task_name] = {
                "mean_logit_diff": mean_ld,
                "top1": top1_preds,
                "log_probs": log_probs_list,
            }
            out_metrics[task_name] = {
                "n": n,
                "acc_pct": round(acc, 2),
                "mean_logit_diff": round(mean_ld, 4),
                "logit_diff_retained_pct": 100.0,
                "top1_flip_pct": 0.0,
                "kl_mean_nats": 0.0,
            }
        else:
            ref = ref_task_cache[task_name]
            flips = sum(int(a != b) for a, b in zip(top1_preds, ref["top1"]))
            kls = [
                float((lp_ref.exp() * (lp_ref - lp_q)).sum().clamp(min=0.0).item())
                for lp_q, lp_ref in zip(log_probs_list, ref["log_probs"])
            ]
            retained = 100.0 * mean_ld / ref["mean_logit_diff"] if abs(ref["mean_logit_diff"]) > 1e-6 else 0.0
            out_metrics[task_name] = {
                "n": n,
                "acc_pct": round(acc, 2),
                "mean_logit_diff": round(mean_ld, 4),
                "logit_diff_retained_pct": round(retained, 2),
                "top1_flip_pct": round(100.0 * flips / n, 2),
                "kl_mean_nats": round(sum(kls) / n, 5),
            }

        if collect_lens:
            assert lens_summary is not None
            if collect_ref:
                assert new_ref_res is not None
                new_ref_res[task_name] = ref_h_stack_list
            lens_summary[task_name] = {
                "logit_lens_ld": [round(float(x / n), 4) for x in lens_ld_sum],
                "res_norm": [round(float(x / n), 3) for x in res_norm_sum],
                "res_cos_vs_bf16": [1.0] * num_layers if collect_ref else [round(float(x / n), 6) for x in res_cos_sum],
                "res_rel_l2_vs_bf16": [0.0] * num_layers if collect_ref else [round(float(x / n), 6) for x in res_rel_l2_sum],
                "logit_lens_kl_vs_bf16": [0.0] * num_layers if collect_ref else [round(float(x / n), 5) for x in lens_kl_sum],
            }

    return out_metrics, (new_task_cache if collect_ref else None), lens_summary, new_ref_res


def run_model(tag: str, model_id: str) -> dict:
    t0_model = time.perf_counter()
    print(f"\n{'=' * 72}\n[Phase 1] MODEL: {model_id} (tag={tag})\n{'=' * 72}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    calib_chunks = load_wikitext_split(tokenizer, "train", CALIB_CHUNKS, SEQ_LEN)
    test_chunks = load_wikitext_split(tokenizer, "test", TEST_CHUNKS, SEQ_LEN)
    suites = build_task_suites(tokenizer)
    print(
        f"  Loaded {model_id}: layers={model.config.num_hidden_layers}, "
        f"hidden={model.config.hidden_size}, VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB"
    )
    print("  Suites:", ", ".join(f"{k}={len(v)}" for k, v in suites.items()))

    # Keep BF16 snapshot on GPU for 0.6B/1.7B/4B/8B (8B = 16GB model + 16GB snap = 32GB < 80GB!)
    snap = snapshot_linear_weights(model, to_cpu=False)

    print("  Calibrating real AWQ activation statistics on WikiText-2 TRAIN split (8,192 tokens)...")
    t_cal = time.perf_counter()
    awq_stats = calibrate_awq_stats(model, calib_chunks, batch_size=BATCH_SIZE, sample_tokens=128)
    print(f"  AWQ calibration done in {time.perf_counter() - t_cal:.1f}s ({len(awq_stats)} linear layers)")

    do_lens_model = tag in LENS_MODELS
    ref_wt_cache = None
    ref_task_cache = None
    ref_residuals = None
    ref_ppl = None
    config_rows = []

    for cfg in QUANT_CONFIGS:
        t0 = time.perf_counter()
        w_stats = apply_quant_config(model, snap, cfg, seed=42, awq_stats=awq_stats)
        wt_metrics, new_wt_cache = eval_wikitext(model, test_chunks, ref_cache=ref_wt_cache)
        collect_lens = do_lens_model and (cfg.name in LENS_CONFIGS)
        task_metrics, new_task_cache, lens_data, new_ref_res = eval_tasks_with_optional_lens(
            model,
            tokenizer,
            suites,
            ref_task_cache=ref_task_cache,
            collect_lens=collect_lens,
            ref_residuals=ref_residuals,
        )

        if ref_wt_cache is None:
            ref_wt_cache = new_wt_cache
            ref_task_cache = new_task_cache
            ref_residuals = new_ref_res
            ref_ppl = wt_metrics["ppl"]

        delta_ppl_pct = round(100.0 * (wt_metrics["ppl"] - ref_ppl) / ref_ppl, 3)
        wt_metrics["delta_ppl_pct"] = delta_ppl_pct
        elapsed = round(time.perf_counter() - t0, 2)

        row = {
            "name": cfg.name,
            "label": cfg.label,
            "bits_effective": cfg.bits_effective,
            "elapsed_sec": elapsed,
            "weight_error": w_stats,
            "wikitext2": wt_metrics,
            "tasks": task_metrics,
        }
        if lens_data is not None:
            row["residual_lens"] = lens_data
        config_rows.append(row)

        print(
            f"  [{tag}] {cfg.name:23s} | PPL={wt_metrics['ppl']:6.2f} ({delta_ppl_pct:+6.2f}%) "
            f"| Flip={wt_metrics['top1_flip_pct']:5.2f}% | KL={wt_metrics['kl_mean_nats']:.4f} "
            f"| Fact={task_metrics['factual']['logit_diff_retained_pct']:5.1f}% "
            f"| IOI={task_metrics['ioi']['logit_diff_retained_pct']:5.1f}% "
            f"| Arith={task_metrics['arithmetic']['logit_diff_retained_pct']:5.1f}% "
            f"| MHop={task_metrics['multihop']['logit_diff_retained_pct']:5.1f}% "
            f"| Code={task_metrics['code_copy']['logit_diff_retained_pct']:5.1f}% "
            f"[{elapsed}s]"
        )

    # Restore BF16 integrity check
    restore_linear_weights(model, snap)
    wt_ic, _ = eval_wikitext(model, test_chunks[:BATCH_SIZE], ref_cache={k: v[:1] for k, v in ref_wt_cache.items()})

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tag": tag,
        "model_id": model_id,
        "num_layers": model.config.num_hidden_layers,
        "hidden_size": model.config.hidden_size,
        "gpu": torch.cuda.get_device_name(0),
        "test_tokens": TEST_CHUNKS * SEQ_LEN,
        "calib_tokens": CALIB_CHUNKS * SEQ_LEN,
        "task_counts": {k: len(v) for k, v in suites.items()},
        "elapsed_sec": round(time.perf_counter() - t0_model, 2),
        "integrity_check": {
            "restored_bf16_flip_pct": wt_ic["top1_flip_pct"],
            "restored_bf16_kl_nats": wt_ic["kl_mean_nats"],
        },
        "configs": config_rows,
    }

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"exp01_scale_{tag}.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"  Saved {out_path} ({payload['elapsed_sec']}s)")

    # Free GPU cleanly before next model
    del snap, awq_stats, ref_wt_cache, ref_task_cache, ref_residuals, model
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def main() -> None:
    only = os.environ.get("ONLY_MODELS", "").strip()
    selected = [m for m in MODELS if (not only or m[0] in only.split(","))]
    t_all = time.perf_counter()
    for tag, model_id in selected:
        run_model(tag, model_id)
    print(f"\n[Phase 1 COMPLETE] Total elapsed: {time.perf_counter() - t_all:.1f}s")


if __name__ == "__main__":
    main()
