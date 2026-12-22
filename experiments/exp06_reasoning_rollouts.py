"""Deep Dive A: Autoregressive <think> Reasoning Chains Under Quantization (Qwen3-4B on GSM8K).

Tests what happens when single-token silent flips (Phase 1: 13.5% under NVFP4 at -1.7% PPL!)
compound autoregressively across multi-hundred-token <think>...</think> reasoning chains.

Protocol on 64 real openai/gsm8k test problems (greedy deterministic decoding, max_new_tokens=1024):
1. Sweeps 7 precision configs:
     bf16 (ref), int8_pc, fp8_e4m3_pc, fp4_e2m1_g16 (NVFP4), nf4_g64, awq_int4_g128, int4_g128
2. For every problem & precision, records:
   - Exact GSM8K numeric correctness vs ground truth
   - Exact First Branching Token Index (where generated token_ids first diverge from BF16!)
   - Branch Recovery vs Derailment rates (when a trace diverges from BF16, does it still reach
     the right answer or derail?)
   - Reasoning token budget: <think> length, total length, and Unterminated Loop Rate
     (failed to emit </think> within 1024 tokens!)
3. Teacher-Forced Trajectory Audit (runs each quantized model on BF16's exact CoT token trace):
   - Measures silent flip rate & KL across Early Think / Mid Think / Late Think / Post-</think>
   - Measures the exact logit margin of the </think> termination token at the step BF16 closes thinking!
4. Saves compact JSON receipt + qualitative side-by-side branching examples to
   results/exp06_reasoning_rollouts.json.
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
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

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-4B")
NUM_PROBLEMS = int(os.environ.get("NUM_PROBLEMS", "64"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "1024"))

EVAL_CONFIGS = [
    "bf16",
    "int8_pc",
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


def parse_gsm8k_gold(answer_str: str) -> str | None:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_str)
    if not m:
        return None
    return normalize_num(m.group(1))


def normalize_num(s: str) -> str:
    s = s.replace(",", "").strip().rstrip(".")
    try:
        val = float(s)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.6g}"
    except ValueError:
        return s


def extract_pred_answer(text: str) -> str | None:
    # Prefer answer after </think> if present
    after = text.split("</think>", 1)[1] if "</think>" in text else text
    # 1. Look for \boxed{...}
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", after)
    if boxed:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", boxed[-1])
        if nums:
            return normalize_num(nums[-1])
    # 2. Look for #### <num>
    m = re.search(r"####\s*([-+]?[\d,\.]+)", after)
    if m:
        return normalize_num(m.group(1))
    # 3. Fallback: last number in post-think answer
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", after)
    if nums:
        return normalize_num(nums[-1])
    return None


def format_gsm8k_prompt(tokenizer, question: str) -> str:
    messages = [
        {
            "role": "user",
            "content": (
                f"Solve the following math problem step by step, and put your final numerical answer "
                f"inside \\boxed{{}}.\n\nProblem: {question}"
            ),
        }
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_batched(model, tokenizer, prompts: list[str], end_think_id: int) -> list[dict]:
    """Greedy-decode all prompts in left-padded batches of BATCH_SIZE."""
    device = next(model.parameters()).device
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    outputs: list[dict] = []
    eos_id = tokenizer.eos_token_id

    try:
        for start in range(0, len(prompts), BATCH_SIZE):
            batch_prompts = prompts[start : start + BATCH_SIZE]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]

            gen = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
                use_cache=True,
            )

            for i in range(len(batch_prompts)):
                gen_ids = gen[i, in_len:].tolist()
                # Trim at first eos_id (keep eos excluded for clean token counts)
                if eos_id in gen_ids:
                    gen_ids = gen_ids[: gen_ids.index(eos_id)]
                # Strip trailing pad_token_id if any
                while gen_ids and gen_ids[-1] == tokenizer.pad_token_id:
                    gen_ids.pop()

                text = tokenizer.decode(gen_ids, skip_special_tokens=False)
                has_end_think = end_think_id in gen_ids
                think_tokens = gen_ids.index(end_think_id) if has_end_think else len(gen_ids)
                pred = extract_pred_answer(text)

                outputs.append(
                    {
                        "gen_ids": gen_ids,
                        "text": text,
                        "total_tokens": len(gen_ids),
                        "think_tokens": think_tokens,
                        "has_end_think": has_end_think,
                        "hit_max_tokens": len(gen_ids) >= MAX_NEW_TOKENS - 1,
                        "pred": pred,
                    }
                )
    finally:
        tokenizer.padding_side = orig_padding_side

    return outputs


@torch.no_grad()
def teacher_forced_trajectory_audit(
    model,
    tokenizer,
    prompts: list[str],
    bf16_traces: list[dict],
    end_think_id: int,
    bf16_tf_cache: list[dict] | None = None,
    n_audit: int = 32,
) -> tuple[dict, list[dict] | None]:
    """Run quantized model teacher-forced on BF16's exact generated CoT traces!

    Measures:
    - Token flip rate & KL across 4 CoT phases: Early Think (0-33%), Mid Think (33-66%),
      Late Think (66-100%), and Post-</think> Answer.
    - Exact </think> termination-gate logit margin at the step BF16 emitted </think>!
    """
    device = next(model.parameters()).device
    collect_ref = bf16_tf_cache is None
    new_cache: list[dict] = []

    phase_flips = {"early_think": [], "mid_think": [], "late_think": [], "post_think": []}
    phase_kls = {"early_think": [], "mid_think": [], "late_think": [], "post_think": []}
    end_think_margins = []
    end_think_top1_hits = []

    for i in range(min(n_audit, len(prompts))):
        tr = bf16_traces[i]
        gen_ids = tr["gen_ids"]
        if len(gen_ids) < 12:
            if collect_ref:
                new_cache.append({})
            continue

        p_ids = tokenizer.encode(prompts[i], add_special_tokens=False)
        full_ids = p_ids + gen_ids
        inp = torch.tensor([full_ids], dtype=torch.long, device=device)
        logits = model(input_ids=inp, use_cache=False).logits[0]  # [T_full, V]

        # Logits predicting gen_ids[k] live at index len(p_ids) - 1 + k
        start_pos = len(p_ids) - 1
        gen_logits = logits[start_pos : start_pos + len(gen_ids), :].float()  # [L_gen, V]
        lp = F.log_softmax(gen_logits, dim=-1)
        top1 = gen_logits.argmax(dim=-1)

        # </think> gate margin at exact BF16 termination step
        if tr["has_end_think"] and tr["think_tokens"] < len(gen_ids):
            et_pos = tr["think_tokens"]
            et_logits = gen_logits[et_pos]
            et_val = float(et_logits[end_think_id].item())
            # Max other logit
            masked = et_logits.clone()
            masked[end_think_id] = -1e9
            best_other = float(masked.max().item())
            end_think_margins.append(et_val - best_other)
            end_think_top1_hits.append(int(int(top1[et_pos].item()) == end_think_id))

        if collect_ref:
            new_cache.append(
                {
                    "lp": lp.to(torch.float16).cpu(),
                    "top1": top1.cpu(),
                }
            )
        else:
            ref = bf16_tf_cache[i]
            if not ref:
                continue
            ref_lp = ref["lp"].to(device=device, dtype=torch.float32)
            ref_t1 = ref["top1"].to(device)
            kl = (ref_lp.exp() * (ref_lp - lp)).sum(dim=-1).clamp(min=0.0).cpu().numpy()
            flips = (top1 != ref_t1).float().cpu().numpy()

            t_end = tr["think_tokens"]
            L = len(gen_ids)
            if t_end >= 6:
                c1 = t_end // 3
                c2 = (2 * t_end) // 3
                phase_flips["early_think"].extend(flips[:c1].tolist())
                phase_flips["mid_think"].extend(flips[c1:c2].tolist())
                phase_flips["late_think"].extend(flips[c2:t_end].tolist())
                phase_kls["early_think"].extend(kl[:c1].tolist())
                phase_kls["mid_think"].extend(kl[c1:c2].tolist())
                phase_kls["late_think"].extend(kl[c2:t_end].tolist())
            if t_end + 1 < L:
                phase_flips["post_think"].extend(flips[t_end + 1 :].tolist())
                phase_kls["post_think"].extend(kl[t_end + 1 :].tolist())

    summary = {
        "end_think_gate_margin": round(float(np.mean(end_think_margins)), 4) if end_think_margins else 0.0,
        "end_think_gate_top1_pct": round(100.0 * float(np.mean(end_think_top1_hits)), 2) if end_think_top1_hits else 0.0,
    }
    if not collect_ref:
        summary["phase_flip_pct"] = {
            k: round(100.0 * float(np.mean(v)), 3) if v else 0.0 for k, v in phase_flips.items()
        }
        summary["phase_kl_nats"] = {
            k: round(float(np.mean(v)), 5) if v else 0.0 for k, v in phase_kls.items()
        }
    return summary, (new_cache if collect_ref else None)


def first_divergence_index(ids_a: list[int], ids_b: list[int]) -> int | None:
    for idx, (a, b) in enumerate(zip(ids_a, ids_b)):
        if a != b:
            return idx
    if len(ids_a) != len(ids_b):
        return min(len(ids_a), len(ids_b))
    return None


def main() -> None:
    t_all = time.perf_counter()
    print(f"[Deep Dive A] Loading {MODEL_ID} on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    end_think_ids = tokenizer.encode("</think>", add_special_tokens=False)
    assert len(end_think_ids) == 1, f"Unexpected </think> tokenization: {end_think_ids}"
    end_think_id = end_think_ids[0]
    print(f"[Deep Dive A] </think> token id = {end_think_id}")

    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = []
    for row in ds:
        gold = parse_gsm8k_gold(row["answer"])
        if gold is not None:
            problems.append({"question": row["question"], "gold": gold})
        if len(problems) >= NUM_PROBLEMS:
            break

    prompts = [format_gsm8k_prompt(tokenizer, p["question"]) for p in problems]
    print(f"[Deep Dive A] Prepared {len(problems)} GSM8K test problems (batch={BATCH_SIZE}, max_new={MAX_NEW_TOKENS})")

    snap = snapshot_linear_weights(model, to_cpu=False)
    calib_chunks = load_calib_chunks(tokenizer)
    awq_stats = calibrate_awq_stats(model, calib_chunks)
    cfg_map = {c.name: c for c in QUANT_CONFIGS}

    bf16_traces: list[dict] | None = None
    bf16_tf_cache: list[dict] | None = None
    config_results = []

    for cname in EVAL_CONFIGS:
        cfg = cfg_map[cname]
        t0 = time.perf_counter()
        w_stats = apply_quant_config(model, snap, cfg, seed=42, awq_stats=awq_stats)

        traces = generate_batched(model, tokenizer, prompts, end_think_id)
        if cname == "bf16":
            bf16_traces = traces

        assert bf16_traces is not None
        tf_audit, new_tf_cache = teacher_forced_trajectory_audit(
            model,
            tokenizer,
            prompts,
            bf16_traces,
            end_think_id,
            bf16_tf_cache=bf16_tf_cache,
            n_audit=32,
        )
        if cname == "bf16":
            bf16_tf_cache = new_tf_cache

        # Aggregate reasoning metrics
        correct_flags = [t["pred"] == p["gold"] for t, p in zip(traces, problems)]
        bf16_flags = [t["pred"] == p["gold"] for t, p in zip(bf16_traces, problems)]

        acc_pct = 100.0 * sum(correct_flags) / len(problems)
        mean_think = float(np.mean([t["think_tokens"] for t in traces]))
        mean_total = float(np.mean([t["total_tokens"] for t in traces]))
        unterminated_pct = 100.0 * sum(not t["has_end_think"] for t in traces) / len(problems)
        hit_max_pct = 100.0 * sum(t["hit_max_tokens"] for t in traces) / len(problems)

        div_indices = []
        identical_traces = 0
        both_right = 0
        regressions = 0      # BF16 right -> Quant wrong
        lucky_flips = 0      # BF16 wrong -> Quant right
        both_wrong = 0
        branched_bf16_right = 0
        branched_recovered = 0
        branched_derailed = 0
        examples_derailed = []
        examples_recovered = []

        for idx, (tr, btr, prob, q_ok, b_ok) in enumerate(
            zip(traces, bf16_traces, problems, correct_flags, bf16_flags)
        ):
            div = first_divergence_index(btr["gen_ids"], tr["gen_ids"])
            if div is None:
                identical_traces += 1
            else:
                div_indices.append(div)

            if b_ok and q_ok:
                both_right += 1
            elif b_ok and not q_ok:
                regressions += 1
            elif not b_ok and q_ok:
                lucky_flips += 1
            else:
                both_wrong += 1

            if b_ok and div is not None:
                branched_bf16_right += 1
                if q_ok:
                    branched_recovered += 1
                    if len(examples_recovered) < 3:
                        ctx = tokenizer.decode(btr["gen_ids"][max(0, div - 12) : div])
                        examples_recovered.append(
                            {
                                "problem_idx": idx,
                                "first_div_tok": div,
                                "gold": prob["gold"],
                                "bf16_think_toks": btr["think_tokens"],
                                "quant_think_toks": tr["think_tokens"],
                                "prefix": ctx,
                                "bf16_next": tokenizer.decode(btr["gen_ids"][div : div + 8]),
                                "quant_next": tokenizer.decode(tr["gen_ids"][div : div + 8]),
                            }
                        )
                else:
                    branched_derailed += 1
                    if len(examples_derailed) < 4:
                        ctx = tokenizer.decode(btr["gen_ids"][max(0, div - 12) : div])
                        examples_derailed.append(
                            {
                                "problem_idx": idx,
                                "first_div_tok": div,
                                "gold": prob["gold"],
                                "quant_pred": tr["pred"],
                                "bf16_think_toks": btr["think_tokens"],
                                "quant_think_toks": tr["think_tokens"],
                                "quant_unterminated": not tr["has_end_think"],
                                "prefix": ctx,
                                "bf16_next": tokenizer.decode(btr["gen_ids"][div : div + 10]),
                                "quant_next": tokenizer.decode(tr["gen_ids"][div : div + 10]),
                            }
                        )

        bf16_mean_think = float(np.mean([t["think_tokens"] for t in bf16_traces]))
        delta_think_pct = 100.0 * (mean_think - bf16_mean_think) / max(bf16_mean_think, 1.0)
        elapsed = round(time.perf_counter() - t0, 2)

        row = {
            "name": cname,
            "label": cfg.label,
            "bits_effective": cfg.bits_effective,
            "weight_rel_rmse": w_stats["mean_rel_rmse"],
            "elapsed_sec": elapsed,
            "gsm8k_acc_pct": round(acc_pct, 2),
            "mean_think_tokens": round(mean_think, 1),
            "delta_think_tokens_pct": round(delta_think_pct, 2),
            "mean_total_tokens": round(mean_total, 1),
            "unterminated_think_pct": round(unterminated_pct, 2),
            "hit_max_tokens_pct": round(hit_max_pct, 2),
            "identical_trace_pct": round(100.0 * identical_traces / len(problems), 2),
            "branched_trace_pct": round(100.0 * len(div_indices) / len(problems), 2),
            "first_div_median_tok": round(float(np.median(div_indices)), 1) if div_indices else None,
            "first_div_mean_tok": round(float(np.mean(div_indices)), 1) if div_indices else None,
            "first_div_p25_tok": round(float(np.percentile(div_indices, 25)), 1) if div_indices else None,
            "first_div_p75_tok": round(float(np.percentile(div_indices, 75)), 1) if div_indices else None,
            "first_div_all": div_indices,
            "confusion": {
                "both_right": both_right,
                "regressions_bf16_right_quant_wrong": regressions,
                "lucky_flips_bf16_wrong_quant_right": lucky_flips,
                "both_wrong": both_wrong,
            },
            "branch_recovery_pct": round(
                100.0 * branched_recovered / max(branched_bf16_right, 1), 2
            ) if branched_bf16_right else 100.0,
            "branch_derail_pct": round(
                100.0 * branched_derailed / max(branched_bf16_right, 1), 2
            ) if branched_bf16_right else 0.0,
            "teacher_forced_audit": tf_audit,
            "examples_derailed": examples_derailed,
            "examples_recovered": examples_recovered,
        }
        config_results.append(row)

        med_s = f"{row['first_div_median_tok']:5.1f}" if row["first_div_median_tok"] is not None else "  ---"
        print(
            f"  [{cname:14s}] Acc={acc_pct:5.1f}% (reg={regressions:2d}, lucky={lucky_flips:2d}) "
            f"| Branched={row['branched_trace_pct']:5.1f}% (med tok={med_s}) "
            f"| Recover={row['branch_recovery_pct']:5.1f}% "
            f"| Think={mean_think:5.1f} ({delta_think_pct:+5.1f}%) "
            f"| Unterm={unterminated_pct:4.1f}% "
            f"| </think>Gate={tf_audit['end_think_gate_margin']:+.2f} [{elapsed}s]"
        )

    restore_linear_weights(model, snap)
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "num_problems": len(problems),
        "max_new_tokens": MAX_NEW_TOKENS,
        "gpu": torch.cuda.get_device_name(0),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "configs": config_results,
    }
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp06_reasoning_rollouts.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\n[Deep Dive A COMPLETE] Saved {out_path} ({payload['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
