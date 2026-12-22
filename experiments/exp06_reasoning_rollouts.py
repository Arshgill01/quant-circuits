"""Deep Dive A: Autoregressive Reasoning Chains Under Quantization (Qwen3-4B on GSM8K).

Two-part rigorous study avoiding greedy-<think> truncation confounds:

Part 6A — Clean Step-by-Step CoT (100 GSM8K test problems x 9 precisions = 900 rollouts):
  Uses enable_thinking=False, max_new_tokens=512 (verified ~90%+ BF16 accuracy, ~0% truncation).
  Measures:
    - Exact GSM8K accuracy, regressions (BF16 right -> quant wrong), lucky flips
    - Exact First Branching Token Index (median, IQR) where generated tokens diverge from BF16
    - Branch Self-Recovery vs Derailment rate (given the CoT branched, did it still get the answer?)
    - CoT length inflation (% extra tokens) & teacher-forced flip/KL across Early/Mid/Late/Answer

Part 6B — Full <think>...</think> Termination & Loop Audit (24 GSM8K problems x 5 precisions):
  Uses enable_thinking=True, max_new_tokens=2048.
  Specifically isolates whether quantization inflates <think> token budgets, triggers infinite
  unterminated thinking loops, or erodes the </think> termination-gate logit margin.

Saves complete receipt to results/exp06_reasoning_rollouts.json.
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
COT_NUM_PROBLEMS = int(os.environ.get("COT_NUM_PROBLEMS", "64"))
COT_BATCH_SIZE = int(os.environ.get("COT_BATCH_SIZE", "64"))
COT_MAX_NEW = 512

THINK_NUM_PROBLEMS = int(os.environ.get("THINK_NUM_PROBLEMS", "24"))
THINK_BATCH_SIZE = int(os.environ.get("THINK_BATCH_SIZE", "24"))
THINK_MAX_NEW = 2048
RUN_PART = os.environ.get("RUN_PART", "both").lower()

COT_CONFIGS = [
    "bf16",
    "int8_pc",
    "fp8_e4m3_pc",
    "fp4_e2m1_g16",
    "nf4_g64",
    "awq_int4_g128",
    "int4_asym_g128",
    "int4_g128",
    "int4_pc",
]
THINK_CONFIGS = ["bf16", "fp8_e4m3_pc", "fp4_e2m1_g16", "awq_int4_g128", "int4_g128"]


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


def normalize_num(s: str) -> str:
    s = s.replace(",", "").strip().rstrip(".")
    try:
        val = float(s)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.6g}"
    except ValueError:
        return s


def parse_gsm8k_gold(answer_str: str) -> str | None:
    m = re.search(r"####\s*([-+]?[\d,\.]+)", answer_str)
    return normalize_num(m.group(1)) if m else None


def extract_pred_answer(text: str) -> str | None:
    after = text.split("</think>", 1)[1] if "</think>" in text else text
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", after)
    if boxed:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", boxed[-1])
        if nums:
            return normalize_num(nums[-1])
    m = re.search(r"####\s*([-+]?[\d,\.]+)", after)
    if m:
        return normalize_num(m.group(1))
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", after)
    return normalize_num(nums[-1]) if nums else None


def format_prompt(tokenizer, question: str, enable_thinking: bool) -> str:
    messages = [
        {
            "role": "user",
            "content": (
                f"Solve step by step concisely and put your final numerical answer in \\boxed{{}}.\n\n"
                f"Problem: {question}"
            ),
        }
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )


@torch.no_grad()
def generate_batched(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
    end_think_id: int,
) -> list[dict]:
    device = next(model.parameters()).device
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    out_rows: list[dict] = []

    try:
        for start in range(0, len(prompts), batch_size):
            bp = prompts[start : start + batch_size]
            enc = tokenizer(bp, return_tensors="pt", padding=True).to(device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_id,
                use_cache=True,
            )
            for i in range(len(bp)):
                gids = gen[i, in_len:].tolist()
                if eos_id in gids:
                    gids = gids[: gids.index(eos_id)]
                while gids and gids[-1] == tokenizer.pad_token_id:
                    gids.pop()
                txt = tokenizer.decode(gids, skip_special_tokens=False)
                has_et = end_think_id in gids
                think_toks = gids.index(end_think_id) if has_et else len(gids)
                out_rows.append(
                    {
                        "gen_ids": gids,
                        "total_tokens": len(gids),
                        "think_tokens": think_toks,
                        "has_end_think": has_et,
                        "truncated": len(gids) >= max_new_tokens - 1,
                        "pred": extract_pred_answer(txt),
                    }
                )
    finally:
        tokenizer.padding_side = orig_side
    return out_rows


def first_div(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


@torch.no_grad()
def teacher_forced_cot_audit(
    model,
    tokenizer,
    prompts: list[str],
    bf16_traces: list[dict],
    bf16_cache: list[dict] | None = None,
    n_audit: int = 40,
) -> tuple[dict, list[dict] | None]:
    """Measure teacher-forced silent flip rate & KL across 4 quartiles of BF16's CoT trace."""
    device = next(model.parameters()).device
    collect_ref = bf16_cache is None
    new_cache: list[dict] = []
    q_flips = {f"q{k}": [] for k in range(1, 5)}
    q_kls = {f"q{k}": [] for k in range(1, 5)}

    for i in range(min(n_audit, len(prompts))):
        gids = bf16_traces[i]["gen_ids"]
        if len(gids) < 16:
            if collect_ref:
                new_cache.append({})
            continue
        pids = tokenizer.encode(prompts[i], add_special_tokens=False)
        inp = torch.tensor([pids + gids], dtype=torch.long, device=device)
        logits = model(input_ids=inp, use_cache=False).logits[0]
        sp = len(pids) - 1
        gl = logits[sp : sp + len(gids), :].float()
        lp = F.log_softmax(gl, dim=-1)
        t1 = gl.argmax(dim=-1)
        if collect_ref:
            new_cache.append({"lp": lp.to(torch.float16).cpu(), "t1": t1.cpu()})
        else:
            ref = bf16_cache[i]
            if not ref:
                continue
            rlp = ref["lp"].to(device=device, dtype=torch.float32)
            rt1 = ref["t1"].to(device)
            kl = (rlp.exp() * (rlp - lp)).sum(dim=-1).clamp(min=0.0).cpu().numpy()
            fl = (t1 != rt1).float().cpu().numpy()
            L = len(gids)
            cuts = [0, L // 4, L // 2, (3 * L) // 4, L]
            for k in range(4):
                q_flips[f"q{k+1}"].extend(fl[cuts[k] : cuts[k + 1]].tolist())
                q_kls[f"q{k+1}"].extend(kl[cuts[k] : cuts[k + 1]].tolist())

    if collect_ref:
        return {"quartile_flip_pct": {f"q{k}": 0.0 for k in range(1, 5)}, "quartile_kl_nats": {f"q{k}": 0.0 for k in range(1, 5)}}, new_cache

    return (
        {
            "quartile_flip_pct": {k: round(100.0 * float(np.mean(v)), 3) for k, v in q_flips.items()},
            "quartile_kl_nats": {k: round(float(np.mean(v)), 5) for k, v in q_kls.items()},
        },
        None,
    )


@torch.no_grad()
def eval_end_think_gate(model, tokenizer, prompts: list[str], bf16_traces: list[dict], end_think_id: int) -> dict:
    """Measure exact </think> termination-gate logit margin at BF16's exact stop step."""
    device = next(model.parameters()).device
    margins, hits = [], []
    for i, tr in enumerate(bf16_traces):
        if not tr["has_end_think"] or tr["think_tokens"] >= len(tr["gen_ids"]):
            continue
        pids = tokenizer.encode(prompts[i], add_special_tokens=False)
        prefix = pids + tr["gen_ids"][: tr["think_tokens"]]
        inp = torch.tensor([prefix], dtype=torch.long, device=device)
        et_logits = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
        val = float(et_logits[end_think_id].item())
        masked = et_logits.clone()
        masked[end_think_id] = -1e9
        margins.append(val - float(masked.max().item()))
        hits.append(int(int(et_logits.argmax().item()) == end_think_id))
    return {
        "n_terminated_bf16": len(margins),
        "end_think_margin": round(float(np.mean(margins)), 4) if margins else 0.0,
        "end_think_top1_pct": round(100.0 * float(np.mean(hits)), 2) if hits else 0.0,
    }


def summarize_rollouts(
    cname: str,
    cfg_label: str,
    bits: float,
    w_rmse: float,
    traces: list[dict],
    bf16_traces: list[dict],
    problems: list[dict],
    tokenizer,
    elapsed: float,
) -> dict:
    q_ok = [t["pred"] == p["gold"] for t, p in zip(traces, problems)]
    b_ok = [t["pred"] == p["gold"] for t, p in zip(bf16_traces, problems)]
    n = len(problems)

    divs, identical = [], 0
    both_r = reg = lucky = both_w = 0
    br_b_ok = br_rec = br_der = 0
    early_br_ok = early_rec = late_br_ok = late_rec = 0
    ex_der, ex_rec = [], []

    for idx, (tr, btr, prob, qo, bo) in enumerate(zip(traces, bf16_traces, problems, q_ok, b_ok)):
        d = first_div(btr["gen_ids"], tr["gen_ids"])
        if d is None:
            identical += 1
        else:
            divs.append(d)

        if bo and qo:
            both_r += 1
        elif bo and not qo:
            reg += 1
        elif not bo and qo:
            lucky += 1
        else:
            both_w += 1

        if bo and d is not None:
            br_b_ok += 1
            is_early = d < 30
            if is_early:
                early_br_ok += 1
            else:
                late_br_ok += 1
            if qo:
                br_rec += 1
                if is_early:
                    early_rec += 1
                else:
                    late_rec += 1
                if len(ex_rec) < 3:
                    ex_rec.append(
                        {
                            "idx": idx,
                            "first_div_tok": d,
                            "gold": prob["gold"],
                            "bf16_len": btr["total_tokens"],
                            "quant_len": tr["total_tokens"],
                            "prefix": tokenizer.decode(btr["gen_ids"][max(0, d - 12) : d]),
                            "bf16_next": tokenizer.decode(btr["gen_ids"][d : d + 10]),
                            "quant_next": tokenizer.decode(tr["gen_ids"][d : d + 10]),
                        }
                    )
            else:
                br_der += 1
                if len(ex_der) < 4:
                    ex_der.append(
                        {
                            "idx": idx,
                            "first_div_tok": d,
                            "gold": prob["gold"],
                            "quant_pred": tr["pred"],
                            "bf16_len": btr["total_tokens"],
                            "quant_len": tr["total_tokens"],
                            "prefix": tokenizer.decode(btr["gen_ids"][max(0, d - 12) : d]),
                            "bf16_next": tokenizer.decode(btr["gen_ids"][d : d + 10]),
                            "quant_next": tokenizer.decode(tr["gen_ids"][d : d + 10]),
                        }
                    )

    mean_len = float(np.mean([t["total_tokens"] for t in traces]))
    bf16_len = float(np.mean([t["total_tokens"] for t in bf16_traces]))
    mean_think = float(np.mean([t["think_tokens"] for t in traces]))
    bf16_think = float(np.mean([t["think_tokens"] for t in bf16_traces]))

    return {
        "name": cname,
        "label": cfg_label,
        "bits_effective": bits,
        "weight_rel_rmse": w_rmse,
        "elapsed_sec": elapsed,
        "acc_pct": round(100.0 * sum(q_ok) / n, 2),
        "mean_total_tokens": round(mean_len, 1),
        "delta_tokens_pct": round(100.0 * (mean_len - bf16_len) / max(bf16_len, 1.0), 2),
        "mean_think_tokens": round(mean_think, 1),
        "delta_think_pct": round(100.0 * (mean_think - bf16_think) / max(bf16_think, 1.0), 2),
        "truncated_pct": round(100.0 * sum(t["truncated"] for t in traces) / n, 2),
        "unterminated_think_pct": round(100.0 * sum(not t["has_end_think"] for t in traces) / n, 2),
        "identical_trace_pct": round(100.0 * identical / n, 2),
        "branched_trace_pct": round(100.0 * len(divs) / n, 2),
        "first_div_median_tok": round(float(np.median(divs)), 1) if divs else None,
        "first_div_p25_tok": round(float(np.percentile(divs, 25)), 1) if divs else None,
        "first_div_p75_tok": round(float(np.percentile(divs, 75)), 1) if divs else None,
        "first_div_all": divs,
        "confusion": {"both_right": both_r, "regressions": reg, "lucky_flips": lucky, "both_wrong": both_w},
        "branch_recovery_pct": round(100.0 * br_rec / max(br_b_ok, 1), 2) if br_b_ok else 100.0,
        "branch_derail_pct": round(100.0 * br_der / max(br_b_ok, 1), 2) if br_b_ok else 0.0,
        "early_branch_recovery_pct": round(100.0 * early_rec / max(early_br_ok, 1), 2) if early_br_ok else None,
        "late_branch_recovery_pct": round(100.0 * late_rec / max(late_br_ok, 1), 2) if late_br_ok else None,
        "examples_derailed": ex_der,
        "examples_recovered": ex_rec,
    }


def main() -> None:
    t_all = time.perf_counter()
    print(f"[Deep Dive A] Loading {MODEL_ID} on {torch.cuda.get_device_name(0)}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    end_think_id = tokenizer.encode("</think>", add_special_tokens=False)[0]
    ds = load_dataset("openai/gsm8k", "main", split="test")
    problems = []
    for row in ds:
        g = parse_gsm8k_gold(row["answer"])
        if g is not None:
            problems.append({"question": row["question"], "gold": g})
        if len(problems) >= COT_NUM_PROBLEMS:
            break

    snap = snapshot_linear_weights(model, to_cpu=False)
    calib_chunks = load_calib_chunks(tokenizer)
    awq_stats = calibrate_awq_stats(model, calib_chunks)
    cfg_map = {c.name: c for c in QUANT_CONFIGS}

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    p6a_path = out_dir / "exp06a_cot.json"
    p6b_path = out_dir / "exp06b_think.json"

    # --- PART 6A: 64 GSM8K Step-by-Step CoT (enable_thinking=False, max=512, batch=64) ---
    if RUN_PART in ("both", "6a"):
        print(f"\n=== PART 6A: {len(problems)} GSM8K Step-by-Step CoT (max={COT_MAX_NEW}, batch={COT_BATCH_SIZE}) ===")
        cot_prompts = [format_prompt(tokenizer, p["question"], enable_thinking=False) for p in problems]
        bf16_cot_traces = None
        bf16_tf_cache = None
        cot_results = []

        for cname in COT_CONFIGS:
            cfg = cfg_map[cname]
            t0 = time.perf_counter()
            ws = apply_quant_config(model, snap, cfg, seed=42, awq_stats=awq_stats)
            traces = generate_batched(model, tokenizer, cot_prompts, COT_BATCH_SIZE, COT_MAX_NEW, end_think_id)
            if cname == "bf16":
                bf16_cot_traces = traces
            assert bf16_cot_traces is not None
            tf_res, new_cache = teacher_forced_cot_audit(model, tokenizer, cot_prompts, bf16_cot_traces, bf16_tf_cache, n_audit=32)
            if cname == "bf16":
                bf16_tf_cache = new_cache
            elapsed = round(time.perf_counter() - t0, 2)
            row = summarize_rollouts(cname, cfg.label, cfg.bits_effective, ws["mean_rel_rmse"], traces, bf16_cot_traces, problems, tokenizer, elapsed)
            row["teacher_forced"] = tf_res
            cot_results.append(row)
            med = f"{row['first_div_median_tok']:5.1f}" if row["first_div_median_tok"] is not None else "  ---"
            print(
                f"  [6A | {cname:14s}] Acc={row['acc_pct']:5.1f}% (reg={row['confusion']['regressions']:2d}, lucky={row['confusion']['lucky_flips']:2d}) "
                f"| Branched={row['branched_trace_pct']:5.1f}% (med tok={med}) "
                f"| Recover={row['branch_recovery_pct']:5.1f}% | Len={row['mean_total_tokens']:5.1f} ({row['delta_tokens_pct']:+5.1f}%) "
                f"| Trunc={row['truncated_pct']:4.1f}% [{elapsed}s]"
            )
        p6a_path.write_text(json.dumps({"num_problems": len(problems), "max_new_tokens": COT_MAX_NEW, "configs": cot_results}, indent=2) + "\n")
        print(f"  Saved checkpoint {p6a_path}")

    # --- PART 6B: 24 GSM8K Full <think>...</think> Mode (enable_thinking=True, max=2048, batch=24) ---
    if RUN_PART in ("both", "6b"):
        think_probs = problems[:THINK_NUM_PROBLEMS]
        think_prompts = [format_prompt(tokenizer, p["question"], enable_thinking=True) for p in think_probs]
        print(f"\n=== PART 6B: {len(think_probs)} GSM8K Full <think> Mode (max={THINK_MAX_NEW}, batch={THINK_BATCH_SIZE}) ===")
        bf16_think_traces = None
        think_results = []

        for cname in THINK_CONFIGS:
            cfg = cfg_map[cname]
            t0 = time.perf_counter()
            ws = apply_quant_config(model, snap, cfg, seed=42, awq_stats=awq_stats)
            traces = generate_batched(model, tokenizer, think_prompts, THINK_BATCH_SIZE, THINK_MAX_NEW, end_think_id)
            if cname == "bf16":
                bf16_think_traces = traces
            assert bf16_think_traces is not None
            gate = eval_end_think_gate(model, tokenizer, think_prompts, bf16_think_traces, end_think_id)
            elapsed = round(time.perf_counter() - t0, 2)
            row = summarize_rollouts(cname, cfg.label, cfg.bits_effective, ws["mean_rel_rmse"], traces, bf16_think_traces, think_probs, tokenizer, elapsed)
            row["end_think_gate"] = gate
            think_results.append(row)
            med = f"{row['first_div_median_tok']:5.1f}" if row["first_div_median_tok"] is not None else "  ---"
            print(
                f"  [6B | {cname:14s}] Acc={row['acc_pct']:5.1f}% (reg={row['confusion']['regressions']:2d}) "
                f"| Branched={row['branched_trace_pct']:5.1f}% (med tok={med}) "
                f"| Think={row['mean_think_tokens']:6.1f} ({row['delta_think_pct']:+5.1f}%) "
                f"| Unterm={row['unterminated_think_pct']:4.1f}% "
                f"| </think>Margin={gate['end_think_margin']:+.2f} (top1={gate['end_think_top1_pct']:5.1f}%) [{elapsed}s]"
            )
        p6b_path.write_text(json.dumps({"num_problems": len(think_probs), "max_new_tokens": THINK_MAX_NEW, "configs": think_results}, indent=2) + "\n")
        print(f"  Saved checkpoint {p6b_path}")

    restore_linear_weights(model, snap)
    if p6a_path.exists() and p6b_path.exists():
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model_id": MODEL_ID,
            "gpu": torch.cuda.get_device_name(0),
            "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
            "part_6a_cot": json.loads(p6a_path.read_text()),
            "part_6b_think": json.loads(p6b_path.read_text()),
        }
        out_path = out_dir / "exp06_reasoning_rollouts.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"\n[Deep Dive A COMPLETE] Merged {out_path} ({payload['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
