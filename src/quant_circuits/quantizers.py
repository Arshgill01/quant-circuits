"""Exact weight-only quantizers + real activation-calibrated AWQ in pure PyTorch.

Supported formats:
- bf16: unquantized reference
- int8_pc: symmetric per-channel INT8
- fp8_e4m3_pc: per-channel FP8 E4M3fn (max=448.0)
- fp4_e2m1_g16: OCP / Blackwell NVFP4 E2M1 codebook, group-16
- nf4_g64: QLoRA NormalFloat4 16-level quantile codebook, group-64
- int4_g32 / int4_g128 / int4_pc: symmetric INT4 ([-7, 7])
- int4_asym_g128: asymmetric INT4 ([0, 15] with zero-point, standard GPTQ/AWQ grid)
- awq_int4_g128: real Activation-Aware Weight Quantization (Lin et al., MLSys 2024):
    per-layer grid search over alpha in [0, 1] scaling W by s_X^alpha before
    asymmetric INT4 g128 quantization to minimize ||W X - Q(W*s^a) s^-a X||_2^2
    on calibration activations from WikiText-2 train split.
- noise_matched_int4_g128: scientific control injecting i.i.d. Gaussian noise with
    exact per-layer RMSE matching int4_g128.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

NF4_LEVELS = [
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
]

FP4_E2M1_LEVELS = [
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5,
    0.0,
    0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
]


def _quantize_symmetric_int(w: torch.Tensor, bits: int, group_size: int | None) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1
    wf = w.float()
    orig_shape = wf.shape
    in_features = orig_shape[-1]

    if group_size is None or group_size >= in_features:
        scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
        q = torch.round(wf / scale).clamp(-qmax, qmax)
        return (q * scale).to(w.dtype)

    pad = (group_size - (in_features % group_size)) % group_size
    if pad:
        wf = torch.nn.functional.pad(wf, (0, pad))
    grouped = wf.view(-1, wf.shape[-1] // group_size, group_size)
    scale = grouped.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / qmax
    q = torch.round(grouped / scale).clamp(-qmax, qmax)
    deq = (q * scale).view(wf.shape)
    if pad:
        deq = deq[..., :in_features]
    return deq.view(orig_shape).to(w.dtype)


def _quantize_asymmetric_int(w: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    """Asymmetric uniform integer quantization [0, 2^bits - 1] with per-group zero-point."""
    qmax = (1 << bits) - 1  # 15 for INT4
    wf = w.float()
    orig_shape = wf.shape
    in_features = orig_shape[-1]

    pad = (group_size - (in_features % group_size)) % group_size
    if pad:
        wf = torch.nn.functional.pad(wf, (0, pad))
    grouped = wf.view(-1, wf.shape[-1] // group_size, group_size)
    w_min = grouped.amin(dim=-1, keepdim=True)
    w_max = grouped.amax(dim=-1, keepdim=True)
    scale = (w_max - w_min).clamp(min=1e-12) / qmax
    zp = torch.round(-w_min / scale).clamp(0, qmax)
    q = torch.round(grouped / scale + zp).clamp(0, qmax)
    deq = ((q - zp) * scale).view(wf.shape)
    if pad:
        deq = deq[..., :in_features]
    return deq.view(orig_shape).to(w.dtype)


def _quantize_codebook(
    w: torch.Tensor,
    levels: list[float],
    max_level: float,
    group_size: int,
    row_chunk: int = 1024,
) -> torch.Tensor:
    wf = w.float()
    orig_shape = wf.shape
    out_features, in_features = wf.shape
    codebook = torch.tensor(levels, device=wf.device, dtype=torch.float32)

    pad = (group_size - (in_features % group_size)) % group_size
    if pad:
        wf = torch.nn.functional.pad(wf, (0, pad))

    out = torch.empty_like(wf)
    num_groups = wf.shape[1] // group_size
    for start in range(0, out_features, row_chunk):
        end = min(start + row_chunk, out_features)
        chunk = wf[start:end].view(-1, num_groups, group_size)
        scale = chunk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / max_level
        normed = chunk / scale
        idx = (normed.unsqueeze(-1) - codebook).abs().argmin(dim=-1)
        deq = codebook[idx] * scale
        out[start:end] = deq.view(end - start, wf.shape[1])

    if pad:
        out = out[:, :in_features]
    return out.view(orig_shape).to(w.dtype)


def quantize_fp8_e4m3_pc(w: torch.Tensor) -> torch.Tensor:
    wf = w.float()
    fp8_max = 448.0
    scale = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / fp8_max
    q = (wf / scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return (q.float() * scale).to(w.dtype)


def quantize_int8_pc(w: torch.Tensor) -> torch.Tensor:
    return _quantize_symmetric_int(w, bits=8, group_size=None)


def quantize_fp4_e2m1_g16(w: torch.Tensor) -> torch.Tensor:
    return _quantize_codebook(w, FP4_E2M1_LEVELS, max_level=6.0, group_size=16)


def quantize_nf4_g64(w: torch.Tensor) -> torch.Tensor:
    return _quantize_codebook(w, NF4_LEVELS, max_level=1.0, group_size=64)


def quantize_int4_g32(w: torch.Tensor) -> torch.Tensor:
    return _quantize_symmetric_int(w, bits=4, group_size=32)


def quantize_int4_g128(w: torch.Tensor) -> torch.Tensor:
    return _quantize_symmetric_int(w, bits=4, group_size=128)


def quantize_int4_asym_g128(w: torch.Tensor) -> torch.Tensor:
    return _quantize_asymmetric_int(w, bits=4, group_size=128)


def quantize_int4_pc(w: torch.Tensor) -> torch.Tensor:
    return _quantize_symmetric_int(w, bits=4, group_size=None)


@torch.no_grad()
def calibrate_awq_stats(
    model: nn.Module,
    calib_chunks: torch.Tensor,
    batch_size: int = 8,
    sample_tokens: int = 128,
) -> dict[str, dict[str, torch.Tensor]]:
    """Collect per-input-channel mean(|X|) and compact X_sample for real AWQ grid search.

    Strictly pass calibration chunks from the TRAIN split (no test leakage).
    """
    device = next(model.parameters()).device
    sum_abs: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    samples: dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(name: str):
        def hook(_mod, inp):
            x = inp[0].detach()
            flat = x.reshape(-1, x.shape[-1]).float()
            cur_sum = flat.abs().sum(dim=0)
            if name not in sum_abs:
                sum_abs[name] = cur_sum
                counts[name] = flat.shape[0]
            else:
                sum_abs[name] += cur_sum
                counts[name] += flat.shape[0]
            if name not in samples:
                # Stride-sample tokens uniformly from first batch for compact MSE grid search
                step = max(1, flat.shape[0] // sample_tokens)
                samples[name] = flat[::step][:sample_tokens].to(torch.bfloat16).cpu()

        return hook

    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name != "lm_head":
            hooks.append(mod.register_forward_pre_hook(make_hook(name)))

    try:
        for start in range(0, calib_chunks.shape[0], batch_size):
            batch = calib_chunks[start : start + batch_size].to(device)
            model(input_ids=batch, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    stats: dict[str, dict[str, torch.Tensor]] = {}
    for name in sum_abs:
        stats[name] = {
            "act_scale": (sum_abs[name] / max(counts[name], 1)).clamp(min=1e-6).cpu(),
            "x_sample": samples[name],
        }
    return stats


@torch.no_grad()
def quantize_awq_linear(
    w: torch.Tensor,
    act_scale: torch.Tensor,
    x_sample: torch.Tensor,
    base_quant_fn: Callable[[torch.Tensor], torch.Tensor],
    alphas: tuple[float, ...] = (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0),
) -> tuple[torch.Tensor, float]:
    """Grid-search per-channel AWQ scale s = act_scale^alpha minimizing ||W X - Q_awq(W) X||_2."""
    device = w.device
    s_raw = act_scale.to(device=device, dtype=torch.float32)
    x = x_sample.to(device=device, dtype=torch.float32)  # [N, in_features]
    wf = w.float()
    ref_y = x @ wf.t()  # [N, out_features]

    best_err = float("inf")
    best_w = None
    best_alpha = 0.0

    for alpha in alphas:
        if alpha == 0.0:
            w_q = base_quant_fn(w)
        else:
            s = s_raw.pow(alpha)
            s = s / (s.max() * s.min()).sqrt().clamp(min=1e-12)
            w_scaled = (wf * s.unsqueeze(0)).to(w.dtype)
            w_q_scaled = base_quant_fn(w_scaled).float()
            w_q = (w_q_scaled / s.unsqueeze(0)).to(w.dtype)

        y_q = x @ w_q.float().t()
        err = float((y_q - ref_y).pow(2).mean().item())
        if err < best_err:
            best_err = err
            best_w = w_q
            best_alpha = alpha

    assert best_w is not None
    return best_w, best_alpha


@dataclass(frozen=True)
class QuantConfig:
    name: str
    label: str
    bits_effective: float
    fn: Callable[[torch.Tensor], torch.Tensor] | None
    include_lm_head: bool = False
    noise_match_fn: Callable[[torch.Tensor], torch.Tensor] | None = None
    use_awq: bool = False


QUANT_CONFIGS: list[QuantConfig] = [
    QuantConfig("bf16", "BF16 (ref)", 16.0, None),
    QuantConfig("int8_pc", "INT8 (per-ch)", 8.0, quantize_int8_pc),
    QuantConfig("fp8_e4m3_pc", "FP8 E4M3 (per-ch)", 8.0, quantize_fp8_e4m3_pc),
    QuantConfig("fp4_e2m1_g16", "FP4 E2M1 (g16 / NVFP4)", 5.0, quantize_fp4_e2m1_g16),
    QuantConfig("nf4_g64", "NF4 (g64)", 4.25, quantize_nf4_g64),
    QuantConfig("awq_int4_g128", "AWQ INT4 (asym g128)", 4.25, quantize_int4_asym_g128, use_awq=True),
    QuantConfig("int4_asym_g128", "RTN INT4 (asym g128)", 4.25, quantize_int4_asym_g128),
    QuantConfig("int4_g128", "RTN INT4 (sym g128)", 4.125, quantize_int4_g128),
    QuantConfig("int4_pc", "RTN INT4 (per-ch)", 4.0, quantize_int4_pc),
    QuantConfig(
        "noise_matched_int4_g128",
        "Gaussian noise (=INT4 g128 MSE)",
        16.0,
        None,
        noise_match_fn=quantize_int4_g128,
    ),
]


def snapshot_linear_weights(model: nn.Module, to_cpu: bool = False) -> dict[str, torch.Tensor]:
    snap: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            t = mod.weight.detach().clone()
            snap[name] = t.cpu() if to_cpu else t
    return snap


@torch.no_grad()
def restore_linear_weights(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name in snap:
            mod.weight.copy_(snap[name].to(mod.weight.device, non_blocking=True))


@torch.no_grad()
def apply_quant_config(
    model: nn.Module,
    snap: dict[str, torch.Tensor],
    cfg: QuantConfig,
    seed: int = 42,
    awq_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    skip_modules: set[str] | None = None,
) -> dict:
    """Apply QuantConfig in-place from clean BF16 snapshot and return weight error stats."""
    restore_linear_weights(model, snap)
    if cfg.fn is None and cfg.noise_match_fn is None:
        return {"mean_rel_rmse": 0.0, "max_abs_err": 0.0, "per_layer_rel_rmse": {}, "by_proj": {}}

    gen = torch.Generator(device="cuda").manual_seed(seed)
    total_err_sq = 0.0
    total_ref_sq = 0.0
    max_abs = 0.0
    per_layer_err: dict[int, list[float]] = {}
    by_proj_err: dict[str, list[float]] = {}
    awq_alphas: list[float] = []
    skip_modules = skip_modules or set()

    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if name == "lm_head" and not cfg.include_lm_head:
            continue
        if name in skip_modules:
            continue

        orig = snap[name].to(mod.weight.device, non_blocking=True)
        if cfg.noise_match_fn is not None:
            q_ref = cfg.noise_match_fn(orig)
            sigma = (q_ref.float() - orig.float()).pow(2).mean().sqrt().item()
            noise = torch.randn(orig.shape, generator=gen, device=orig.device, dtype=torch.float32) * sigma
            new_w = (orig.float() + noise).to(orig.dtype)
        elif cfg.use_awq:
            assert cfg.fn is not None and awq_stats is not None and name in awq_stats
            new_w, alpha = quantize_awq_linear(
                orig,
                awq_stats[name]["act_scale"],
                awq_stats[name]["x_sample"],
                cfg.fn,
            )
            awq_alphas.append(alpha)
        else:
            assert cfg.fn is not None
            new_w = cfg.fn(orig)

        diff = new_w.float() - orig.float()
        err_sq = float(diff.pow(2).sum().item())
        ref_sq = float(orig.float().pow(2).sum().item())
        rel_rmse = (err_sq / max(ref_sq, 1e-12)) ** 0.5
        cur_max = float(diff.abs().max().item())

        total_err_sq += err_sq
        total_ref_sq += ref_sq
        max_abs = max(max_abs, cur_max)

        parts = name.split(".")
        if "layers" in parts:
            idx = int(parts[parts.index("layers") + 1])
            per_layer_err.setdefault(idx, []).append(rel_rmse)
        proj = parts[-1]
        by_proj_err.setdefault(proj, []).append(rel_rmse)

        mod.weight.copy_(new_w)

    out = {
        "mean_rel_rmse": round((total_err_sq / max(total_ref_sq, 1e-12)) ** 0.5, 6),
        "max_abs_err": round(max_abs, 6),
        "per_layer_rel_rmse": {
            str(k): round(sum(v) / len(v), 6) for k, v in sorted(per_layer_err.items())
        },
        "by_proj": {
            k: round(sum(v) / len(v), 6) for k, v in sorted(by_proj_err.items())
        },
    }
    if awq_alphas:
        out["awq_mean_alpha"] = round(sum(awq_alphas) / len(awq_alphas), 3)
    return out
