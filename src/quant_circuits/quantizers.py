"""Transparent, exact weight-only fake/simulated quantizers in pure PyTorch.

Every quantizer takes a 2D weight tensor W of shape [out_features, in_features],
quantizes and dequantizes it in float32, and returns the BF16 weight matrix
plus exact weight-space error metrics (relative RMSE, max abs error).

Why pure-PyTorch simulated weight quantization here?
1. Exact mathematical fidelity for every format (FP8 E4M3fn, INT8, NF4, INT4,
   Blackwell FP4 E2M1) independent of kernel availability on A100/L4/G4.
2. In-place weight swapping on a single loaded BF16 model takes <0.2s per format.
3. Every line of quantization math is readable and auditable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn

# Exact 16-level NormalFloat4 (NF4) quantile codebook from Dettmers et al. (QLoRA)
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

# Exact OCP / Blackwell NVFP4 E2M1 representable values (normalized to [-1, 1] by /6.0)
FP4_E2M1_LEVELS = [
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5,
    0.0,
    0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
]


def _quantize_symmetric_int(w: torch.Tensor, bits: int, group_size: int | None) -> torch.Tensor:
    """Symmetric uniform integer quantization along the last dimension."""
    qmax = (1 << (bits - 1)) - 1  # 127 for INT8, 7 for INT4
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


def _quantize_codebook(
    w: torch.Tensor,
    levels: list[float],
    max_level: float,
    group_size: int,
    row_chunk: int = 1024,
) -> torch.Tensor:
    """Block-wise absmax scaling + nearest-level codebook quantization (NF4 / FP4 E2M1)."""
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
        # Nearest codebook value
        idx = (normed.unsqueeze(-1) - codebook).abs().argmin(dim=-1)
        deq = codebook[idx] * scale
        out[start:end] = deq.view(end - start, wf.shape[1])

    if pad:
        out = out[:, :in_features]
    return out.view(orig_shape).to(w.dtype)


def quantize_fp8_e4m3_pc(w: torch.Tensor) -> torch.Tensor:
    """Per-output-channel FP8 E4M3fn (max finite = 448.0)."""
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


def quantize_int4_pc(w: torch.Tensor) -> torch.Tensor:
    return _quantize_symmetric_int(w, bits=4, group_size=None)


@dataclass(frozen=True)
class QuantConfig:
    name: str
    label: str
    bits_effective: float
    fn: Callable[[torch.Tensor], torch.Tensor] | None
    include_lm_head: bool = False
    noise_match_fn: Callable[[torch.Tensor], torch.Tensor] | None = None


QUANT_CONFIGS: list[QuantConfig] = [
    QuantConfig("bf16", "BF16 (ref)", 16.0, None),
    QuantConfig("fp8_e4m3_pc", "FP8 E4M3 (per-ch)", 8.0, quantize_fp8_e4m3_pc),
    QuantConfig("int8_pc", "INT8 (per-ch)", 8.0, quantize_int8_pc),
    QuantConfig("fp4_e2m1_g16", "FP4 E2M1 (g16 / NVFP4)", 5.0, quantize_fp4_e2m1_g16),
    QuantConfig("nf4_g64", "NF4 (g64)", 4.25, quantize_nf4_g64),
    QuantConfig("int4_g32", "INT4 (g32)", 4.5, quantize_int4_g32),
    QuantConfig("int4_g128", "INT4 (g128)", 4.125, quantize_int4_g128),
    QuantConfig("int4_g128_lmhead", "INT4 (g128 + lm_head)", 4.125, quantize_int4_g128, include_lm_head=True),
    QuantConfig("int4_pc", "INT4 (per-ch)", 4.0, quantize_int4_pc),
    QuantConfig(
        "noise_matched_int4_g128",
        "Gaussian noise (=INT4 g128 MSE)",
        16.0,
        None,
        noise_match_fn=quantize_int4_g128,
    ),
]


def snapshot_linear_weights(model: nn.Module) -> dict[str, torch.Tensor]:
    """Snapshot all nn.Linear weights on device (fast on 80 GB VRAM) for instant restore."""
    snap: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            snap[name] = mod.weight.detach().clone()
    return snap


@torch.no_grad()
def restore_linear_weights(model: nn.Module, snap: dict[str, torch.Tensor]) -> None:
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and name in snap:
            mod.weight.copy_(snap[name])


@torch.no_grad()
def apply_quant_config(
    model: nn.Module,
    snap: dict[str, torch.Tensor],
    cfg: QuantConfig,
    seed: int = 42,
) -> dict:
    """Apply a QuantConfig in-place from clean BF16 snapshot and return weight error stats."""
    restore_linear_weights(model, snap)
    if cfg.fn is None and cfg.noise_match_fn is None:
        return {"mean_rel_rmse": 0.0, "max_abs_err": 0.0, "per_layer_rel_rmse": {}, "by_proj": {}}

    gen = torch.Generator(device="cuda").manual_seed(seed)
    total_err_sq = 0.0
    total_ref_sq = 0.0
    max_abs = 0.0
    per_layer_err: dict[int, list[float]] = {}
    by_proj_err: dict[str, list[float]] = {}

    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if name == "lm_head" and not cfg.include_lm_head:
            continue

        orig = snap[name]
        if cfg.noise_match_fn is not None:
            q_ref = cfg.noise_match_fn(orig)
            sigma = (q_ref.float() - orig.float()).pow(2).mean().sqrt().item()
            noise = torch.randn(orig.shape, generator=gen, device=orig.device, dtype=torch.float32) * sigma
            new_w = (orig.float() + noise).to(orig.dtype)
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

        # Parse layer index and projection name (e.g. model.layers.12.mlp.down_proj)
        parts = name.split(".")
        if "layers" in parts:
            idx = int(parts[parts.index("layers") + 1])
            per_layer_err.setdefault(idx, []).append(rel_rmse)
        proj = parts[-1]
        by_proj_err.setdefault(proj, []).append(rel_rmse)

        mod.weight.copy_(new_w)

    return {
        "mean_rel_rmse": round((total_err_sq / max(total_ref_sq, 1e-12)) ** 0.5, 6),
        "max_abs_err": round(max_abs, 6),
        "per_layer_rel_rmse": {
            str(k): round(sum(v) / len(v), 6) for k, v in sorted(per_layer_err.items())
        },
        "by_proj": {
            k: round(sum(v) / len(v), 6) for k, v in sorted(by_proj_err.items())
        },
    }
