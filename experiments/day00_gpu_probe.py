"""Day 0: GPU Hardware, Precision Capability & Roofline Probe.

Checks:
1. Exact GPU model, SM compute capability, VRAM, CUDA & PyTorch stack.
2. Native precision support (BF16, FP8 scaled_mm, Blackwell NVFP4 indicator).
3. Quick empirical roofline micro-benchmarks:
   - HBM memory bandwidth (GB/s) via large tensor copy
   - BF16 GEMM throughput (TFLOP/s) on 4096x4096 matmul
   - FP8 GEMM throughput (TFLOP/s) + numerical max abs error vs FP32 (if supported)
4. Installed quantization/interp libraries + Hugging Face connectivity check.

Writes a compact JSON receipt to results/day00_gpu_probe.json.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _time_cuda(fn, warmup: int = 10, iters: int = 50) -> float:
    """Return median execution time in milliseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def benchmark_hbm_bandwidth() -> dict:
    """Measure effective HBM read+write bandwidth using a ~512 MB tensor copy."""
    num_elems = 128 * 1024 * 1024  # 128M float32 = 512 MB
    src = torch.empty(num_elems, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    ms = _time_cuda(lambda: dst.copy_(src), warmup=5, iters=30)
    # 512 MB read + 512 MB write = 1024 MB transferred
    bytes_moved = src.numel() * src.element_size() * 2
    gb_per_s = (bytes_moved / 1e9) / (ms / 1e3)
    del src, dst
    torch.cuda.empty_cache()
    return {"median_ms": round(ms, 3), "effective_gb_s": round(gb_per_s, 1)}


def benchmark_bf16_gemm(n: int = 4096) -> dict:
    """Measure BF16 GEMM TFLOP/s and error vs FP32 reference."""
    a_fp32 = torch.randn(n, n, device="cuda", dtype=torch.float32) * 0.02
    b_fp32 = torch.randn(n, n, device="cuda", dtype=torch.float32) * 0.02
    ref = a_fp32 @ b_fp32

    a = a_fp32.to(torch.bfloat16)
    b = b_fp32.to(torch.bfloat16)
    ms = _time_cuda(lambda: torch.matmul(a, b), warmup=10, iters=50)
    out = (a @ b).float()

    flops = 2.0 * n * n * n
    tflops = (flops / 1e12) / (ms / 1e3)
    max_abs_err = float((out - ref).abs().max().item())
    rel_rmse = float(torch.linalg.norm(out - ref) / torch.linalg.norm(ref))

    del a_fp32, b_fp32, ref, a, b, out
    torch.cuda.empty_cache()
    return {
        "shape": [n, n, n],
        "median_ms": round(ms, 3),
        "tflops": round(tflops, 1),
        "max_abs_err_vs_fp32": round(max_abs_err, 6),
        "rel_rmse_vs_fp32": round(rel_rmse, 6),
    }


def benchmark_fp8_gemm(n: int = 4096) -> dict:
    """Test native FP8 (float8_e4m3fn) _scaled_mm throughput and error vs FP32."""
    if not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
        return {"supported": False, "reason": "PyTorch build lacks float8_e4m3fn/_scaled_mm"}

    major, minor = torch.cuda.get_device_capability()
    if (major, minor) < (8, 9):
        return {
            "supported": False,
            "reason": f"Compute capability sm_{major}{minor} < sm_89 (Ada/Hopper/Blackwell required)",
        }

    try:
        a_fp32 = torch.randn(n, n, device="cuda", dtype=torch.float32) * 0.02
        b_fp32 = torch.randn(n, n, device="cuda", dtype=torch.float32) * 0.02
        ref = a_fp32 @ b_fp32

        # Per-tensor dynamic scaling into FP8 E4M3 max range (448.0)
        fp8_max = 448.0
        scale_a = (a_fp32.abs().max() / fp8_max).clamp(min=1e-12).to(torch.float32)
        scale_b = (b_fp32.abs().max() / fp8_max).clamp(min=1e-12).to(torch.float32)
        a_fp8 = (a_fp32 / scale_a).to(torch.float8_e4m3fn)
        # _scaled_mm expects column-major second operand (transpose of contiguous)
        b_fp8_t = (b_fp32.t().contiguous() / scale_b).to(torch.float8_e4m3fn).t()

        def run_fp8():
            return torch._scaled_mm(
                a_fp8,
                b_fp8_t,
                scale_a=scale_a,
                scale_b=scale_b,
                out_dtype=torch.bfloat16,
            )

        out = run_fp8()
        if isinstance(out, tuple):
            out = out[0]
        ms = _time_cuda(run_fp8, warmup=10, iters=50)

        out_f32 = out.float()
        flops = 2.0 * n * n * n
        tflops = (flops / 1e12) / (ms / 1e3)
        max_abs_err = float((out_f32 - ref).abs().max().item())
        rel_rmse = float(torch.linalg.norm(out_f32 - ref) / torch.linalg.norm(ref))

        del a_fp32, b_fp32, ref, a_fp8, b_fp8_t, out, out_f32
        torch.cuda.empty_cache()
        return {
            "supported": True,
            "shape": [n, n, n],
            "median_ms": round(ms, 3),
            "tflops": round(tflops, 1),
            "max_abs_err_vs_fp32": round(max_abs_err, 6),
            "rel_rmse_vs_fp32": round(rel_rmse, 6),
        }
    except Exception as exc:
        return {"supported": False, "reason": str(exc)}


def probe_hf_access(model_id: str = "Qwen/Qwen3-0.6B") -> dict:
    """Quick lightweight check that Hugging Face Hub downloads work fast."""
    t0 = time.perf_counter()
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(model_id)
        dt = time.perf_counter() - t0
        return {
            "ok": True,
            "model_id": model_id,
            "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
            "hidden_size": getattr(cfg, "hidden_size", None),
            "elapsed_sec": round(dt, 2),
        }
    except Exception as exc:
        return {"ok": False, "model_id": model_id, "error": str(exc)}


def main() -> None:
    report: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        major, minor = torch.cuda.get_device_capability(0)
        sm = f"sm_{major}{minor}"
        arch_notes = {
            (7, 5): "Turing (T4) — FP16/INT8, no native BF16/FP8",
            (8, 0): "Ampere (A100) — native BF16/TF32, emulated FP8",
            (8, 9): "Ada Lovelace (L4/L40S) — native BF16 + FP8",
            (9, 0): "Hopper (H100) — native BF16 + FP8 Transformer Engine",
            (10, 0): "Blackwell Datacenter (B200) — native BF16 + FP8 + NVFP4",
            (12, 0): "Blackwell Workstation/Server (RTX PRO 6000 / G4) — native BF16 + FP8 + NVFP4",
        }
        report["gpu"] = {
            "name": props.name,
            "vram_gb": round(props.total_memory / (1024**3), 2),
            "compute_capability": sm,
            "sm_count": props.multi_processor_count,
            "bf16_supported": torch.cuda.is_bf16_supported(),
            "fp8_hw_capable": (major, minor) >= (8, 9),
            "nvfp4_hw_capable": major >= 10,
            "arch_note": arch_notes.get((major, minor), f"CUDA {sm}"),
        }

        print(f"GPU: {props.name} ({report['gpu']['vram_gb']} GB, {sm}, {props.multi_processor_count} SMs)")
        print(f"Arch: {report['gpu']['arch_note']}")

        report["benchmarks"] = {
            "hbm_bandwidth": benchmark_hbm_bandwidth(),
            "bf16_gemm": benchmark_bf16_gemm() if torch.cuda.is_bf16_supported() else {"supported": False},
            "fp8_gemm": benchmark_fp8_gemm(),
        }
    else:
        print("WARNING: No CUDA GPU detected! Switch Runtime -> Change runtime type -> GPU.")

    pkgs = [
        "transformers",
        "accelerate",
        "bitsandbytes",
        "torchao",
        "triton",
        "datasets",
        "circuit-tracer",
        "nnsight",
    ]
    report["packages"] = {p: _pkg_version(p) for p in pkgs}
    report["hf_probe"] = probe_hf_access()

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "day00_gpu_probe.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")

    print("\n" + "=" * 60)
    print("DAY 0 GPU PROBE RECEIPT (saved to results/day00_gpu_probe.json)")
    print("=" * 60)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
