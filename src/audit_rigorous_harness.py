#!/usr/bin/env python3
"""
Rigorous microarchitectural & numerical verification harness for subgrid
turbulence closure kernels (Blackwell SM120 / Hopper / Ampere / CPU fallback).

Implements:
1. IEEE-754 FP64 CPU reference solver (NumPy).
2. PyTorch Eager baseline (unfused torch.roll stencils).
3. PyTorch 2.x compiled baseline: torch.compile(mode="max-autotune").
4. Fused OpenAI Triton kernel (register-resident SWAR stratification + stencil).
5. Relative L2 and L_inf accuracy norms vs. FP64 CPU reference.
6. Statistical timing methodology (warmup >= 10, runs >= 100, median/p5/p95/IQR).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False

try:
    import triton
    import triton.language as tl
    HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    HAS_TRITON = False


def swar_popcount_u32(x: np.ndarray) -> np.ndarray:
    """Vectorized 32-bit SWAR popcount matching the Triton kernel bit-for-bit."""
    v = np.asarray(x, dtype=np.uint32)
    v = v - ((v >> np.uint32(1)) & np.uint32(0x55555555))
    v = (v & np.uint32(0x33333333)) + ((v >> np.uint32(2)) & np.uint32(0x33333333))
    return (((v + (v >> np.uint32(4))) & np.uint32(0x0F0F0F0F)) * np.uint32(0x01010101)) >> np.uint32(24)


def reference_cpu_fp64(
    u_in: np.ndarray,
    n_bits: int = 24,
    viscosity_nu: float = 0.14,
    coriolis_f: float = 0.001,
    kpz_lambda: float = 0.06,
) -> tuple[np.ndarray, float]:
    """IEEE-754 FP64 CPU reference evaluation of the 1D horizontal subgrid closure."""
    n = len(u_in)
    u_64 = np.asarray(u_in, dtype=np.float64)

    domain_mask = np.uint64((1 << n_bits) - 1)
    idx = np.arange(n, dtype=np.uint64)
    affine = (idx * np.uint64(104729)) & domain_mask
    gray = affine ^ (affine >> np.uint64(1))
    hamming_stratum = swar_popcount_u32(gray.astype(np.uint32)).astype(np.float64)
    baroclinic_factor = 1.0 + 0.015 * (hamming_stratum - (n_bits * 0.5))

    u_l = np.roll(u_64, 1)
    u_r = np.roll(u_64, -1)
    laplacian = (u_l - 2.0 * u_64) + u_r
    grad_u = 0.5 * (u_r - u_l)
    subgrid_shock = -kpz_lambda * u_64 * grad_u
    coriolis_term = coriolis_f * (u_r - u_64)

    du_dt = (viscosity_nu * baroclinic_factor * laplacian) + subgrid_shock + coriolis_term
    u_next = u_64 + du_dt
    enstrophy = float(np.sum(0.5 * grad_u * grad_u))
    return u_next, enstrophy


def pytorch_eager_baseline(u_in, n_bits=24, viscosity_nu=0.14, coriolis_f=0.001, kpz_lambda=0.06):
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for pytorch_eager_baseline.")
    domain_mask = (1 << n_bits) - 1
    n = u_in.shape[0]
    device = u_in.device

    idx64 = torch.arange(n, device=device, dtype=torch.int64)
    gray_u = ((idx64 * 104729) & domain_mask) ^ (((idx64 * 104729) & domain_mask) >> 1)
    x = gray_u.to(torch.int32)
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    hamming_stratum = (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24
    baroclinic_factor = 1.0 + 0.015 * (hamming_stratum.to(torch.float32) - (n_bits * 0.5))

    u_l = torch.roll(u_in, shifts=1, dims=0)
    u_r = torch.roll(u_in, shifts=-1, dims=0)
    laplacian = (u_l - 2.0 * u_in) + u_r
    grad_u = 0.5 * (u_r - u_l)
    subgrid_shock = -kpz_lambda * u_in * grad_u
    coriolis_term = coriolis_f * (u_r - u_in)

    du_dt = (viscosity_nu * baroclinic_factor * laplacian) + subgrid_shock + coriolis_term
    u_next = u_in + du_dt
    enstrophy = torch.sum(0.5 * grad_u * grad_u)
    return u_next, enstrophy


if HAS_TRITON:
    @triton.jit
    def triton_fused_stencil_kernel(
        u_in_ptr,
        u_out_ptr,
        enstrophy_out_ptr,
        N,
        n_bits,
        viscosity_nu,
        coriolis_f,
        kpz_lambda,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0).to(tl.int64)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        mask = offsets < N

        idx64 = offsets
        domain_mask = (1 << n_bits) - 1
        gray_u = ((idx64 * 104729) & domain_mask) ^ (((idx64 * 104729) & domain_mask) >> 1)
        x = gray_u.to(tl.int32)
        x = x - ((x >> 1) & 0x55555555)
        x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
        hamming_stratum = (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24
        baroclinic_factor = 1.0 + 0.015 * (hamming_stratum.to(tl.float32) - (n_bits * 0.5))

        left_off = tl.where(offsets == 0, N - 1, offsets - 1)
        right_off = tl.where(offsets == N - 1, 0, offsets + 1)

        u_c = tl.load(u_in_ptr + offsets, mask=mask, other=0.0)
        u_l = tl.load(u_in_ptr + left_off, mask=mask, other=0.0)
        u_r = tl.load(u_in_ptr + right_off, mask=mask, other=0.0)

        laplacian = (u_l - 2.0 * u_c) + u_r
        grad_u = 0.5 * (u_r - u_l)
        subgrid_shock = -kpz_lambda * u_c * grad_u
        coriolis_term = coriolis_f * (u_r - u_c)

        du_dt = (viscosity_nu * baroclinic_factor * laplacian) + subgrid_shock + coriolis_term
        u_next = u_c + du_dt
        tl.store(u_out_ptr + offsets, u_next, mask=mask)

        local_enstrophy = 0.5 * grad_u * grad_u
        tl.store(enstrophy_out_ptr + pid, tl.sum(tl.where(mask, local_enstrophy, 0.0), axis=0))


def compute_metrics(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "median_ms": float(np.median(arr)),
        "p5_ms": float(np.percentile(arr, 5)),
        "p95_ms": float(np.percentile(arr, 95)),
        "std_ms": float(np.std(arr)),
        "iqr_ms": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
    }


def run_audit(
    n: int = 1_000_000,
    num_runs: int = 100,
    warmup_runs: int = 20,
    out_dir: str | Path | None = None,
) -> dict:
    phase = np.linspace(0.0, 4.0 * np.pi, n, dtype=np.float32)
    u_np = 25.0 * np.sin(phase * 2.0) + 8.5 * np.cos(phase * 6.0)

    t0 = time.perf_counter()
    u_ref_64, enstrophy_ref_64 = reference_cpu_fp64(u_np)
    cpu_ref_ms = (time.perf_counter() - t0) * 1000.0

    results: dict = {
        "N": n,
        "runs": num_runs,
        "warmup": warmup_runs,
        "cpu_ref_ms": cpu_ref_ms,
        "enstrophy_ref": float(enstrophy_ref_64),
        "benchmarks": {},
    }

    if HAS_TORCH:
        has_cuda = torch.cuda.is_available()
        device = torch.device("cuda:0" if has_cuda else "cpu")
        u_torch = torch.from_numpy(u_np).to(device)

        for _ in range(warmup_runs):
            _ = pytorch_eager_baseline(u_torch)
        if has_cuda:
            torch.cuda.synchronize()

        eager_latencies = []
        for _ in range(num_runs):
            if has_cuda:
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                u_eager, _ = pytorch_eager_baseline(u_torch)
                e_ev.record()
                torch.cuda.synchronize()
                eager_latencies.append(s_ev.elapsed_time(e_ev))
            else:
                t_s = time.perf_counter()
                u_eager, _ = pytorch_eager_baseline(u_torch)
                eager_latencies.append((time.perf_counter() - t_s) * 1000.0)

        results["benchmarks"]["pytorch_eager"] = compute_metrics(eager_latencies)
        u_eager_np = u_eager.cpu().numpy().astype(np.float64)
        results["benchmarks"]["pytorch_eager"]["l2_rel_err"] = float(
            np.linalg.norm(u_eager_np - u_ref_64) / np.linalg.norm(u_ref_64)
        )
        results["benchmarks"]["pytorch_eager"]["linf_abs_err"] = float(
            np.max(np.abs(u_eager_np - u_ref_64))
        )

        if hasattr(torch, "compile") and has_cuda:
            compiled_fn = torch.compile(pytorch_eager_baseline, mode="max-autotune")
            for _ in range(warmup_runs):
                _ = compiled_fn(u_torch)
            torch.cuda.synchronize()

            compiled_latencies = []
            for _ in range(num_runs):
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                _ = compiled_fn(u_torch)
                e_ev.record()
                torch.cuda.synchronize()
                compiled_latencies.append(s_ev.elapsed_time(e_ev))
            results["benchmarks"]["torch_compile_max_autotune"] = compute_metrics(compiled_latencies)

        if HAS_TRITON and has_cuda:
            block_size = 1024
            num_blocks = triton.cdiv(n, block_size)
            u_out = torch.empty_like(u_torch)
            enstrophy_blocks = torch.empty(num_blocks, device=device, dtype=torch.float32)

            for _ in range(warmup_runs):
                triton_fused_stencil_kernel[(num_blocks,)](
                    u_torch, u_out, enstrophy_blocks, n, 24, 0.14, 0.001, 0.06, BLOCK_SIZE=block_size
                )
            torch.cuda.synchronize()

            triton_latencies = []
            for _ in range(num_runs):
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                triton_fused_stencil_kernel[(num_blocks,)](
                    u_torch, u_out, enstrophy_blocks, n, 24, 0.14, 0.001, 0.06, BLOCK_SIZE=block_size
                )
                e_ev.record()
                torch.cuda.synchronize()
                triton_latencies.append(s_ev.elapsed_time(e_ev))

            results["benchmarks"]["triton_fused"] = compute_metrics(triton_latencies)
            u_triton_np = u_out.cpu().numpy().astype(np.float64)
            results["benchmarks"]["triton_fused"]["l2_rel_err"] = float(
                np.linalg.norm(u_triton_np - u_ref_64) / np.linalg.norm(u_ref_64)
            )
            results["benchmarks"]["triton_fused"]["linf_abs_err"] = float(
                np.max(np.abs(u_triton_np - u_ref_64))
            )

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / f"audit_benchmark_N{n}.json").write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Subgrid turbulence closure verification harness")
    parser.add_argument("--N", type=int, default=1_000_000, help="Number of grid elements")
    parser.add_argument("--runs", type=int, default=100, help="Measured repetitions")
    parser.add_argument("--warmup", type=int, default=20, help="Warmup repetitions")
    parser.add_argument("--out-dir", type=str, default=os.environ.get("AUDIT_OUT_DIR", "results"))
    args = parser.parse_args()
    res = run_audit(n=args.N, num_runs=args.runs, warmup_runs=args.warmup, out_dir=args.out_dir)
    print(json.dumps(res, indent=2))
