"""
IEEE-754 FP64 / FP32 CPU reference solvers for the 1D horizontal (i +/- 1)
and 3D vertical-coupled (i +/- 1, k +/- 1) Smagorinsky-Lilly subgrid turbulence
closure operators, plus Blackwell SM120 warp-occupancy and traffic-roofline models.
"""

from __future__ import annotations

import math
import numpy as np


# Blackwell SM120 architectural parameters (RTX PRO 6000 Blackwell Server Edition)
SM120_REGS_PER_SM = 65_536
SM120_MAX_WARPS_PER_SM = 64
SM120_WARP_SIZE = 32
SM120_RAW_GDDR7_GBS = 1792.0
SM120_ECC_STREAM_GBS = 1597.0


def smagorinsky_1d_closure(
    u: np.ndarray,
    dp_dx: np.ndarray,
    dx: float = 25_000.0,
    rho0: float = 1.225,
    k0_h: float = 1.0e4,
    cs: float = 0.16,
    f_cor: float = 1.0e-4,
    dtype=np.float64,
) -> np.ndarray:
    """
    Evaluate the 1D horizontal zonal momentum tendency (Eq. 1-3):
      du/dt = -u du/dx - (1/rho0) dp/dx + (k0_h + (cs*dx)^2 |du/dx|) d2u/dx2 + f_cor * u
    with periodic horizontal boundary conditions (i +/- 1).
    """
    u_t = np.asarray(u, dtype=dtype)
    p_t = np.asarray(dp_dx, dtype=dtype)
    inv_2dx = dtype(0.5 / dx)
    inv_dx2 = dtype(1.0 / (dx * dx))
    cs_dx_sq = dtype((cs * dx) ** 2)

    u_l = np.roll(u_t, 1, axis=-1)
    u_r = np.roll(u_t, -1, axis=-1)
    du_dx = (u_r - u_l) * inv_2dx
    d2u_dx2 = (u_r - dtype(2.0) * u_t + u_l) * inv_dx2

    k_sgs_h = cs_dx_sq * np.abs(du_dx)
    diff_h = (dtype(k0_h) + k_sgs_h) * d2u_dx2
    adv = -u_t * du_dx
    pgf = -(dtype(1.0 / rho0)) * p_t
    cor = dtype(f_cor) * u_t
    return adv + pgf + diff_h + cor


def smagorinsky_3d_closure(
    u: np.ndarray,
    dp_dx: np.ndarray,
    dx: float = 25_000.0,
    dz: float = 500.0,
    rho0: float = 1.225,
    k0_h: float = 1.0e4,
    k0_v: float = 10.0,
    cs: float = 0.16,
    f_cor: float = 1.0e-4,
    dtype=np.float64,
) -> np.ndarray:
    """
    Evaluate the 3D (k, j, i) Smagorinsky-Lilly closure coupling horizontal (i +/- 1)
    and vertical isobaric level (k +/- 1) stencils with zero-flux clamping at top/bottom.
    """
    u_t = np.asarray(u, dtype=dtype)
    tend_h = smagorinsky_1d_closure(
        u_t, dp_dx, dx=dx, rho0=rho0, k0_h=k0_h, cs=cs, f_cor=f_cor, dtype=dtype
    )

    inv_2dz = dtype(0.5 / dz)
    inv_dz2 = dtype(1.0 / (dz * dz))
    cs_dz_sq = dtype((cs * dz) ** 2)

    # Zero-gradient clamping at vertical boundaries k=0 and k=K-1
    u_dn = np.concatenate([u_t[:1], u_t[:-1]], axis=0)
    u_up = np.concatenate([u_t[1:], u_t[-1:]], axis=0)

    du_dz = (u_up - u_dn) * inv_2dz
    d2u_dz2 = (u_up - dtype(2.0) * u_t + u_dn) * inv_dz2
    k_sgs_v = cs_dz_sq * np.abs(du_dz)
    diff_v = (dtype(k0_v) + k_sgs_v) * d2u_dz2
    return tend_h + diff_v


def sm120_occupancy(regs_per_thread: int, warps_per_block: int = 8) -> dict[str, float]:
    """Compute exact Blackwell SM120 register-limited active warps and occupancy fraction."""
    raw_warps = SM120_REGS_PER_SM // (regs_per_thread * SM120_WARP_SIZE)
    max_blocks = min(raw_warps, SM120_MAX_WARPS_PER_SM) // warps_per_block
    active_warps = min(max_blocks * warps_per_block, SM120_MAX_WARPS_PER_SM)
    return {
        "regs_per_thread": float(regs_per_thread),
        "raw_warps_per_sm": float(raw_warps),
        "active_warps_per_sm": float(active_warps),
        "occupancy_pct": 100.0 * active_warps / SM120_MAX_WARPS_PER_SM,
    }


def warp_roofline_bandwidth_gbs(n_points: int, bytes_per_warp: int, latency_ms: float) -> float:
    """Compute effective bandwidth in GB/s from grid size, bytes/warp, and kernel latency."""
    bytes_per_point = bytes_per_warp / SM120_WARP_SIZE
    total_bytes = n_points * bytes_per_point
    return (total_bytes / (latency_ms / 1000.0)) / 1e9


def error_summary(pred_fp32: np.ndarray, ref_fp64: np.ndarray) -> dict[str, float]:
    """Compute max absolute, normalized max absolute, and relative L2 errors vs FP64."""
    p = np.asarray(pred_fp32, dtype=np.float64)
    r = np.asarray(ref_fp64, dtype=np.float64)
    diff = np.abs(p - r)
    max_abs = float(np.max(diff))
    ref_max = float(np.max(np.abs(r)))
    norm_max_abs = max_abs / ref_max if ref_max > 0 else 0.0
    rel_l2 = float(np.linalg.norm(p - r) / np.linalg.norm(r))
    return {
        "max_abs": max_abs,
        "norm_max_abs": norm_max_abs,
        "rel_l2": rel_l2,
    }
