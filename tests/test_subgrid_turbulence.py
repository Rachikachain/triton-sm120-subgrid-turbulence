from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import audit_rigorous_harness as harness
import subgrid_cpu_reference as ref


def test_1d_smagorinsky_fp32_matches_fp64_reference():
    # Baroclinic jet stream profile on 2D lat-lon slice (64 x 256)
    n_lat, n_lon = 64, 256
    lat = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_lat)[:, None]
    lon = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)[None, :]
    u64 = 25.0 * np.cos(lat) ** 2 + 8.5 * np.sin(4.0 * lon) * np.cos(2.0 * lat)
    dp_dx64 = -1.2e-3 * np.cos(2.0 * lon) * np.cos(lat)

    ref64 = ref.smagorinsky_1d_closure(u64, dp_dx64, dtype=np.float64)
    out32 = ref.smagorinsky_1d_closure(u64.astype(np.float32), dp_dx64.astype(np.float32), dtype=np.float32)

    errs = ref.error_summary(out32, ref64)
    assert errs["norm_max_abs"] < 1.0e-6
    assert errs["rel_l2"] < 1.0e-6


def test_3d_vertical_smagorinsky_fp32_matches_fp64_reference():
    # 3D ERA5-like vertical column profile (20 levels x 32 lat x 64 lon)
    k_lvl, n_lat, n_lon = 20, 32, 64
    z = np.linspace(0.0, 1.0, k_lvl)[:, None, None]
    lat = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_lat)[None, :, None]
    lon = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)[None, None, :]
    u64 = (10.0 + 30.0 * z * (1.0 - 0.3 * z)) * np.cos(lat) ** 2 + 5.0 * np.sin(3.0 * lon)
    dp_dx64 = -1.0e-3 * np.sin(lon) * np.cos(lat) * np.ones_like(z)

    ref64 = ref.smagorinsky_3d_closure(u64, dp_dx64, dtype=np.float64)
    out32 = ref.smagorinsky_3d_closure(u64.astype(np.float32), dp_dx64.astype(np.float32), dtype=np.float32)

    errs = ref.error_summary(out32, ref64)
    assert errs["norm_max_abs"] < 2.0e-6
    assert errs["rel_l2"] < 2.0e-6


def test_harness_reference_cpu_fp64_and_swar_parity():
    n = 4096
    phase = np.linspace(0.0, 4.0 * np.pi, n, dtype=np.float32)
    u = 25.0 * np.sin(phase * 2.0) + 8.5 * np.cos(phase * 6.0)
    u_next, enstrophy = harness.reference_cpu_fp64(u, n_bits=24)

    assert u_next.shape == (n,)
    assert np.all(np.isfinite(u_next))
    assert enstrophy > 0.0

    # Verify SWAR popcount matches Python int.bit_count() across all indices
    mask = (1 << 24) - 1
    idx = np.arange(n, dtype=np.uint64)
    gray = ((idx * np.uint64(104729)) & np.uint64(mask)) ^ (
        ((idx * np.uint64(104729)) & np.uint64(mask)) >> np.uint64(1)
    )
    swar = harness.swar_popcount_u32(gray.astype(np.uint32))
    exact = np.array([int(v).bit_count() for v in gray], dtype=np.uint32)
    assert np.array_equal(swar, exact)


def test_blackwell_sm120_occupancy_and_roofline_math():
    occ40 = ref.sm120_occupancy(40, warps_per_block=8)
    assert occ40["raw_warps_per_sm"] == 51.0
    assert occ40["active_warps_per_sm"] == 48.0
    assert math.isclose(occ40["occupancy_pct"], 75.0, rel_tol=1e-9)

    occ32 = ref.sm120_occupancy(32, warps_per_block=8)
    assert occ32["active_warps_per_sm"] == 64.0
    assert math.isclose(occ32["occupancy_pct"], 100.0, rel_tol=1e-9)

    # Verify Table 1 algorithmic vs physical bandwidth accounting for N=103,824,000 at 0.8597 ms
    n_era5 = 103_824_000
    alg_bw = ref.warp_roofline_bandwidth_gbs(n_era5, 384, 0.8597)
    phys_bw = ref.warp_roofline_bandwidth_gbs(n_era5, 432, 0.8597)
    assert abs(alg_bw - 1449.21) < 1.0
    assert abs(phys_bw - 1630.36) < 1.0


def test_cupti_hardware_trace_artifact_integrity():
    trace_path = REPO_ROOT / "docs" / "evidence" / "nsight_cupti_triton_trace.json"
    png_path = REPO_ROOT / "docs" / "evidence" / "nsight_earth2_gpu_trace_evidence.png"
    assert trace_path.exists()
    assert png_path.exists() and png_path.stat().st_size > 100_000

    trace = json.loads(trace_path.read_text(encoding="utf-8"))
    dev = trace["deviceProperties"][0]
    assert dev["computeMajor"] == 12 and dev["computeMinor"] == 0
    assert dev["numSms"] == 188
    assert dev["regsPerMultiprocessor"] == 65536

    kernels = [
        e for e in trace["traceEvents"]
        if e.get("cat") == "kernel" and e.get("name") == "earth2_meru_subgrid_closure_kernel"
    ]
    assert len(kernels) == 1
    assert kernels[0]["args"]["registers per thread"] == 40
    assert kernels[0]["dur"] < 1000.0  # < 1.0 ms (799.319 us recorded in trace)
