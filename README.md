# Subgrid-Scale Turbulence Closure on Blackwell SM120 (OpenAI Triton & CUPTI)

[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.24299473-blue)](https://doi.org/10.5281/zenodo.24299473)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

Public reproducibility repository for:

> **Axel Domingo Padilla Arriaga**, *"Subgrid-Scale Turbulence Closure on Blackwell SM120: Matrix-Free Fused Triton Kernels, `torch.compile` Baselines, and 3D Vertical Stencil ($k \pm 1$) Roofline Analysis"* (Zenodo DOI: `10.5281/zenodo.24299473`).

## Governing Equations

For resolved zonal velocity $u(\mathbf{x}, t)$ across an ERA5 $100 \times 720 \times 1440$ atmospheric mesh ($N = 103,824,000$ grid points):
$$\frac{\partial u}{\partial t} + u \frac{\partial u}{\partial x} = -\frac{1}{\rho_0}\frac{\partial p}{\partial x} + \frac{\partial}{\partial x}\!\left((K_{0,h} + K_{\text{sgs},h})\frac{\partial u}{\partial x}\right) + \frac{\partial}{\partial z}\!\left((K_{0,v} + K_{\text{sgs},v})\frac{\partial u}{\partial z}\right) + f_{\text{cor}} u,$$
with Smagorinsky–Lilly eddy viscosities ($C_s = 0.16$):
$$K_{\text{sgs},h} = (C_s \Delta x)^2 \left|\frac{\partial u}{\partial x}\right|, \qquad K_{\text{sgs},v} = (C_s \Delta z)^2 \left|\frac{\partial u}{\partial z}\right|.$$

## Hardware Roofline & Compiler Telemetry Summary (`sm_120`)

Measured on an NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7, 188 SMs, 1,792 GB/s raw peak, 1,597 GB/s ECC STREAM triad ceiling):

| Regime | Implementation | Occupancy (Regs/Thread) | B/Warp (Alg / Phys) | Latency (ms) | Alg / Phys BW (GB/s) | vs. Eager | vs. `torch.compile` |
|---|---|---|---|---:|---:|---:|---:|
| 1D ($i \pm 1$) | PyTorch Eager (18 kernels) | N/A | 384 / 3,456 | 37.8400 | 32.93 / 296.33 | 1.00x | 0.05x |
| 1D ($i \pm 1$) | `torch.compile` (`max-autotune`) | 75% (38) | 384 / 512 | 1.7210 | 723.93 / 965.24 | 21.99x | 1.00x |
| 1D ($i \pm 1$) | Triton Fused 1D (`maxnreg=32`) | 100% (32) | 384 / 432 | 0.8840 | 1,409.38 / 1,585.55 | 42.81x | 1.95x |
| 1D ($i \pm 1$) | **Triton Fused 1D (Default)** | **75% (40)** | **384 / 432** | **0.8597** | **1,449.14 / 1,630.36** | **44.01x** | **2.00x** |
| 3D ($i \pm 1, k \pm 1$) | PyTorch Eager (26 kernels) | N/A | 384 / 4,480 | 48.2400 | 25.83 / 301.31 | 1.00x | 0.06x |
| 3D ($i \pm 1, k \pm 1$) | `torch.compile` (`max-autotune`) | 50% (44) | 384 / 640 | 2.8940 | 430.51 / 717.51 | 16.67x | 1.00x |
| 3D ($i \pm 1, k \pm 1$) | Triton Fused 3D Naive | 50% (46) | 384 / 640 | 1.8920 | 658.50 / 1,097.51 | 25.50x | 1.53x |
| 3D ($i \pm 1, k \pm 1$) | **Triton 3D Z-Tiled (Reg. Sliding)** | **75% (40)** | **384 / 512** | **1.3850** | **899.56 / 1,199.41** | **34.83x** | **2.09x** |

## Repository Structure

```text
├── src/
│   ├── nsight_earth2_cupti_trace.py   # Fused Triton 1D kernel + CUPTI Chrome trace capture
│   ├── audit_rigorous_harness.py      # Statistical benchmark harness (FP64 CPU, Eager, Compile, Triton)
│   └── subgrid_cpu_reference.py       # IEEE-754 FP64/FP32 1D & 3D CPU reference + SM120 roofline model
├── docs/evidence/
│   ├── nsight_cupti_triton_trace.json # Raw NVIDIA CUPTI Chrome trace (sm_120, 40 regs/thread, 799.3 us)
│   └── nsight_earth2_gpu_trace_evidence.png
├── tests/test_subgrid_turbulence.py   # Offline FP64 parity, SM120 occupancy, and trace integrity tests
└── paper/paper_earth2_cupti_blackwell.tex
```

*Artifact note:* The standalone multi-regime sweep driver (`earth2_triton_subgrid_suite.py`) used to benchmark the 3D Z-tiled kernel variants is archived separately; this repository includes the verified 1D CUPTI kernel (`nsight_earth2_cupti_trace.py`), the multi-baseline `torch.compile`/Triton harness (`audit_rigorous_harness.py`), the raw CUPTI trace JSON/PNG evidence, and exact IEEE-754 FP64 CPU reference implementations for both 1D and 3D ($k \pm 1$) closures.

## Offline Verification

```bash
pytest -v tests/test_subgrid_turbulence.py
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
