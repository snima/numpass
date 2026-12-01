<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/numpass-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/numpass-logo-light.svg">
    <img alt="numpass logo" src="assets/numpass-logo-light.svg" width="310">
  </picture>
</p>

[![CI](https://github.com/snima/numpass/actions/workflows/ci.yml/badge.svg)](https://github.com/snima/numpass/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

**Same binary, different numbers.** `numpass` (Numerical Passport) is a CLI and CI verification tool for checking numerical portability across RISC-V Vector (RVV 1.0) vector lengths.

A single Vector-Length Agnostic (VLA) `RV64GCV` binary runs legally on hardware with `VLEN = 128, 256, 512, 1024`. ISA compliance does not guarantee numerical portability. Because VLA strip-mining groups floating-point accumulations into `VLMAX = (VLEN * LMUL) / SEW` lanes, the same static ELF binary can produce different IEEE-754 results, extra solver iterations, or broken contracts when moved to a core with a different `VLEN`. This happens even when the final reduction uses ordered `vfredosum`.

<p align="center">
  <img src="assets/numpass-architecture.svg" alt="One static RV64GCV binary produces different iteration counts and memory traffic across VLEN 128, 256, 512, and 1024" width="100%">
</p>

## What numpass does

- Runs an unmodified `RV64GCV` ELF binary across a list of `VLEN` values (currently via `qemu-riscv64-static`; Spike and native RVV hardware backends are on the roadmap).
- Hashes the executable (`SHA-256`) and reads its ELF metadata so every run is tied to the exact same binary.
- Checks outputs against a YAML numerical contract (`absolute_error`, `relative_error`, `max_ulp_diff`, `max_cross_vlen_spread`, `finite_output`, and custom application metrics like `iterations`, `converged`, or `orthogonality_loss`).
- Decodes lossless IEEE-754 bit patterns (`fp32_bits`, `fp64_bits`, `hex_float`) for exact ULP distance calculations.
- Locates the first step where two `VLEN` runs diverge (`numpass divergence`) by aligning stage checkpoints.
- Inspects RVV disassembly (`numpass observe`) to count floating-point accumulation, widening (`vfwadd`/`vfwmacc`), reduction (`vfredosum`/`vfredusum`), and memory stride instructions.
- Returns standard CI exit codes (`0` pass, `1` contract violation, `2` execution or configuration error) and writes Terminal, JSON, and HTML reports.

## Quick start

### 1. Compare outputs across VLENs

```bash
PYTHONPATH=src python3 -m numpass.cli compare ./kernels/bin/dot \
    --vlen 128,256,512,1024 \
    --args "fma 4096 100 7" \
    --observe
```

### 2. Verify against a YAML contract (CI gate)

```bash
PYTHONPATH=src python3 -m numpass.cli verify ./kernels/bin/cg_rvv \
    --contract contracts/cg_2d_pde.yaml \
    --observe \
    --json results/raw/verify_cg_fp32.json \
    --html results/processed/verify_cg_fp32.html
```

Exit codes:
- `0`: all tested `VLEN` configurations satisfy the contract.
- `1`: at least one `VLEN` configuration violated the contract.
- `2`: binary, backend, or configuration error.

### 3. Find the first divergence step

```bash
PYTHONPATH=src python3 -m numpass.cli divergence ./kernels/bin/cg_rvv \
    --vlen 128,256,512,1024 \
    --args "fp32 64 1000 1e-6 200"
```

### 4. Inspect static RVV instructions

```bash
PYTHONPATH=src python3 -m numpass.cli observe ./kernels/bin/cg_rvv
```

## Empirical results (RV64GCV on QEMU 8.2.2)

Each row runs one static `RV64GCV` ELF binary compiled with GCC 14.2.0 (`-march=rv64gcv -O2`) across `VLEN = 128, 256, 512, 1024`:

| Experiment | Mode | VLEN=128 | VLEN=256 | VLEN=512 | VLEN=1024 | Outcome |
|---|---|---:|---:|---:|---:|---|
| Vector Sum (`vsum`, `vfredosum`) | `osum` | `-37538.53` | `-37538.58` | `-37539.72` | `-37538.14` | 4 distinct values (405 ULPs) |
| Dot Product (`dot`, `N=4096`) | `fma` (`vfmacc.vv`) | `13.03% err` (FAIL) | `2.69% err` (PASS) | `7.42% err` (FAIL) | `7.55% err` (FAIL) | FAIL (2.1M ULPs) |
| Dot Product (`dot`, `N=4096`) | `widen` (`vfwmacc.vv`) | `7.4e-9 err` (PASS) | `7.4e-9 err` (PASS) | `7.4e-9 err` (PASS) | `7.4e-9 err` (PASS) | PASS (0 ULPs, 0 extra bytes) |
| 2D PDE Conjugate Gradient (`64x64`, `tol=1e-6`) | `fp32` | `43 it / 16.94 MB` (FAIL) | `43 it / 16.94 MB` (FAIL) | `43 it / 16.94 MB` (FAIL) | `36 it / 14.19 MB` (PASS) | FAIL (+19.4% traffic) |
| 2D PDE Conjugate Gradient (`64x64`, `tol=1e-6`) | `widen_dot` | `36 it / 14.19 MB` (PASS) | `36 it / 14.19 MB` (PASS) | `36 it / 14.19 MB` (PASS) | `36 it / 14.19 MB` (PASS) | PASS (0 ULPs, -16.2% traffic) |
| Modified Gram-Schmidt (`m=512, k=18`) | `fp32` | `0.01685` (PASS) | `0.01861` (PASS) | `0.01530` (PASS) | `0.02505` (FAIL) | FAIL (VLEN=1024 worst) |
| Modified Gram-Schmidt (`m=512, k=18`) | `widen_dot` | `0.00957` (PASS) | `0.00957` (PASS) | `0.00957` (PASS) | `0.00957` (PASS) | PASS (0 ULPs, 2.6x lower loss) |

Full tables and 80-digit `mpmath` reference checks are in [results/processed/summary_tables.md](results/processed/summary_tables.md) and [results/processed/independent_mpmath_verification.json](results/processed/independent_mpmath_verification.json). An interactive lane-partitioning demo is in [docs/index.html](docs/index.html).

## Case study: catching a real VLA stencil-overlap bug

During development of `cg_rvv` in `widen_dot` mode, all inner products were widened to FP64 (`vfwmacc.vv`), so we expected 0-ULP agreement across `VLEN`. Instead, `numpass` reported four different residuals.

The bug was in `rvv_apply_A_fp32`: the loop wrote `y[row + k .. row + k + vl - 1]` (east neighbor) and read `y[row + k + 1 .. row + k + vl]` (west neighbor) inside the same strip-mined loop. Because the ranges overlapped by `vl - 1` elements, the stencil update order depended on `VLEN`. Splitting the east and west updates into two non-overlapping loops collapsed all four `VLEN` runs to bit-identical outputs (`0 ULPs`). The buggy source, fixed source, diff, and regression test are in [case_studies/stencil_overlap_bug/](case_studies/stencil_overlap_bug/).

## Reproducing the experiments

```bash
# 1. Build the RV64GCV cross-compiler container (GCC 14.2.0 + binutils 2.44)
docker build -t numpass-rvv-toolchain -f Dockerfile.toolchain .

# 2. Cross-compile all RV64GCV kernels
docker run --rm -u $(id -u):$(id -g) -v "$PWD/kernels:/work" numpass-rvv-toolchain make all

# 3. Run the E1-E6 experimental sweep and plots
python3 experiments/run_all.py
python3 experiments/analyze_and_plot.py

# 4. Run unit and end-to-end QEMU tests
PYTHONPATH=src pytest -v
```

## Repository layout

- `src/numpass/`: CLI, QEMU backend, collector, contract evaluator, divergence detector, static RVV observatory, and reporters.
- `kernels/`: VLA `RV64GCV` C kernels (`vsum`, `dot`, `cg_rvv`, `mgs_rvv`) written with `<riscv_vector.h>` intrinsics.
- `benchmarks/external/`: GCC auto-vectorized C benchmarks (FIR energy, PolyBench BiCG).
- `case_studies/stencil_overlap_bug/`: Buggy vs. fixed CG stencil, patch diff, and regression test.
- `contracts/`: Declarative YAML numerical contracts.
- `experiments/`: Sweep runner, `mpmath` verifier, and plotting scripts.
- `results/`: Raw JSON records, processed tables, and plots.
- `docs/index.html`: Static HTML visualizer for lane partitioning and empirical results.
- `research/`: Literature notes, mathematical background, and research logbook.
- `PROPOSAL.md`: One-page project overview and proposal visual (`assets/numpass-proposal-overview.svg`).

## Coverage and limitations

A `PASS` verdict covers only the tested binary, input arguments, backend, and `VLEN` list. It is not a formal proof of numerical correctness for arbitrary inputs or microarchitectures. QEMU wall time is logged for diagnostics only and is never treated as silicon latency.
