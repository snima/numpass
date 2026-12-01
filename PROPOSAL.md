# numpass: Numerical Passport for RISC-V Vector (RVV) Software

**Author:** Nima Sahraneshinsamani  
**Repository:** https://github.com/snima/numpass

![numpass project overview](assets/numpass-proposal-overview.svg)

## Summary

RISC-V Vector (RVV 1.0) lets developers ship a single Vector-Length Agnostic (VLA) `RV64GCV` binary that executes legally on cores with `VLEN = 128, 256, 512, 1024`. ISA compliance guarantees that the binary runs without faulting, not that it produces the same floating-point numbers or meets the same accuracy budget.

`numpass` is an open-source CLI and CI verification tool that runs an unmodified `RV64GCV` binary across multiple `VLEN` configurations, checks outputs against declarative YAML numerical contracts, locates the first execution step where bit patterns diverge, and inspects RVV instructions statically.

## Problem

In VLA strip-mining loops (`vfadd.vv`, `vfmacc.vv`), input elements are partitioned into `VLMAX = (VLEN * LMUL) / SEW` parallel accumulator lanes before the final reduction. Changing `VLEN` changes the floating-point associativity tree:

- Even ordered reductions (`vfredosum.vs`) return different FP32 sums across `VLEN = 128..1024` (4 distinct values, 405 ULPs spread in our `vsum` test) because the preceding vector additions already grouped elements differently.
- In iterative solvers such as Conjugate Gradient (2D anisotropic elliptic PDE, `64x64`, `tol=1e-6`), the same static ELF binary needs 43 iterations (16.94 MB of traffic) on `VLEN = 128, 256, 512` versus 36 iterations (14.19 MB) on `VLEN = 1024`, a 19.4% increase in architectural memory traffic.
- Wider vectors are not monotonically more accurate. In Modified Gram-Schmidt (`m=512, k=18`), `VLEN = 1024` has the worst orthogonality loss (`0.02505`, violating a `<= 0.02` contract), while `VLEN = 128, 256, 512` pass.

## What exists today (v0.1)

The repository already contains a working prototype and reproducible evidence suite (14/14 unit and end-to-end QEMU tests passing):

1. **Multi-VLEN execution with provenance:** Runs one static `RV64GCV` ELF binary under `qemu-riscv64-static 8.2.2` across configurable `VLEN` values and records `SHA-256` + ELF metadata.
2. **Declarative YAML numerical contracts (`numpass verify`):** Evaluates absolute/relative error, exact IEEE-754 bit-pattern ULP distance (`fp32_bits` / `hex_float`), cross-VLEN spread, finiteness, and application metrics with CI exit codes (`0`, `1`, `2`).
3. **First Numerical Divergence detector (`numpass divergence`):** Aligns stage checkpoints across `VLEN` runs to pinpoint the first iteration and stage where bit patterns split.
4. **Static RVV observatory (`numpass observe`):** Disassembles the binary and classifies accumulation, widening (`vfwadd`/`vfwmacc`), ordered/unordered reduction, and memory stride instructions.
5. **Verified mitigation (`vfwmacc.vv`):** Widening only inner-product accumulation in `dot`, `cg_rvv`, and `mgs_rvv` loads zero extra DRAM bytes per iteration, collapses cross-VLEN drift to `0 ULPs`, and reduces CG total memory traffic by 16.2% compared to FP32 on `VLEN = 128..512`.
6. **Real bug caught in practice:** `numpass` caught a subtle VLA stencil-overlap bug in `cg_rvv` that made stencil update order depend on `VLEN`. The buggy/fixed code, diff, and regression test are included in `case_studies/stencil_overlap_bug/`.

## Planned work

- **v0.2 (Multi-backend & real silicon):** Add Spike (`riscv-isa-sim`) and SSH/local native hardware backends to validate on physical RVV 1.0 boards (e.g. SpacemiT K1 `VLEN=256`, Kendryte K230 `VLEN=128`).
- **v0.3 (Dynamic RVV observatory):** Build a QEMU TCG plugin for dynamic RVV instruction counts, lane-level cancellation tracking, and exact architectural memory byte counts.
- **Broader benchmarks:** Test external sparse matrices (SuiteSparse), DSP/FFT/IIR filters, and auto-vectorized LLVM/GCC workloads, and explore generalizing the contract engine to ARM SVE.
