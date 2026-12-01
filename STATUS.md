# numpass Project Status

**Version:** `v0.1.0` (working prototype and reproducible evidence suite)
**Last Updated:** 2026-12-01

## Working today

- [x] RV64GCV cross-compilation container (`GCC 14.2.0` + `binutils 2.44` via `Dockerfile.toolchain`).
- [x] Rootless `qemu-riscv64-static 8.2.2` backend supporting `VLEN = 128, 256, 512, 1024` (`RVV 1.0`).
- [x] `numpass` CLI with `compare`, `verify`, `observe`, and `divergence` commands, Terminal/JSON/HTML reports, SHA-256 binary provenance, exact bit-pattern ULP calculations, and CI exit codes (`0`, `1`, `2`).
- [x] Static RVV observatory classifying VLA config, FP accumulation, ordered/unordered reductions, widening accumulation, and memory stride patterns.
- [x] Experiments E1-E6 run on 4 static RV64GCV ELF binaries (`vsum`, `dot`, `cg_rvv`, `mgs_rvv`) plus 80-digit `mpmath` reference checks and external GCC auto-vectorized benchmarks.
- [x] Stencil-overlap bug case study (`case_studies/stencil_overlap_bug/`) with buggy/fixed C sources, diff, and regression test.
- [x] 14/14 unit and end-to-end QEMU tests passing (`pytest -v`).
- [x] Static interactive explorer (`docs/index.html`) and research documentation (`research/`).

## Next priorities

- [ ] Add a Spike (`riscv-isa-sim`) backend and validate on physical RVV 1.0 hardware (SpacemiT K1 `VLEN=256`, Kendryte K230 `VLEN=128`).
- [ ] Add a QEMU TCG plugin for dynamic RVV instruction counts, cancellation detection, and dynamic memory byte counts.
- [ ] Expand validation to external sparse matrices (SuiteSparse) with pre-registered contract tolerances.
- [ ] Add workloads from DSP/FFT/IIR filtering, computational geometry predicates, and GEMV/GEMM.
