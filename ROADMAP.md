# numpass Roadmap

## v0.1 (Completed)

- Standalone CLI (`compare`, `verify`, `observe`, `divergence`) with QEMU RVV 1.0 backend.
- Declarative YAML numerical contracts, lossless bit-pattern ULP distance, SHA-256 provenance, and CI exit codes.
- Static RVV disassembly observatory and First Numerical Divergence checkpoint aligner.
- RV64GCV experimental suite (`vsum`, `dot`, `cg_rvv`, `mgs_rvv`), 80-digit `mpmath` checks, GCC auto-vectorized benchmarks, and the CG stencil-overlap bug case study.

## v0.2 (Multi-backend and real silicon)

- Spike (`riscv-isa-sim`) backend.
- Native RISC-V hardware SSH/local runner backend for physical RVV 1.0 boards (`VLEN=128`, `VLEN=256`).

## v0.3 (Dynamic observatory and precision policies)

- QEMU TCG plugin for dynamic RVV instruction counts, lane-level cancellation tracking, and dynamic architectural memory byte counters (unit-stride vs. strided vs. indexed).
- Structured comparison of FP16 / BF16 / FP32 / FP64 and widening (`vfwadd`/`vfwmacc`) policies on RVV.

## Long-term research track

- Quantitative placement and cost models for precision anchors and numerical fences ($\widehat{\mathcal{F}}_2(y_1) \subseteq \mathcal{R}_{\tau, B}$).
- Generalization to ARM SVE and other VLA/SIMD architectures.
