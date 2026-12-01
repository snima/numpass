# Related Work & Positioning

This document situates **NUMPASS** within the existing literature across floating-point debugging, stochastic arithmetic, precision tuning, reproducible linear algebra, approximate computing, and RISC-V Vector (RVV) verification. We intentionally avoid unverified novelty claims ("first", "unique", "unprecedented") and explicitly separate what existing tools already solve from what remains open in the RVV ecosystem.

---

## 1. Floating-Point Debugging, Sensitivity & Stochastic Arithmetic

| System / Line of Work | Problem Solved | Key Capability | Limitation wrt RVV Numerical Portability | Overlap with NUMPASS? |
|---|---|---|---|---|
| **Herbgrind** (Sanchez-Stern et al., PLDI 2018) | Locating root causes of floating-point error in binaries | Valgrind-based dynamic shadow-value tracking (`MPFR`) + symbolic error attribution | x86-64/Valgrind-centric; high overhead; does not model RVV VLA strip-mining across varying `VLEN` | Partial (diagnosing error), does not test cross-VLEN ISA portability |
| **Verrou** (Févotte & Lathuilière, 2016) | Detecting floating-point instability via stochastic rounding | Valgrind dynamic instrumentation replacing IEEE rounding with random/MCA rounding | Stochastic perturbation approximates rounding sensitivity, not deterministic architectural `VLEN` lane-grouping of an unmodified RVV ELF | Complementary; MCA perturbation is distinct from legal RVV `VLEN` variation |
| **CADNA** (Jézéquel & Chesneaux) | Estimating significant digits via CESTAC | Library/type replacement for stochastic arithmetic | Requires source modification; not a binary-level RVV portability harness | Low |
| **Verificarlo** (Denis et al., ARITH 2016) | Monte Carlo Arithmetic (MCA) & virtual precision | LLVM compiler pass injecting MCA/VPREC at IR level | Requires recompilation; models rounding noise rather than hardware `VLEN` variation of a single ELF | Complementary |
| **FPRev** / **ADAPT** (Menon et al.) | Automatic differentiation for FP error sensitivity | Algorithmic differentiation of error propagation | Source/IR-level sensitivity analysis; no RVV `VLEN` contract testing | Complementary |
| **PRECiSA** (Titolo et al., NASA) | Static formal round-off error bounds | Abstract interpretation / PVS proof certificates | Scales to small/medium kernels; does not test compiled RV64GCV binaries across `VLEN` | Orthogonal (formal vs empirical) |

## 2. Automated Precision Tuning

| System | Problem Solved | Limitation | Positioning |
|---|---|---|---|
| **Precimonious** (Rubio-González et al., SC 2013) | Delta-debugging type allocation (`float` vs `double`) | Recompiles source; focuses on storage types rather than RVV widening instructions (`vfwmacc.vv`) that preserve FP32 memory footprint | NUMPASS Pillar B focuses on **architectural precision policies** (e.g., FP32 storage + FP64 widening accumulation) and **Cost to Valid Solution**, not re-implementing type-tuning search |
| **TAFFO** (Cherubin et al.) | Compiler-driven fixed/mixed-precision tuning | LLVM compile-time framework; not a binary RVV portability verifier | Orthogonal |

## 3. Reproducible Linear Algebra & Vector Architectures

| System / Standard | Problem Solved | Limitation | Positioning |
|---|---|---|---|
| **Reproducible BLAS / ReproBLAS** (Demmel & Nguyen, ARITH 2013) | Bitwise-reproducible summation & BLAS via binned accumulators | Requires replacing kernels with specialized binned algorithms; non-trivial overhead | NUMPASS shows when standard RVV widening (`vfwmacc.vv`) already achieves 0-ULP VLEN portability *and* lowers total memory traffic in iterative solvers, and identifies when ReproBLAS-style techniques are actually needed |
| **ExBLAS** (Iakymchuk et al.) | Exact/reproducible BLAS using superaccumulators + FPE | Specialized library; not a CI portability tester for arbitrary RVV binaries | Complementary |
| **ARM SVE** (Stephens et al., IEEE Micro 2017) | Vector-Length Agnostic (VLA) ISA on ARM | Same fundamental VLA associativity issue exists on SVE (`fadda` vs `faddv`), though tooling for automated CI numerical contract testing across VL remains sparse | NUMPASS's methodology generalizes naturally to ARM SVE, while targeting RVV 1.0 first |
| **RVVTS / FP-RVVTS / RISC-V Compliance** | Architectural ISA compliance testing | Tests **ISA Compliance** (did each instruction match the RVV spec?), NOT **Numerical Portability** (does a real application satisfy its accuracy/convergence contract across legal `VLEN`s?) | Clear gap: ISA compliance is necessary but insufficient for numerical portability |
| **QEMU / Spike** | RISC-V ISA emulation / functional simulation | Emulators provide the mechanism (`vlen=128..1024`), not numerical contract evaluation, ULP/reference comparison, RVV numerical observation, or CI reporting | NUMPASS builds directly on QEMU (and future Spike/hardware backends) |

## 4. Approximate Computing, Mixed-Precision Refinement & Roofline

- **EnerJ, Rely, Chisel, ApproxQA**: Focus on energy/reliability trade-offs under *hardware faults* or *intentional approximation*. NUMPASS's long-term research track (*Recoverable Numerical Computing*) draws inspiration from their contract/verification framing, but studies **legal architectural freedom** (e.g., `VLEN`, reduction order, mixed precision) and **economically recoverable accuracy** via Precision Anchors and Numerical Fences.
- **Mixed-Precision Iterative Refinement** (Carson & Higham, SIAM J. Matrix Anal. Appl. 2018; Higham & Mary, Acta Numerica 2022): Provides the mathematical backbone for why low-precision storage + high-precision inner-product/residual accumulation preserves convergence. Our E2/E5 Conjugate Gradient results empirically confirm this mechanism directly on RV64GCV `vfwmacc.vv`.
- **Roofline Model** (Williams, Waterman, Patterson, CACM 2009): Explains *why* Pillar C (*Memory Is Part of the Algorithm*) matters: for memory-bandwidth-bound kernels (SpMV, AXPY, dot products in CG), widening accumulation registers from FP32 to FP64 adds **zero architectural DRAM bytes per iteration**, and when it prevents Krylov iteration inflation (43 → 36 or 62 → 55 iterations), it strictly reduces total memory traffic to a valid solution.

---

## 5. What Actually Remains Open (Honest Differentiation)

1. **Engineering Gap (Product Value — NUMPASS CLI):** RISC-V developers writing RVV 1.0 software have ISA compliance suites and QEMU, but no lightweight, zero-instrumentation CI tool that runs an unmodified RV64GCV ELF across `VLEN = 128, 256, 512, 1024`, checks a declarative numerical contract against an independent reference, and diagnoses the RVV instructions responsible (`vfadd.vv`/`vfmacc.vv` strip-mining vs `vfredosum`/`vfredusum` vs `vfwmacc.vv`).
2. **Empirical / Systems Gap (E2–E5):** Quantifying how legal `VLEN` variation propagates into **algorithmic decisions** (CG iteration counts, MGS orthogonality contract violations) and **Cost to Valid Solution** (architectural bytes accessed), rather than stopping at synthetic summation microbenchmarks.
3. **Research Gap (Long-Term Track):** Formalizing **Recoverable Numerical Computing** — characterizing the minimal information (*Precision Anchors*) and placement of verification/recovery boundaries (*Numerical Fences*) that maximize architectural freedom without sacrificing economical recoverability.
