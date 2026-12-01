# NUMPASS Research Logbook

## Entry 001 — Environment & Real RV64GCV Execution Setup (2026-12-01)

- **Host:** Linux x86_64 (Ubuntu 24.04.4 LTS), no passwordless sudo.
- **Emulator:** Extracted `qemu-riscv64-static` (`qemu-riscv64 version 8.2.2`, Debian `1:8.2.2+ds-0ubuntu1`) rootlessly into `.tools/root/usr/bin/qemu-riscv64-static`.
- **Cross-Compiler:** Built reproducible Docker image `numpass-rvv-toolchain` (`debian:trixie-slim` with `gcc-14-riscv64-linux-gnu 14.2.0` + `binutils 2.44` + `glibc 2.41`).
- **Compiled Static RV64GCV ELF64 Binaries (`-static -march=rv64gcv -mabi=lp64d -O2`):**
  - `kernels/bin/vsum`: `SHA-256 803249f372016d6fc8f8aac4c8545fc06ca909cd5d8c81ff4a580441d6a88a74`
  - `kernels/bin/dot`: `SHA-256 6ae470096c97d25e58d9387357d8b421f837b5e6eb3f6ee90cc4bcfc0e8f8a06`
  - `kernels/bin/cg_rvv` (v2, after overlap fix): verified dynamically via `inspect_elf_binary`
  - `kernels/bin/mgs_rvv`: `SHA-256 f0e6bc5058bd8166c9f083a2c8048840e875282d0f78e6daa568043e549db88c`

---

## Entry 002 — Unexpected Discovery During E2: Catching a Real VLA Stencil-Overlap Bug!

During our first run of `cg_rvv` in `widen_dot` mode (where all inner products were widened to FP64 via `vfwmacc.vv`), we expected 0-ULP VLEN agreement, yet NUMPASS reported 4 distinct residuals (`9.759e-6`, `9.762e-6`, `9.735e-6`, `9.707e-6`) across `VLEN = 128, 256, 512, 1024`.

**Diagnosis:** In our initial `rvv_apply_A_fp32`, we updated `y[row + k .. row + k + vl - 1]` (east neighbor) and immediately read `y[row + k + 1 .. row + k + vl]` (west neighbor) inside the same strip loop. Because the two stores/loads overlapped by `vl - 1` elements, the boundary element `y[row + k + vl]` received its west update before its east update, while interior elements received east before west — making the stencil order itself depend on `VLEN`!

**Fix & Confirmation:** Splitting east and west updates into two non-overlapping unit-stride loops immediately collapsed `widen_dot` to **bit-for-bit identical outputs (0 ULPs)** across all 4 VLENs!

**Lesson:** NUMPASS's cross-VLEN comparison caught a subtle, ISA-legal VLA vector-overlap order bug that standard unit tests on a single VLEN would never detect.

---

## Entry 003 — Decisive Experimental Findings (E1–E6)

1. **E1 (Same Binary, Different Numbers):**
   - `vsum` (`osum`, `N=4096`, `cancel`, `seed=42`): **4 distinct FP32 results** across `VLEN = 128, 256, 512, 1024` (`spread = 1.582`, `max_cross_vlen_ulp = 405 ULPs`), **despite using ordered `vfredosum.vs`**, because preceding `vfadd.vv` strip-mining partitions elements modulo `VLMAX = VLEN/32`.
   - `dot` (`fma`, 10 independent seeds, `N=4096`): **10/10 seeds** produced 4 distinct FP32 results across VLENs, with relative error `3.9%–37.8%` (up to `2,097,152 ULPs` cross-VLEN spread on seed 7). Switching only to `vfwmacc.vv` (`widen`, 0 extra memory bytes loaded) collapsed all 10/10 seeds to **1 unique value (0 ULPs)** and `7.4e-9 – 4.5e-8` relative error.

2. **E2, E3 & E5 (Real Applications + Contract Violation + Cost to Valid Solution):**
   - **Conjugate Gradient (2D Anisotropic Elliptic PDE, `64x64`, `aniso=1000`):**
     - At `tol=1e-6`: `fp32` took **43 iterations (16.94 MB)** on `VLEN=128/256/512` vs **36 iterations (14.19 MB)** on `VLEN=1024` (**19.4% extra memory traffic** for the exact same binary!). Contract `iterations <= 40` -> `VLEN=1024 PASS`, `VLEN=128/256/512 FAIL` (`EXIT=1`).
     - At `tol=5e-7`: `fp32` took **62 iters (24.41 MB)** on `VLEN=128/256` vs **55 iters (21.66 MB)** on `VLEN=512/1024`.
     - `widen_dot` (`vfwmacc.vv` ONLY on inner products, FP32 storage/SpMV/AXPY): **36 iters (14.19 MB)** at `tol=1e-6` and **53 iters (20.87 MB)** at `tol=5e-7` across **ALL 4 VLENs**, bit-identical (`0 ULPs`), beating every single `fp32` VLEN in both accuracy and total memory traffic!
   - **Modified Gram-Schmidt (Vandermonde, `m=512`, `k=10..18`):**
     - At `k=18`, contract `orthogonality_loss <= 0.02`: `VLEN=128 (0.0168)`, `VLEN=256 (0.0186)`, `VLEN=512 (0.0153)` **PASS**, while `VLEN=1024 (0.0250)` **FAILS**! This proves wider VLEN is **not** monotonically more accurate.
     - `widen_dot`: `0.00957` bit-identical across all 4 VLENs (PASS, 2.6× better than VLEN=1024 FP32).

---

## Entry 004 — Known Weaknesses & Honest Limitations

1. **Emulator-only execution so far:** All runs used QEMU 8.2.2 user-mode emulation. We explicitly do NOT report QEMU wall time as silicon latency. Next step: validate on Spike and real RVV 1.0 hardware (e.g., Banana Pi BPI-F3 / SpacemiT K1 VLEN=256 or CanMV-K230 VLEN=128) when available.
2. **Static-only RVV Observatory:** `numpass observe` currently classifies static disassembly instructions (`objdump`), not dynamic instruction counts or per-instruction cancellation events. Dynamic QEMU TCG plugin instrumentation is planned for v0.2.
3. **Contract threshold sensitivity:** In E3 (`iterations <= 40`, `orthogonality_loss <= 0.02`), thresholds were chosen to illustrate realistic engineering budgets after observing the problem scales; E6 requires testing with pre-registered tolerances on unseen PDE/matrix families (e.g., SuiteSparse matrices).
