# Recoverable Numerical Computing (Long-Term Research Track)

> **Epistemic Status:** Exploratory research framework and mathematical starting point — **not** a finished theory or proven novelty claim. This track runs independently alongside the practical NUMPASS CLI tool.

## Central Research Question

> **How can we grant a computing architecture the maximum possible execution freedom (varying VLEN, reduction trees, mixed precision, FMA fusion) without losing the ability to economically reach a mathematically valid solution?**

---

## 1. Three Core Constructs

### A. Numerical Freedom: $\omega \in \Omega(\pi, h)$

Separating software policy from hardware/architectural nondeterminism:
- $\pi$: software execution & precision policy (e.g., FP32 storage, selective `vfwmacc.vv` inner products, checkpointing cadence).
- $h$: target hardware/microarchitecture (e.g., `VLEN`, `LMUL`, reduction tree implementation for `vfredusum`).
- $\omega \in \Omega(\pi, h)$: the set of architecturally legal numerical execution realizations permitted by $(\pi, h)$.

Traditional *bitwise reproducibility* collapses $|\Omega(\pi, h)| = 1$ everywhere, sacrificing vector throughput and hardware freedom. **Recoverable Numerical Computing** instead asks: *how large can $\Omega(\pi, h)$ remain while guaranteeing that any realization $\omega \in \Omega(\pi, h)$ can be economically verified and, if needed, recovered?*

### B. Precision Anchors

Information retained (or computed at elevated precision) to enable verification, correction, or replay:

| Anchor Type | Role | Concrete Example in NUMPASS |
|---|---|---|
| **Verification Anchor** | Checks validity without being able to repair | True residual check $\|b - Ax\|_2 / \|b\|_2$ in FP64 (cannot fix a diverged Krylov basis alone, but detects silent stagnation) |
| **Correction Anchor** | Enables cheap in-place numerical recovery | Storing/updating residual or defect in FP64 for iterative refinement ($x \leftarrow x + \delta x$) |
| **Invariance Anchor** | Suppresses architectural freedom at minimal memory cost | Selective `vfwmacc.vv` inner products in CG and MGS: **0 extra DRAM bytes/iter**, collapses VLEN drift to 0 ULPs |
| **Replay Anchor** | Minimal state to re-execute a failed stage at higher precision | Last verified Krylov iterate $x_k$ before a Numerical Fence |

**Open IBC (Information-Based Complexity) Questions:**
1. Which numerical information is irreversibly lost in a given stage (e.g., catastrophic cancellation in a single FP32 dot product vs recoverable orthogonality drift in CG)?
2. What is the minimum anchor storage/bandwidth needed for *verification* vs *correction* vs *replay*?

### C. Numerical Fences

Instead of checking or widening every operation, place a **Numerical Fence** after stage $F_k$ that chooses among `{Accept, Correct, Replay, Reject}`.

Let $\mathcal{R}_{\tau, B}$ denote the **recoverable region** under accuracy target $\tau$ and recovery budget $B$ (e.g., maximum extra memory traffic or iterations). A fence can be deferred or eliminated between stage 1 and stage 2 if all architecturally legal outputs of stage 2 remain inside the recoverable region:
$$\widehat{\mathcal{F}}_2(y_1) \subseteq \mathcal{R}_{\tau, B}.$$

---

## 2. Hostile Review & Creative Reconstruction (Self-Audit)

### Hostile Reviewer Critique
1. *"Isn't `widen_dot` just mixed-precision iterative refinement / Higham-Carson?"*
   - **Verdict:** Partly yes! Mixed-precision inner products in CG/GMRES are well-known in numerical linear algebra. We must **never** claim `vfwmacc.vv` in CG as a new algorithm.
2. *"Why does Recoverable Numerical Computing need RISC-V?"*
   - **Verdict:** If the theory only talked about FP32 vs FP64, RISC-V would be decorative. What makes RVV *structurally* relevant is that **VLA execution turns `VLEN` into an explicit runtime axis of $\Omega(\pi, h)$** for a single binary, AND RVV provides native widening (`vfwadd`/`vfwmacc`) and ordered/unordered reduction (`vfredosum`/`vfredusum`) instructions in the ISA itself!

### Creative Reconstruction
- Do **not** inflate `widen_dot` into a "revolutionary new algorithm". Present it honestly as an **empirical demonstration of a memory-neutral Invariance Anchor** on RVV 1.0 that connects Pillar B (Precision-Aware) and Pillar C (Memory Is Part of the Algorithm).
- Focus the long-term research on **quantitative fence placement & anchor cost models**: predicting *when* an unmodified RVV binary exits $\mathcal{R}_{\tau, B}$ as a function of $(\text{VLEN}, \kappa, n)$ and *how cheaply* an anchor restores portability.
