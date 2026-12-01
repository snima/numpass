# Mathematical Foundations of RVV Numerical Portability

We distinguish explicitly between **definitions**, **analytical results**, **empirical observations**, and **open hypotheses**.

---

## 1. Three Orthogonal Properties

Let $P$ be a compiled RV64GCV ELF binary, $x \in \mathcal{D}$ an input, and $\mathcal{V} = \{V_1, \dots, V_m\}$ a set of architecturally legal RVV configurations (e.g., $\text{VLEN} \in \{128, 256, 512, 1024\}$). Denote by $\hat{y}(P, x; V)$ the computed output on configuration $V$, and by $y^*(x)$ an independent high-precision mathematical reference.

1. **ISA Compliance:** Every executed instruction of $P(x; V)$ conforms to the RVV 1.0 specification (clean termination, valid `vl`, proper tail/mask semantics).
2. **Numerical Accuracy (at $V$):** Given a declarative contract $\mathcal{C}$ (error bounds, finiteness, application metrics), $\mathcal{C}(\hat{y}(P, x; V), y^*(x)) = \text{PASS}$.
3. **Numerical Portability (over $\mathcal{V}$):**
   $$\forall V \in \mathcal{V}, \quad \mathcal{C}(\hat{y}(P, x; V), y^*(x)) = \text{PASS}$$
   optionally strengthened by a cross-configuration agreement bound $\max_{V_i, V_j \in \mathcal{V}} d(\hat{y}(V_i), \hat{y}(V_j)) \le \delta$.

**Key separation:** ISA compliance on all $V \in \mathcal{V}$ does **not** imply numerical portability.

---

## 2. Why VLA Strip-Mining Breaks Portability Even Under Ordered Reduction (`vfredosum`)

Consider a standard Vector-Length Agnostic (VLA) inner product $s = \sum_{i=0}^{n-1} a_i b_i$ in IEEE-754 binary32 (`SEW = 32`, `LMUL = L`, unit-roundoff $u_{32} = 2^{-24}$).

In RVV 1.0, the maximum vector register elements per strip is:
$$\text{VLMAX}(V) = \frac{\text{VLEN} \cdot L}{\text{SEW}}$$
For `SEW = 32, LMUL = 1`, we have $\text{VLMAX} \in \{4, 8, 16, 32\}$ for $\text{VLEN} \in \{128, 256, 512, 1024\}$.

The VLA strip-mined loop partitions the index set $\{0, \dots, n-1\}$ into $M = \text{VLMAX}(V)$ modular residue classes:
$$I_r^{(M)} = \{\, i \in \{0, \dots, n-1\} \mid i \equiv r \pmod{M} \,\}, \qquad r = 0, \dots, M - 1.$$

Each lane $r$ sequentially accumulates its own partial sum via `vfmacc.vv`:
$$\hat{s}_r^{(M)} = \operatorname{fl}_{32}\!\left(\sum_{i \in I_r^{(M)}} a_i b_i\right).$$

Even if the final horizontal reduction uses the **ordered** instruction `vfredosum.vs` (which deterministically computes $(\dots((0 + \hat{s}_0) + \hat{s}_1) + \dots + \hat{s}_{M-1})$), the **partition $\{I_r^{(M)}\}$ itself changes with $M = \text{VLMAX}(V)$**. Because floating-point addition is non-associative, $\hat{y}(V_1) \neq \hat{y}(V_2)$ whenever $V_1 \neq V_2$.

### Analytical Error Bound (Classical Higham / Pairwise-Lane Bound)

Let $\kappa(a, b) = \frac{\sum_{i=0}^{n-1} |a_i b_i|}{\left|\sum_{i=0}^{n-1} a_i b_i\right|}$ be the condition number of the inner product. For lane-partitioned FP32 accumulation with $M = \text{VLMAX}(V)$ lanes, each lane performs at most $k = \lceil n / M \rceil$ FMA steps, followed by an $M$-element ordered reduction:
$$\frac{|\hat{s}^{(M)} - s|}{|s|} \le \gamma_{\lceil n/M \rceil + M}^{(32)} \, \kappa(a, b), \qquad \gamma_k^{(p)} = \frac{k u_p}{1 - k u_p}.$$

**Critical insight (explaining our empirical non-monotonicity):**
- The worst-case bound $\gamma_{\lceil n/M \rceil + M}^{(32)}$ is minimized near $M \approx \sqrt{n}$, **not** monotonically with larger $VLEN$.
- More importantly, for any specific input with cancellation ($\kappa \gg 1$), the **actual** rounding error depends on which cancelling terms happen to land in the same residue class $i \equiv r \pmod{M}$ — which is why in our E1 dot-product and E2 MGS experiments (`k=18`), `VLEN = 1024` can be **significantly worse** than `VLEN = 256` or `512`.

---

## 3. Selective Widening (`vfwmacc.vv`) as a Memory-Neutral Precision Anchor

Now replace only the accumulator width with FP64 (`vfwmacc.vv`, $u_{64} = 2^{-53}$), while keeping input/output vectors in FP32 (`SEW = 32` loads/stores):
$$\frac{|\hat{s}_{\text{widen}}^{(M)} - s|}{|s|} \le u_{32} + \gamma_{\lceil n/M \rceil + M}^{(64)} \, \kappa(a, b).$$

Whenever $\gamma_{\lceil n/M \rceil + M}^{(64)} \, \kappa(a, b) \ll u_{32} \approx 5.96 \times 10^{-8}$ (i.e., for all $\kappa \lesssim 10^8$ at $n \sim 10^4$), the FP64 accumulation error is **strictly below half an ULP of FP32** regardless of $M = \text{VLMAX}(V)$! Upon rounding back to FP32 (or passing directly to scalar FP64 `alpha`/`beta` in CG), **all VLEN configurations collapse to the exact same bit pattern** (0-ULP cross-VLEN disagreement) — confirmed across 10/10 dot-product seeds, 6/6 CG problems, and 5/5 MGS problems.

### Cost to Valid Solution (Pillar C: Memory Is Part of the Algorithm)

In an iterative solver (such as Conjugate Gradient) with $T(V, \pi)$ iterations to reach a valid solution under precision policy $\pi$, let $B_{\text{iter}}(\pi)$ be the architectural memory bytes transferred per iteration.
- Under `fp32` vs `widen_dot`: all vectors (`x, r, p, Ap, diag_c`) remain FP32, so $B_{\text{iter}}(\text{widen\_dot}) = B_{\text{iter}}(\text{fp32})$.
- Therefore, total architectural memory traffic to a valid solution is:
  $$B_{\text{total}}(V, \pi) = T(V, \pi) \cdot B_{\text{iter}}(\pi).$$
- Whenever rounding drift in `fp32` inflates Krylov iterations ($T(V, \text{fp32}) > T(V, \text{widen\_dot})$), selective widening **strictly reduces total memory traffic** (observed empirically: **-14.5% to -16.2% fewer bytes** on `64x64` anisotropic 2D elliptic PDEs) while guaranteeing 0-ULP VLEN portability.
