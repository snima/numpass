#include <math.h>
#include <riscv_vector.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Real-application benchmark (E2 / E3):
 * Modified Gram-Schmidt (MGS) orthogonalization and numerical rank detection
 * on an m x k ill-conditioned matrix (perturbed Vandermonde / graded-spectrum columns).
 *
 * All inner products and AXPY updates use VLA RVV 1.0 FP32.
 * Mode "fp32"      : standard FP32 vfmacc.vv + vfredosum.vs
 * Mode "widen_dot" : selective FP64 widening (vfwmacc.vv) for inner products only
 */

static float rvv_dot_fp32(const float *a, const float *b, size_t n) {
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl);
        vacc = __riscv_vfmacc_vv_f32m1_tu(vacc, va, vb, vl);
        i += vl;
    }
    vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vres = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vres);
}

static double rvv_dot_widen(const float *a, const float *b, size_t n) {
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl);
        vacc = __riscv_vfwmacc_vv_f64m2_tu(vacc, va, vb, vl);
        i += vl;
    }
    vfloat64m1_t vzero = __riscv_vfmv_s_f_f64m1(0.0, 1);
    vfloat64m1_t vres = __riscv_vfredosum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f64m1_f64(vres);
}

static void rvv_axpy_fp32(float *y, const float *x, float alpha, size_t n) {
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vy = __riscv_vfmacc_vf_f32m1(vy, alpha, vx, vl);
        __riscv_vse32_v_f32m1(y + i, vy, vl);
        i += vl;
    }
}

static void rvv_scale_fp32(float *y, float s, size_t n) {
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
        vy = __riscv_vfmul_vf_f32m1(vy, s, vl);
        __riscv_vse32_v_f32m1(y + i, vy, vl);
        i += vl;
    }
}

int main(int argc, char **argv) {
    const char *mode = (argc > 1) ? argv[1] : "fp32";
    size_t m = (argc > 2) ? (size_t)strtoull(argv[2], NULL, 10) : 512;
    size_t k = (argc > 3) ? (size_t)strtoull(argv[3], NULL, 10) : 12;
    double rank_tol = (argc > 4) ? strtod(argv[4], NULL) : 1.0e-4;

    int use_widen = (strcmp(mode, "widen_dot") == 0);
    if (!use_widen && strcmp(mode, "fp32") != 0) {
        fprintf(stderr, "Unknown mode: %s (expected fp32|widen_dot)\n", mode);
        return 2;
    }

    /* Column-major storage: Q[col * m + row] */
    float *Q = (float *)malloc(m * k * sizeof(float));
    if (!Q) return 2;

    /* Vandermonde columns on [-1, 1]: naturally ill-conditioned as k grows */
    for (size_t col = 0; col < k; col++) {
        for (size_t row = 0; row < m; row++) {
            double t = -1.0 + 2.0 * (double)row / (double)(m - 1);
            Q[col * m + row] = (float)pow(t, (double)col);
        }
    }

    size_t detected_rank = 0;
    double min_diag_r = 1e300;
    uint64_t arch_bytes = 0;

    for (size_t j = 0; j < k; j++) {
        float *qj = Q + j * m;
        for (size_t i = 0; i < j; i++) {
            float *qi = Q + i * m;
            double rij = use_widen ? rvv_dot_widen(qi, qj, m) : (double)rvv_dot_fp32(qi, qj, m);
            rvv_axpy_fp32(qj, qi, (float)(-rij), m);
            arch_bytes += 5ULL * m * sizeof(float);
        }
        double norm_sq = use_widen ? rvv_dot_widen(qj, qj, m) : (double)rvv_dot_fp32(qj, qj, m);
        double rjj = sqrt(fabs(norm_sq));
        if (rjj < min_diag_r) min_diag_r = rjj;
        if (rjj > rank_tol) {
            detected_rank++;
            rvv_scale_fp32(qj, (float)(1.0 / rjj), m);
        }
        arch_bytes += 3ULL * m * sizeof(float);
    }

    /* Independent FP64 orthogonality loss: ||Q^T Q - I||_F */
    double frob_sq = 0.0;
    for (size_t i = 0; i < k; i++) {
        for (size_t j = 0; j < k; j++) {
            double dot = 0.0;
            for (size_t r = 0; r < m; r++) {
                dot += (double)Q[i * m + r] * (double)Q[j * m + r];
            }
            double target = (i == j) ? 1.0 : 0.0;
            double d = dot - target;
            frob_sq += d * d;
        }
    }
    double orth_loss = sqrt(frob_sq);
    size_t vlmax_f32 = __riscv_vsetvlmax_e32m1();

    union { float f; uint32_t u; } bits;
    bits.f = (float)orth_loss;

    printf(
        "{\"kernel\":\"mgs_vandermonde\",\"mode\":\"%s\",\"m\":%zu,\"k\":%zu,\"rank_tol\":%.3e,"
        "\"vlmax_f32\":%zu,\"vlen_bits\":%zu,\"detected_rank\":%zu,\"min_diag_r\":%.9g,"
        "\"orthogonality_loss\":%.9g,\"result\":%.9g,\"hex_float\":\"%a\","
        "\"arch_bytes_accessed\":%llu}\n",
        mode, m, k, rank_tol,
        vlmax_f32, vlmax_f32 * 32, detected_rank, min_diag_r,
        orth_loss, orth_loss, (double)bits.f,
        (unsigned long long)arch_bytes
    );

    free(Q);
    return 0;
}
