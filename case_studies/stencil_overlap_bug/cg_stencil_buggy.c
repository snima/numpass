#include <math.h>
#include <riscv_vector.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common/numpass_trace.h"

/*
 * Real-application benchmark (E2 / E3 / E5 / First Divergence):
 * Conjugate Gradient solver for a 2D anisotropic elliptic PDE:
 *   -div(k(x,y) grad u) = f  on an nx x ny grid (Dirichlet BC)
 *
 * Modes:
 *   "fp32"      : FP32 storage + FP32 RVV vfmacc.vv + vfredosum.vs inner products
 *   "widen_dot" : FP32 storage + selective FP64 widening (vfwmacc.vv) ONLY for inner products
 *   "fp64"      : Full FP64 storage + FP64 RVV vfmacc.vv + vfredosum.vs (baseline reference policy)
 *
 * Note on memory accounting:
 *   `analytic_vector_bytes_model` counts idealized architectural bytes of vector loads/stores
 *   per iteration (24 * N * sizeof(elem)); it is an analytic traffic model, NOT physical DRAM bytes.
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

static double rvv_dot_fp64(const double *a, const double *b, size_t n) {
    size_t vlmax = __riscv_vsetvlmax_e64m1();
    vfloat64m1_t vacc = __riscv_vfmv_v_f_f64m1(0.0, vlmax);
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - i);
        vfloat64m1_t va = __riscv_vle64_v_f64m1(a + i, vl);
        vfloat64m1_t vb = __riscv_vle64_v_f64m1(b + i, vl);
        vacc = __riscv_vfmacc_vv_f64m1_tu(vacc, va, vb, vl);
        i += vl;
    }
    vfloat64m1_t vzero = __riscv_vfmv_s_f_f64m1(0.0, vlmax);
    vfloat64m1_t vres = __riscv_vfredosum_vs_f64m1_f64m1(vacc, vzero, vlmax);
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

static void rvv_xpby_fp32(float *p, const float *r, float beta, size_t n) {
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t vr = __riscv_vle32_v_f32m1(r + i, vl);
        vfloat32m1_t vp = __riscv_vle32_v_f32m1(p + i, vl);
        vp = __riscv_vfmacc_vf_f32m1(vr, beta, vp, vl);
        __riscv_vse32_v_f32m1(p + i, vp, vl);
        i += vl;
    }
}

static void rvv_axpy_fp64(double *y, const double *x, double alpha, size_t n) {
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - i);
        vfloat64m1_t vy = __riscv_vle64_v_f64m1(y + i, vl);
        vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + i, vl);
        vy = __riscv_vfmacc_vf_f64m1(vy, alpha, vx, vl);
        __riscv_vse64_v_f64m1(y + i, vy, vl);
        i += vl;
    }
}

static void rvv_xpby_fp64(double *p, const double *r, double beta, size_t n) {
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e64m1(n - i);
        vfloat64m1_t vr = __riscv_vle64_v_f64m1(r + i, vl);
        vfloat64m1_t vp = __riscv_vle64_v_f64m1(p + i, vl);
        vp = __riscv_vfmacc_vf_f64m1(vr, beta, vp, vl);
        __riscv_vse64_v_f64m1(p + i, vp, vl);
        i += vl;
    }
}

static void rvv_apply_A_fp32(
    const float *x, float *y, const float *diag_c,
    size_t nx, size_t ny, float kx, float ky
) {
    for (size_t j = 0; j < ny; j++) {
        size_t row = j * nx;
        size_t i = 0;
        while (i < nx) {
            size_t vl = __riscv_vsetvl_e32m1(nx - i);
            vfloat32m1_t vc = __riscv_vle32_v_f32m1(diag_c + row + i, vl);
            vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + row + i, vl);
            vfloat32m1_t acc = __riscv_vfmul_vv_f32m1(vc, vx, vl);
            if (j > 0) {
                vfloat32m1_t vs = __riscv_vle32_v_f32m1(x + (j - 1) * nx + i, vl);
                acc = __riscv_vfnmsac_vf_f32m1(acc, ky, vs, vl);
            }
            if (j + 1 < ny) {
                vfloat32m1_t vn = __riscv_vle32_v_f32m1(x + (j + 1) * nx + i, vl);
                acc = __riscv_vfnmsac_vf_f32m1(acc, ky, vn, vl);
            }
            __riscv_vse32_v_f32m1(y + row + i, acc, vl);
            i += vl;
        }
        if (nx > 1) {
            size_t cnt = nx - 1;
            size_t k = 0;
            while (k < cnt) {
                size_t vl = __riscv_vsetvl_e32m1(cnt - k);
                /* BUG: y[row + k .. row + k + vl - 1] and y[row + k + 1 .. row + k + vl] overlap by vl-1!
                 * Boundary element y[row + k + vl] gets west-before-east, while interior gets east-before-west,
                 * making floating-point rounding order depend directly on hardware VLEN! */
                vfloat32m1_t vy_w = __riscv_vle32_v_f32m1(y + row + k, vl);
                vfloat32m1_t vx_e = __riscv_vle32_v_f32m1(x + row + k + 1, vl);
                vy_w = __riscv_vfnmsac_vf_f32m1(vy_w, kx, vx_e, vl);
                __riscv_vse32_v_f32m1(y + row + k, vy_w, vl);

                vfloat32m1_t vy_e = __riscv_vle32_v_f32m1(y + row + k + 1, vl);
                vfloat32m1_t vx_w = __riscv_vle32_v_f32m1(x + row + k, vl);
                vy_e = __riscv_vfnmsac_vf_f32m1(vy_e, kx, vx_w, vl);
                __riscv_vse32_v_f32m1(y + row + k + 1, vy_e, vl);
                k += vl;
            }
        }
    }
}

static void rvv_apply_A_fp64(
    const double *x, double *y, const double *diag_c,
    size_t nx, size_t ny, double kx, double ky
) {
    for (size_t j = 0; j < ny; j++) {
        size_t row = j * nx;
        size_t i = 0;
        while (i < nx) {
            size_t vl = __riscv_vsetvl_e64m1(nx - i);
            vfloat64m1_t vc = __riscv_vle64_v_f64m1(diag_c + row + i, vl);
            vfloat64m1_t vx = __riscv_vle64_v_f64m1(x + row + i, vl);
            vfloat64m1_t acc = __riscv_vfmul_vv_f64m1(vc, vx, vl);
            if (j > 0) {
                vfloat64m1_t vs = __riscv_vle64_v_f64m1(x + (j - 1) * nx + i, vl);
                acc = __riscv_vfnmsac_vf_f64m1(acc, ky, vs, vl);
            }
            if (j + 1 < ny) {
                vfloat64m1_t vn = __riscv_vle64_v_f64m1(x + (j + 1) * nx + i, vl);
                acc = __riscv_vfnmsac_vf_f64m1(acc, ky, vn, vl);
            }
            __riscv_vse64_v_f64m1(y + row + i, acc, vl);
            i += vl;
        }
        if (nx > 1) {
            size_t cnt = nx - 1;
            size_t k = 0;
            while (k < cnt) {
                size_t vl = __riscv_vsetvl_e64m1(cnt - k);
                vfloat64m1_t vy_w = __riscv_vle64_v_f64m1(y + row + k, vl);
                vfloat64m1_t vx_e = __riscv_vle64_v_f64m1(x + row + k + 1, vl);
                vy_w = __riscv_vfnmsac_vf_f64m1(vy_w, kx, vx_e, vl);
                __riscv_vse64_v_f64m1(y + row + k, vy_w, vl);
                k += vl;
            }
            k = 0;
            while (k < cnt) {
                size_t vl = __riscv_vsetvl_e64m1(cnt - k);
                vfloat64m1_t vy_e = __riscv_vle64_v_f64m1(y + row + k + 1, vl);
                vfloat64m1_t vx_w = __riscv_vle64_v_f64m1(x + row + k, vl);
                vy_e = __riscv_vfnmsac_vf_f64m1(vy_e, kx, vx_w, vl);
                __riscv_vse64_v_f64m1(y + row + k + 1, vy_e, vl);
                k += vl;
            }
        }
    }
}

static void apply_A_fp64_scalar(
    const double *x, double *y, const float *diag_c,
    size_t nx, size_t ny, double kx, double ky
) {
    for (size_t j = 0; j < ny; j++) {
        for (size_t i = 0; i < nx; i++) {
            size_t idx = j * nx + i;
            double v = (double)diag_c[idx] * x[idx];
            if (i > 0) v -= kx * x[idx - 1];
            if (i + 1 < nx) v -= kx * x[idx + 1];
            if (j > 0) v -= ky * x[idx - nx];
            if (j + 1 < ny) v -= ky * x[idx + nx];
            y[idx] = v;
        }
    }
}

static double checksum_f32_in_f64(const float *v, size_t n) {
    double s = 0.0;
    for (size_t i = 0; i < n; i++) s += (double)v[i];
    return s;
}

int main(int argc, char **argv) {
    const char *mode = (argc > 1) ? argv[1] : "fp32";
    size_t nx = (argc > 2) ? (size_t)strtoull(argv[2], NULL, 10) : 64;
    size_t ny = (argc > 3) ? (size_t)strtoull(argv[3], NULL, 10) : 64;
    double tol = (argc > 4) ? strtod(argv[4], NULL) : 1.0e-6;
    int max_iter = (argc > 5) ? atoi(argv[5]) : 1500;
    float anisotropy = (argc > 6) ? strtof(argv[6], NULL) : 1000.0f;

    int is_fp32 = (strcmp(mode, "fp32") == 0);
    int is_widen = (strcmp(mode, "widen_dot") == 0);
    int is_fp64 = (strcmp(mode, "fp64") == 0);
    if (!is_fp32 && !is_widen && !is_fp64) {
        fprintf(stderr, "Unknown mode: %s (expected fp32|widen_dot|fp64)\n", mode);
        return 2;
    }

    size_t n = nx * ny;
    float *diag_c = (float *)calloc(n, sizeof(float));
    double *x_true = (double *)calloc(n, sizeof(double));
    double *b_fp64 = (double *)calloc(n, sizeof(double));
    double *x_out = (double *)calloc(n, sizeof(double));
    double *Ax_fp64 = (double *)calloc(n, sizeof(double));
    if (!diag_c || !x_true || !b_fp64 || !x_out || !Ax_fp64) return 2;

    float kx = anisotropy;
    float ky = 1.0f;
    for (size_t j = 0; j < ny; j++) {
        for (size_t i = 0; i < nx; i++) {
            size_t idx = j * nx + i;
            diag_c[idx] = 2.0f * kx + 2.0f * ky + 1.0e-4f * (float)(1 + ((i * 7 + j * 13) % 5));
            double fx = (double)(i + 1) / (double)(nx + 1);
            double fy = (double)(j + 1) / (double)(ny + 1);
            x_true[idx] = sin(3.14159265358979323846 * fx) * sin(3.14159265358979323846 * fy)
                        + 0.25 * sin(7.0 * 3.14159265358979323846 * fx) * cos(5.0 * 3.14159265358979323846 * fy);
        }
    }

    apply_A_fp64_scalar(x_true, b_fp64, diag_c, nx, ny, (double)kx, (double)ky);
    double norm_b_fp64 = 0.0;
    for (size_t i = 0; i < n; i++) norm_b_fp64 += b_fp64[i] * b_fp64[i];
    norm_b_fp64 = sqrt(norm_b_fp64);

    int iter = 0;
    int converged = 0;
    double rel_res = 1.0;
    uint64_t analytic_bytes = 0;
    size_t elem_size = is_fp64 ? sizeof(double) : sizeof(float);

    if (is_fp64) {
        double *diag_d = (double *)calloc(n, sizeof(double));
        double *x = (double *)calloc(n, sizeof(double));
        double *r = (double *)calloc(n, sizeof(double));
        double *p = (double *)calloc(n, sizeof(double));
        double *Ap = (double *)calloc(n, sizeof(double));
        if (!diag_d || !x || !r || !p || !Ap) return 2;
        for (size_t i = 0; i < n; i++) {
            diag_d[i] = (double)diag_c[i];
            r[i] = b_fp64[i];
            p[i] = b_fp64[i];
        }
        double rr = rvv_dot_fp64(r, r, n);
        numpass_trace_f64("init_dot_rr", 0, rr);
        double norm_b = sqrt(rr);
        analytic_bytes = 2ULL * n * elem_size;

        for (iter = 1; iter <= max_iter; iter++) {
            rvv_apply_A_fp64(p, Ap, diag_d, nx, ny, (double)kx, (double)ky);
            double pAp = rvv_dot_fp64(p, Ap, n);
            numpass_trace_f64("dot_pAp", iter, pAp);
            if (pAp <= 0.0 || !isfinite(pAp)) break;
            double alpha = rr / pAp;
            numpass_trace_f64("alpha", iter, alpha);
            rvv_axpy_fp64(x, p, alpha, n);
            rvv_axpy_fp64(r, Ap, -alpha, n);
            double rr_new = rvv_dot_fp64(r, r, n);
            numpass_trace_f64("dot_rr_new", iter, rr_new);
            rel_res = sqrt(fabs(rr_new)) / norm_b;
            analytic_bytes += 24ULL * n * elem_size;
            if (rel_res <= tol) {
                converged = 1;
                break;
            }
            double beta = rr_new / rr;
            rvv_xpby_fp64(p, r, beta, n);
            rr = rr_new;
        }
        for (size_t i = 0; i < n; i++) x_out[i] = x[i];
        free(diag_d); free(x); free(r); free(p); free(Ap);
    } else {
        float *b = (float *)calloc(n, sizeof(float));
        float *x = (float *)calloc(n, sizeof(float));
        float *r = (float *)calloc(n, sizeof(float));
        float *p = (float *)calloc(n, sizeof(float));
        float *Ap = (float *)calloc(n, sizeof(float));
        if (!b || !x || !r || !p || !Ap) return 2;
        for (size_t i = 0; i < n; i++) {
            b[i] = (float)b_fp64[i];
            r[i] = b[i];
            p[i] = b[i];
        }
        double rr = is_widen ? rvv_dot_widen(r, r, n) : (double)rvv_dot_fp32(r, r, n);
        numpass_trace_f32("init_dot_rr", 0, (float)rr);
        double norm_b = sqrt(rr);
        analytic_bytes = 2ULL * n * elem_size;

        for (iter = 1; iter <= max_iter; iter++) {
            rvv_apply_A_fp32(p, Ap, diag_c, nx, ny, kx, ky);
            if (numpass_trace_enabled()) {
                numpass_trace_f64("spmv_Ap_checksum", iter, checksum_f32_in_f64(Ap, n));
            }
            double pAp = is_widen ? rvv_dot_widen(p, Ap, n) : (double)rvv_dot_fp32(p, Ap, n);
            numpass_trace_f32("dot_pAp", iter, (float)pAp);
            if (pAp <= 0.0 || !isfinite(pAp)) break;
            float alpha = (float)(rr / pAp);
            numpass_trace_f32("alpha", iter, alpha);
            rvv_axpy_fp32(x, p, alpha, n);
            rvv_axpy_fp32(r, Ap, -alpha, n);
            double rr_new = is_widen ? rvv_dot_widen(r, r, n) : (double)rvv_dot_fp32(r, r, n);
            numpass_trace_f32("dot_rr_new", iter, (float)rr_new);
            rel_res = sqrt(fabs(rr_new)) / norm_b;
            analytic_bytes += 24ULL * n * elem_size;
            if (rel_res <= tol) {
                converged = 1;
                break;
            }
            float beta = (float)(rr_new / rr);
            rvv_xpby_fp32(p, r, beta, n);
            rr = rr_new;
        }
        for (size_t i = 0; i < n; i++) x_out[i] = (double)x[i];
        free(b); free(x); free(r); free(p); free(Ap);
    }

    apply_A_fp64_scalar(x_out, Ax_fp64, diag_c, nx, ny, (double)kx, (double)ky);
    double true_res_sq = 0.0, err_sq = 0.0, xtrue_sq = 0.0;
    for (size_t i = 0; i < n; i++) {
        double dr = b_fp64[i] - Ax_fp64[i];
        double de = x_out[i] - x_true[i];
        true_res_sq += dr * dr;
        err_sq += de * de;
        xtrue_sq += x_true[i] * x_true[i];
    }
    double true_rel_res = sqrt(true_res_sq) / norm_b_fp64;
    double sol_rel_err = sqrt(err_sq) / sqrt(xtrue_sq);
    size_t vlmax_f32 = __riscv_vsetvlmax_e32m1();

    union { double d; uint64_t u; } res_bits64;
    res_bits64.d = true_rel_res;

    printf(
        "{\"kernel\":\"cg_2d_elliptic\",\"mode\":\"%s\",\"nx\":%zu,\"ny\":%zu,\"n\":%zu,"
        "\"anisotropy\":%.3g,\"tol\":%.3e,\"max_iter\":%d,"
        "\"vlmax_f32\":%zu,\"vlen_bits\":%zu,"
        "\"iterations\":%d,\"converged\":%s,"
        "\"reported_rel_residual\":%.9g,\"true_rel_residual_fp64\":%.17g,"
        "\"solution_l2_error_fp64\":%.9g,\"result\":%.17g,\"hex_float\":\"%a\","
        "\"fp64_bits\":\"0x%016llx\","
        "\"analytic_vector_bytes_model\":%llu,"
        "\"input_footprint_bytes\":%zu}\n",
        mode, nx, ny, n,
        (double)anisotropy, tol, max_iter,
        vlmax_f32, vlmax_f32 * 32,
        iter, converged ? "true" : "false",
        rel_res, true_rel_res,
        sol_rel_err, true_rel_res, true_rel_res,
        (unsigned long long)res_bits64.u,
        (unsigned long long)analytic_bytes,
        2 * n * elem_size
    );

    free(diag_c); free(x_true); free(b_fp64); free(x_out); free(Ax_fp64);
    return 0;
}
