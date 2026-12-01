#include <math.h>
#include <riscv_vector.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 0x2545F4914F6CDD1DULL;
}

static double rand_uniform(uint64_t *state) {
    return (double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0);
}

/* Generate an ill-conditioned dot product pair (x, y) with controlled cancellation */
static void fill_dot_vectors(float *x, float *y, size_t n, double scale_large, uint64_t seed) {
    uint64_t st = seed ? seed : 0xCAFEBABE12345678ULL;
    size_t half = n / 2;
    /* First half: random scaled entries; second half: shuffled near-negations */
    for (size_t i = 0; i < half; i++) {
        double a = (rand_uniform(&st) * 2.0 - 1.0) * scale_large;
        double b = (rand_uniform(&st) * 2.0 - 1.0) * scale_large;
        x[i] = (float)a;
        y[i] = (float)b;
        /* Pair with near-cancelling term + small physical signal */
        x[half + i] = -x[i];
        y[half + i] = y[i] + (float)(1.0e-3 * (rand_uniform(&st) * 2.0 - 1.0));
    }
    if (n & 1) {
        x[n - 1] = 1.0f;
        y[n - 1] = 1.0f;
    }
    /* Fisher-Yates shuffle pairs together so cancelling partners land in different VLEN strips */
    for (size_t i = n - 1; i > 0; i--) {
        size_t j = (size_t)(xorshift64(&st) % (i + 1));
        float tx = x[i]; x[i] = x[j]; x[j] = tx;
        float ty = y[i]; y[i] = y[j]; y[j] = ty;
    }
}

/* VLA FP32 FMA dot product: vfmacc.vv + vfredosum.vs */
static float rvv_dot_fp32_fma(const float *x, const float *y, size_t n) {
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
        vacc = __riscv_vfmacc_vv_f32m1_tu(vacc, vx, vy, vl);
        i += vl;
    }
    vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vres = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vres);
}

/* VLA FP32->FP64 widening FMA dot product: vfwmacc.vv + vfredosum.vs */
static float rvv_dot_fp32_widen(const float *x, const float *y, size_t n) {
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vy = __riscv_vle32_v_f32m1(y + i, vl);
        vacc = __riscv_vfwmacc_vv_f64m2_tu(vacc, vx, vy, vl);
        i += vl;
    }
    vfloat64m1_t vzero = __riscv_vfmv_s_f_f64m1(0.0, 1);
    vfloat64m1_t vres = __riscv_vfredosum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    return (float)__riscv_vfmv_f_s_f64m1_f64(vres);
}

/* Independent FP64 compensated dot product reference */
static double ref_dot_fp64_neumaier(const float *x, const float *y, size_t n, double *abs_dot_out) {
    double sum = 0.0, c = 0.0, abs_sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        double prod = (double)x[i] * (double)y[i];
        abs_sum += fabs(prod);
        double t = sum + prod;
        if (fabs(sum) >= fabs(prod)) {
            c += (sum - t) + prod;
        } else {
            c += (prod - t) + sum;
        }
        sum = t;
    }
    if (abs_dot_out) *abs_dot_out = abs_sum;
    return sum + c;
}

int main(int argc, char **argv) {
    const char *mode = (argc > 1) ? argv[1] : "fma";
    size_t n = (argc > 2) ? (size_t)strtoull(argv[2], NULL, 10) : 4096;
    double scale = (argc > 3) ? strtod(argv[3], NULL) : 100.0;
    uint64_t seed = (argc > 4) ? strtoull(argv[4], NULL, 10) : 7;

    float *x = (float *)malloc(n * sizeof(float));
    float *y = (float *)malloc(n * sizeof(float));
    if (!x || !y) return 2;

    fill_dot_vectors(x, y, n, scale, seed);
    size_t vlmax_f32 = __riscv_vsetvlmax_e32m1();

    float res = 0.0f;
    if (strcmp(mode, "fma") == 0) {
        res = rvv_dot_fp32_fma(x, y, n);
    } else if (strcmp(mode, "widen") == 0) {
        res = rvv_dot_fp32_widen(x, y, n);
    } else {
        fprintf(stderr, "Unknown mode: %s (expected fma|widen)\n", mode);
        free(x); free(y);
        return 2;
    }

    double abs_dot = 0.0;
    double ref = ref_dot_fp64_neumaier(x, y, n, &abs_dot);
    double cond = (fabs(ref) > 0.0) ? (abs_dot / fabs(ref)) : 0.0;

    union { float f; uint32_t u; } bits;
    bits.f = res;

    printf(
        "{\"kernel\":\"dot\",\"mode\":\"%s\",\"n\":%zu,\"scale\":%.6g,\"seed\":%llu,"
        "\"vlmax_f32\":%zu,\"vlen_bits\":%zu,\"result\":%.9g,\"hex_float\":\"%a\","
        "\"fp32_bits\":\"0x%08x\",\"ref_fp64\":%.17g,\"condition_number\":%.6e,"
        "\"arch_bytes_loaded\":%zu}\n",
        mode, n, scale, (unsigned long long)seed,
        vlmax_f32, vlmax_f32 * 32, (double)res, (double)res,
        bits.u, ref, cond, 2 * n * sizeof(float)
    );

    free(x);
    free(y);
    return 0;
}
