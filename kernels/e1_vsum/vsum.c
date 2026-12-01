#include <math.h>
#include <riscv_vector.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Deterministic xorshift64* PRNG for reproducible test vectors across runs */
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

static void fill_vector(float *x, size_t n, const char *dist, uint64_t seed) {
    uint64_t st = seed ? seed : 0x123456789ABCDEF0ULL;
    if (strcmp(dist, "cancel") == 0) {
        /* Large positive/negative cancelling terms + small signal (high condition number) */
        for (size_t i = 0; i < n; i++) {
            double u = rand_uniform(&st) * 2.0 - 1.0;
            if (i % 4 == 0) {
                x[i] = (float)(1.0e5 * u);
            } else if (i % 4 == 1) {
                x[i] = -x[i - 1] + (float)(1.0e-1 * (rand_uniform(&st) - 0.5));
            } else {
                x[i] = (float)(1.0e3 * u);
            }
        }
    } else if (strcmp(dist, "decay") == 0) {
        /* Alternating decaying series */
        for (size_t i = 0; i < n; i++) {
            double sign = (i & 1) ? -1.0 : 1.0;
            x[i] = (float)(sign * (1.0 + 0.5 * rand_uniform(&st)) / (1.0 + 0.01 * (double)i));
        }
    } else {
        /* Default: mixed-magnitude uniform [-100, 100] */
        for (size_t i = 0; i < n; i++) {
            x[i] = (float)((rand_uniform(&st) * 2.0 - 1.0) * 100.0);
        }
    }
}

/* Strip-mined VLA FP32 accumulation + ordered reduction (vfredosum) */
static float rvv_sum_fp32_osum(const float *x, size_t n) {
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        /* Tail-undisturbed (tu) preserves lanes >= vl on final partial strip */
        vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, vx, vl);
        i += vl;
    }
    vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vres = __riscv_vfredosum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vres);
}

/* Strip-mined VLA FP32 accumulation + unordered reduction (vfredusum) */
static float rvv_sum_fp32_usum(const float *x, size_t n) {
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vacc = __riscv_vfadd_vv_f32m1_tu(vacc, vacc, vx, vl);
        i += vl;
    }
    vfloat32m1_t vzero = __riscv_vfmv_s_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vres = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vres);
}

/* Strip-mined VLA widening accumulation (FP32 inputs -> FP64 accumulator via vfwadd.wv) */
static float rvv_sum_fp32_widen(const float *x, size_t n) {
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vfloat64m2_t vacc = __riscv_vfmv_v_f_f64m2(0.0, vlmax);
    size_t i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1(n - i);
        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vacc = __riscv_vfwadd_wv_f64m2_tu(vacc, vacc, vx, vl);
        i += vl;
    }
    vfloat64m1_t vzero = __riscv_vfmv_s_f_f64m1(0.0, 1);
    vfloat64m1_t vres = __riscv_vfredosum_vs_f64m2_f64m1(vacc, vzero, vlmax);
    return (float)__riscv_vfmv_f_s_f64m1_f64(vres);
}

/* Independent FP64 Neumaier compensated reference */
static double ref_sum_fp64_neumaier(const float *x, size_t n) {
    double sum = 0.0;
    double c = 0.0;
    for (size_t i = 0; i < n; i++) {
        double xi = (double)x[i];
        double t = sum + xi;
        if (fabs(sum) >= fabs(xi)) {
            c += (sum - t) + xi;
        } else {
            c += (xi - t) + sum;
        }
        sum = t;
    }
    return sum + c;
}

int main(int argc, char **argv) {
    const char *mode = (argc > 1) ? argv[1] : "osum";
    size_t n = (argc > 2) ? (size_t)strtoull(argv[2], NULL, 10) : 4096;
    const char *dist = (argc > 3) ? argv[3] : "cancel";
    uint64_t seed = (argc > 4) ? strtoull(argv[4], NULL, 10) : 42;

    float *x = (float *)malloc(n * sizeof(float));
    if (!x) {
        fprintf(stderr, "malloc failed\n");
        return 2;
    }
    fill_vector(x, n, dist, seed);

    size_t vlmax_f32 = __riscv_vsetvlmax_e32m1();
    float res = 0.0f;
    if (strcmp(mode, "osum") == 0) {
        res = rvv_sum_fp32_osum(x, n);
    } else if (strcmp(mode, "usum") == 0) {
        res = rvv_sum_fp32_usum(x, n);
    } else if (strcmp(mode, "widen") == 0) {
        res = rvv_sum_fp32_widen(x, n);
    } else {
        fprintf(stderr, "Unknown mode: %s (expected osum|usum|widen)\n", mode);
        free(x);
        return 2;
    }

    double ref = ref_sum_fp64_neumaier(x, n);
    double cond_num = 0.0;
    for (size_t i = 0; i < n; i++) {
        cond_num += fabs((double)x[i]);
    }
    double cond = (fabs(ref) > 0.0) ? (cond_num / fabs(ref)) : 0.0;

    union { float f; uint32_t u; } bits;
    bits.f = res;

    printf(
        "{\"kernel\":\"vsum\",\"mode\":\"%s\",\"dist\":\"%s\",\"n\":%zu,\"seed\":%llu,"
        "\"vlmax_f32\":%zu,\"vlen_bits\":%zu,\"result\":%.9g,\"hex_float\":\"%a\","
        "\"fp32_bits\":\"0x%08x\",\"ref_fp64\":%.17g,\"condition_number\":%.6e,"
        "\"arch_bytes_loaded\":%zu}\n",
        mode, dist, n, (unsigned long long)seed,
        vlmax_f32, vlmax_f32 * 32, (double)res, (double)res,
        bits.u, ref, cond, n * sizeof(float)
    );

    free(x);
    return 0;
}
