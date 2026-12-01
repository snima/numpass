/*
 * Standard PolyBench-style BiCG kernel (plain C, zero RVV intrinsics, zero NUMPASS formatting).
 * Compiled with GCC 14 auto-vectorization: -O3 -march=rv64gcv -ffast-math
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define M 256
#define N 256

static float A[N][M];
static float s[M];
static float q[N];
static float p[M];
static float r[N];

int main(void) {
    for (int i = 0; i < M; i++) {
        p[i] = (float)sin((double)(i + 1) * 0.7) * 100.0f;
        s[i] = 0.0f;
    }
    for (int i = 0; i < N; i++) {
        r[i] = (float)cos((double)(i + 1) * 1.3) * 100.0f;
        q[i] = 0.0f;
        for (int j = 0; j < M; j++) {
            A[i][j] = (float)sin((double)((i + 1) * (j + 3)) * 0.17) * 10.0f;
        }
    }

    for (int i = 0; i < N; i++) {
        float qi = 0.0f;
        for (int j = 0; j < M; j++) {
            s[j] += r[i] * A[i][j];
            qi += A[i][j] * p[j];
        }
        q[i] = qi;
    }

    float checksum = 0.0f;
    for (int i = 0; i < M; i++) checksum += s[i];
    for (int i = 0; i < N; i++) checksum += q[i];

    printf("%.9g\n", (double)checksum);
    return 0;
}
