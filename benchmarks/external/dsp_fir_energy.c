/*
 * Standard DSP FIR bandpass filter + output energy (plain C, zero RVV intrinsics, zero NUMPASS formatting).
 * Compiled with GCC 14 auto-vectorization: -O3 -march=rv64gcv -ffast-math
 */
#include <math.h>
#include <stdio.h>

#define NSAMPLES 4096
#define NTAPS 64

static float sig[NSAMPLES + NTAPS];
static float coeff[NTAPS];
static float out[NSAMPLES];

int main(void) {
    for (int i = 0; i < NSAMPLES + NTAPS; i++) {
        /* Multi-tone signal with large DC/low-frequency carrier + weak high-frequency signal */
        sig[i] = 1000.0f * sinf(0.01f * (float)i) + 0.5f * sinf(0.73f * (float)i);
    }
    /* Zero-sum alternating difference filter (cancels low-frequency carrier) */
    for (int k = 0; k < NTAPS; k++) {
        float w = 0.54f - 0.46f * cosf(2.0f * 3.14159265f * (float)k / (float)(NTAPS - 1));
        coeff[k] = ((k & 1) ? -1.0f : 1.0f) * w;
    }

    for (int n = 0; n < NSAMPLES; n++) {
        float acc = 0.0f;
        for (int k = 0; k < NTAPS; k++) {
            acc += sig[n + k] * coeff[k];
        }
        out[n] = acc;
    }

    float energy = 0.0f;
    for (int n = 0; n < NSAMPLES; n++) {
        energy += out[n] * out[n];
    }

    printf("%.9g\n", (double)energy);
    return 0;
}
