#ifndef NUMPASS_TRACE_H
#define NUMPASS_TRACE_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static inline int numpass_trace_enabled(void) {
    static int cached = -1;
    if (cached == -1) {
        const char *env = getenv("NUMPASS_TRACE");
        cached = (env && env[0] == '1') ? 1 : 0;
    }
    return cached;
}

static inline void numpass_trace_f32(const char *stage, int iter, float val) {
    static int step = 0;
    if (!numpass_trace_enabled()) return;
    step++;
    union { float f; uint32_t u; } b;
    b.f = val;
    fprintf(
        stderr,
        "@NUMPASS_TRACE {\"step\":%d,\"iter\":%d,\"stage\":\"%s\","
        "\"precision\":\"fp32\",\"value\":%.9g,\"bits\":\"0x%08x\"}\n",
        step, iter, stage, (double)val, b.u
    );
}

static inline void numpass_trace_f64(const char *stage, int iter, double val) {
    static int step = 0;
    if (!numpass_trace_enabled()) return;
    step++;
    union { double d; uint64_t u; } b;
    b.d = val;
    fprintf(
        stderr,
        "@NUMPASS_TRACE {\"step\":%d,\"iter\":%d,\"stage\":\"%s\","
        "\"precision\":\"fp64\",\"value\":%.17g,\"bits\":\"0x%016llx\"}\n",
        step, iter, stage, val, (unsigned long long)b.u
    );
}

#endif
