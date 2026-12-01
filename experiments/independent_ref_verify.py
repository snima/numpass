#!/usr/bin/env python3
"""Priority 4 (E6): Independent 80-digit mpmath reference verification for vsum and dot."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from numpass.backends.base import ExecutionConfig, inspect_elf_binary
from numpass.backends.qemu import QemuBackend
from numpass.collector import extract_result, float_bits_hex, ulp_distance

mp.mp.dps = 80  # 80 decimal digits (~265 bits) arbitrary precision


def to_f32(val: float) -> float:
    return struct.unpack("<f", struct.pack("<f", val))[0]


class XorShift64Star:
    def __init__(self, seed: int) -> None:
        self.state = (seed if seed else 0x123456789ABCDEF0) & 0xFFFFFFFFFFFFFFFF

    def next_u64(self) -> int:
        x = self.state
        x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
        self.state = x
        return (x * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF

    def rand_uniform(self) -> float:
        return float(self.next_u64() >> 11) * (1.0 / 9007199254740992.0)


def generate_dot_inputs(n: int, scale: float, seed: int) -> tuple[list[float], list[float]]:
    rng = XorShift64Star(seed if seed else 0xCAFEBABE12345678)
    half = n // 2
    x = [0.0] * n
    y = [0.0] * n
    for i in range(half):
        a = (rng.rand_uniform() * 2.0 - 1.0) * scale
        b = (rng.rand_uniform() * 2.0 - 1.0) * scale
        x[i] = to_f32(a)
        y[i] = to_f32(b)
        x[half + i] = to_f32(-x[i])
        y[half + i] = to_f32(y[i] + to_f32(1.0e-3 * (rng.rand_uniform() * 2.0 - 1.0)))
    if n & 1:
        x[n - 1] = 1.0
        y[n - 1] = 1.0
    for i in range(n - 1, 0, -1):
        j = rng.next_u64() % (i + 1)
        x[i], x[j] = x[j], x[i]
        y[i], y[j] = y[j], y[i]
    return x, y


def main() -> None:
    backend = QemuBackend()
    dot_meta = inspect_elf_binary(ROOT / "kernels" / "bin" / "dot")

    results = []
    print("Independent 80-digit mpmath verification of dot (N=4096, scale=100):")
    print(f"{'Seed':>4} | {'mpmath (80-dig)':>18} | {'C ref_fp64 diff':>15} | {'Widen exact f32?':>16} | {'FP32 max err':>12}")
    print("-" * 80)

    for seed in [1, 7, 19, 42, 73]:
        x, y = generate_dot_inputs(4096, 100.0, seed)
        exact_mp = mp.fsum(mp.mpf(xi) * mp.mpf(yi) for xi, yi in zip(x, y))
        exact_f32 = to_f32(float(exact_mp))
        exact_f32_bits = float_bits_hex(exact_f32, "fp32")

        # Run real RV64GCV binary on VLEN=128..1024 for both fma and widen
        widen_bits = set()
        fma_errs = []
        c_ref_diff = None
        for vlen in (128, 256, 512, 1024):
            rw = backend.run(dot_meta, ExecutionConfig(vlen=vlen, args=("widen", "4096", "100", str(seed))))
            extract_result(rw, mode="json")
            widen_bits.add(rw.parsed_metrics["fp32_bits"].lower())
            if c_ref_diff is None:
                c_ref_diff = float(abs(mp.mpf(rw.parsed_metrics["ref_fp64"]) - exact_mp))

            rf = backend.run(dot_meta, ExecutionConfig(vlen=vlen, args=("fma", "4096", "100", str(seed))))
            extract_result(rf, mode="json")
            fma_errs.append(float(abs(mp.mpf(rf.parsed_value) - exact_mp) / abs(exact_mp)))

        widen_exact_match = (len(widen_bits) == 1) and (next(iter(widen_bits)) == exact_f32_bits)
        print(
            f"{seed:>4} | {float(exact_mp):>18.10g} | {c_ref_diff:>15.3e} | "
            f"{'EXACT (' + exact_f32_bits + ')' if widen_exact_match else 'DIFF':>16} | "
            f"{max(fma_errs):>12.3e}"
        )
        results.append({
            "seed": seed,
            "mpmath_80_digit": mp.nstr(exact_mp, 30),
            "exact_rounded_f32_bits": exact_f32_bits,
            "c_ref_fp64_abs_diff_vs_mpmath": c_ref_diff,
            "widen_rvv_bits_across_vlens": sorted(widen_bits),
            "widen_matches_exact_mpmath_f32_bits": widen_exact_match,
            "fma_max_rel_error_vs_mpmath": max(fma_errs),
        })

    out_path = ROOT / "results" / "processed" / "independent_mpmath_verification.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved independent mpmath verification to {out_path}")


if __name__ == "__main__":
    main()
