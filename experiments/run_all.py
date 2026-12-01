#!/usr/bin/env python3
"""Run the complete NUMPASS E1-E6 experimental suite on real RV64GCV binaries under QEMU."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from numpass.backends.base import ExecutionConfig, inspect_elf_binary
from numpass.backends.qemu import QemuBackend
from numpass.collector import extract_result, ulp_distance
from numpass.observe import observe_binary

VLENS = [128, 256, 512, 1024]


def run_grid(backend: QemuBackend, bin_path: Path, args: list[str], vlens: list[int] = VLENS) -> dict:
    meta = inspect_elf_binary(bin_path)
    runs = []
    for v in vlens:
        rec = backend.run(meta, ExecutionConfig(vlen=v, args=tuple(args)))
        extract_result(rec, mode="json")
        runs.append(rec.parsed_metrics)
    return {
        "binary": meta.to_dict(),
        "args": args,
        "runs": runs,
    }


def main() -> None:
    backend = QemuBackend()
    bin_dir = ROOT / "kernels" / "bin"
    raw_dir = ROOT / "results" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    suite: dict = {
        "backend": backend.name,
        "backend_version": backend.version(),
        "vlens": VLENS,
        "observations": {},
        "e1_vsum_seeds": [],
        "e1_dot_seeds": [],
        "e2_cg_sweep": [],
        "e2_mgs_sweep": [],
    }

    # Static RVV observatory for all 4 binaries
    for name in ("vsum", "dot", "cg_rvv", "mgs_rvv"):
        meta = inspect_elf_binary(bin_dir / name)
        suite["observations"][name] = {
            "binary": meta.to_dict(),
            "observation": observe_binary(meta).to_dict(),
        }

    # E1 & E6: Vector sum across 8 independent seeds (osum vs usum vs widen)
    print("[E1] Running vsum sweep across 8 seeds...")
    for seed in [1, 7, 13, 42, 99, 123, 256, 777]:
        for mode in ("osum", "usum", "widen"):
            suite["e1_vsum_seeds"].append(
                run_grid(backend, bin_dir / "vsum", [mode, "4096", "cancel", str(seed)])
            )

    # E1 & E6: Dot product across 10 independent seeds (fma vs widen)
    print("[E1] Running dot product sweep across 10 seeds...")
    for seed in [1, 3, 7, 11, 19, 29, 42, 73, 101, 211]:
        for mode in ("fma", "widen"):
            suite["e1_dot_seeds"].append(
                run_grid(backend, bin_dir / "dot", [mode, "4096", "100", str(seed)])
            )

    # E2, E3, E5, E6: Conjugate Gradient 2D Elliptic PDE across multiple sizes & anisotropies
    print("[E2/E5] Running CG 2D PDE sweep...")
    cg_cases = [
        ("48", "48", "1e-6", "1500", "100"),
        ("48", "48", "1e-6", "1500", "1000"),
        ("64", "64", "1e-6", "1500", "100"),
        ("64", "64", "1e-6", "1500", "1000"),
        ("64", "64", "5e-7", "1500", "1000"),
        ("64", "64", "1e-6", "1500", "5000"),
    ]
    for nx, ny, tol, max_it, aniso in cg_cases:
        for mode in ("fp32", "widen_dot"):
            suite["e2_cg_sweep"].append(
                run_grid(backend, bin_dir / "cg_rvv", [mode, nx, ny, tol, max_it, aniso])
            )

    # E2, E3, E6: Modified Gram-Schmidt across column counts k = 10..18
    print("[E2/E3] Running MGS Vandermonde sweep...")
    for k in [10, 12, 14, 16, 18]:
        for mode in ("fp32", "widen_dot"):
            suite["e2_mgs_sweep"].append(
                run_grid(backend, bin_dir / "mgs_rvv", [mode, "512", str(k), "5e-5"])
            )

    out_path = raw_dir / "experiment_suite.json"
    out_path.write_text(json.dumps(suite, indent=2), encoding="utf-8")
    print(f"Saved raw experiment suite to {out_path}")

    # Quick summary printout
    print("\n--- CG SWEEP SUMMARY (Iterations & Arch Bytes) ---")
    for entry in suite["e2_cg_sweep"]:
        mode, nx, ny, tol, _, aniso = entry["args"]
        iters = [r["iterations"] for r in entry["runs"]]
        res = [r["true_rel_residual_fp64"] for r in entry["runs"]]
        mb = [r["arch_bytes_accessed"] / 1e6 for r in entry["runs"]]
        print(
            f"CG {nx}x{ny} aniso={aniso:>4} tol={tol:>4} {mode:>9} | "
            f"iters={iters} | MB={[round(x, 2) for x in mb]} | res={[f'{x:.2e}' for x in res]}"
        )


if __name__ == "__main__":
    main()
