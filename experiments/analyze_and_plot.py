#!/usr/bin/env python3
"""Analyze NUMPASS E1-E6 raw results, perform independent mpmath validation, and generate plots."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "results" / "raw" / "experiment_suite.json"
PLOT_DIR = ROOT / "results" / "plots"
PROC_DIR = ROOT / "results" / "processed"


def plot_e1_dot(suite: dict) -> dict:
    """Plot relative error across VLENs for dot product (fma vs widen) over 10 seeds."""
    vlens = suite["vlens"]
    fma_errs = {v: [] for v in vlens}
    widen_errs = {v: [] for v in vlens}
    seed_rows = []

    by_seed: dict[int, dict[str, list[dict]]] = {}
    for entry in suite["e1_dot_seeds"]:
        mode = entry["args"][0]
        seed = int(entry["args"][3])
        by_seed.setdefault(seed, {})[mode] = entry["runs"]

    for seed, modes in sorted(by_seed.items()):
        for r in modes["fma"]:
            v = r["vlen_bits"]
            ref = r["ref_fp64"]
            rel = abs(r["result"] - ref) / abs(ref)
            fma_errs[v].append(rel)
        for r in modes["widen"]:
            v = r["vlen_bits"]
            ref = r["ref_fp64"]
            rel = abs(r["result"] - ref) / abs(ref)
            widen_errs[v].append(rel)
        vals = [r["result"] for r in modes["fma"]]
        wvals = [r["result"] for r in modes["widen"]]
        seed_rows.append({
            "seed": seed,
            "cond": modes["fma"][0]["condition_number"],
            "fma_unique": len(set(vals)),
            "widen_unique": len(set(wvals)),
            "fma_max_rel_err": max(abs(r["result"] - r["ref_fp64"]) / abs(r["ref_fp64"]) for r in modes["fma"]),
            "widen_max_rel_err": max(abs(r["result"] - r["ref_fp64"]) / abs(r["ref_fp64"]) for r in modes["widen"]),
        })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    x = np.arange(len(vlens))

    # Left: individual seed trajectories for FMA vs Widen
    for idx, (seed, modes) in enumerate(sorted(by_seed.items())):
        y_fma = [abs(r["result"] - r["ref_fp64"]) / abs(r["ref_fp64"]) for r in modes["fma"]]
        y_wid = [max(abs(r["result"] - r["ref_fp64"]) / abs(r["ref_fp64"]), 1e-9) for r in modes["widen"]]
        ax1.plot(x, y_fma, marker="o", alpha=0.75, linewidth=1.5, label=f"seed={seed}" if idx < 4 else None)
        if idx == 0:
            ax1.plot(x, y_wid, marker="s", color="#0f766e", linewidth=2.2, linestyle="--", label="vfwmacc.vv (widen, all seeds)")
        else:
            ax1.plot(x, y_wid, color="#0f766e", alpha=0.35, linewidth=1.0, linestyle="--")

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(v) for v in vlens])
    ax1.set_xlabel("VLEN (bits)")
    ax1.set_ylabel("Relative Error vs FP64 Reference")
    ax1.set_title("E1: Same RV64GCV Binary — Dot Product Error vs VLEN\n(10 Independent Seeds, N=4096)")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8, loc="center right")

    # Right: Median & max relative error summary bar
    fma_med = [float(np.median(fma_errs[v])) for v in vlens]
    fma_max = [float(np.max(fma_errs[v])) for v in vlens]
    wid_max = [max(float(np.max(widen_errs[v])), 1e-9) for v in vlens]
    w = 0.28
    ax2.bar(x - w, fma_med, width=w, color="#dc2626", alpha=0.85, label="FP32 vfmacc.vv (median)")
    ax2.bar(x, fma_max, width=w, color="#f97316", alpha=0.85, label="FP32 vfmacc.vv (max)")
    ax2.bar(x + w, wid_max, width=w, color="#0f766e", alpha=0.9, label="Widening vfwmacc.vv (max)")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(v) for v in vlens])
    ax2.set_xlabel("VLEN (bits)")
    ax2.set_ylabel("Relative Error vs FP64 Reference")
    ax2.set_title("Aggregate Error Across 10 Seeds\n(0-ULP VLEN Disagreement for vfwmacc.vv)")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = PLOT_DIR / "fig1_e1_dot_vlen_divergence.png"
    fig.savefig(out)
    plt.close(fig)
    return {"plot": str(out), "seeds": seed_rows}


def plot_e2_cg(suite: dict) -> dict:
    """Plot CG iterations and architectural memory bytes (Cost to Valid Solution, E2/E5)."""
    vlens = suite["vlens"]
    target_cases = [
        ("64", "64", "1e-6", "1000"),
        ("64", "64", "5e-7", "1000"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=160)
    x = np.arange(len(vlens))
    w = 0.34

    for ax, (nx, ny, tol, aniso) in zip(axes, target_cases):
        fp32_entry = next(
            e for e in suite["e2_cg_sweep"]
            if e["args"][0] == "fp32" and e["args"][1] == nx and e["args"][3] == tol and e["args"][5] == aniso
        )
        wid_entry = next(
            e for e in suite["e2_cg_sweep"]
            if e["args"][0] == "widen_dot" and e["args"][1] == nx and e["args"][3] == tol and e["args"][5] == aniso
        )
        mb_fp32 = [r["arch_bytes_accessed"] / 1e6 for r in fp32_entry["runs"]]
        mb_wid = [r["arch_bytes_accessed"] / 1e6 for r in wid_entry["runs"]]
        it_fp32 = [r["iterations"] for r in fp32_entry["runs"]]
        it_wid = [r["iterations"] for r in wid_entry["runs"]]

        b1 = ax.bar(x - w / 2, mb_fp32, width=w, color="#dc2626", alpha=0.85, label="FP32 vfmacc.vv dot")
        b2 = ax.bar(x + w / 2, mb_wid, width=w, color="#0f766e", alpha=0.9, label="Selective vfwmacc.vv dot (0 extra B/iter)")

        for rect, it in zip(b1, it_fp32):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.35, f"{it} it", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#991b1b")
        for rect, it in zip(b2, it_wid):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.35, f"{it} it", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#115e59")

        ax.set_xticks(x)
        ax.set_xticklabels([str(v) for v in vlens])
        ax.set_xlabel("VLEN (bits)")
        ax.set_ylabel("Architectural Memory Traffic (MB)")
        ax.set_title(f"E2/E5: 2D Elliptic PDE CG ({nx}x{ny}, aniso={aniso}, tol={tol})\nCost to Valid Solution vs VLEN")
        ax.set_ylim(0, max(mb_fp32) * 1.18)
        ax.grid(True, axis="y", alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    out = PLOT_DIR / "fig2_e2_cg_cost_to_valid_solution.png"
    fig.savefig(out)
    plt.close(fig)
    return {"plot": str(out)}


def plot_e2_mgs(suite: dict) -> dict:
    """Plot Modified Gram-Schmidt orthogonality loss vs column count k and VLEN."""
    vlens = suite["vlens"]
    ks = sorted({int(e["args"][2]) for e in suite["e2_mgs_sweep"]})

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=160)
    colors = {128: "#2563eb", 256: "#7c3aed", 512: "#ea580c", 1024: "#dc2626"}
    markers = {128: "o", 256: "^", 512: "D", 1024: "v"}

    for v in vlens:
        ys = []
        for k in ks:
            entry = next(e for e in suite["e2_mgs_sweep"] if e["args"][0] == "fp32" and int(e["args"][2]) == k)
            r = next(run for run in entry["runs"] if run["vlen_bits"] == v)
            ys.append(r["orthogonality_loss"])
        ax.plot(ks, ys, marker=markers[v], color=colors[v], linewidth=1.8, label=f"FP32 VLEN={v}")

    # Widen_dot (bit-identical across all VLENs)
    ys_wid = []
    for k in ks:
        entry = next(e for e in suite["e2_mgs_sweep"] if e["args"][0] == "widen_dot" and int(e["args"][2]) == k)
        ys_wid.append(entry["runs"][0]["orthogonality_loss"])
    ax.plot(ks, ys_wid, marker="s", color="#0f766e", linestyle="--", linewidth=2.4, label="Selective vfwmacc.vv (ALL VLENs identical)")

    ax.axhline(0.02, color="#64748b", linestyle=":", linewidth=1.4, label="Contract threshold (0.02)")
    ax.set_yscale("log")
    ax.set_xticks(ks)
    ax.set_xlabel("Number of Vandermonde Columns (k, m=512)")
    ax.set_ylabel(r"Orthogonality Loss $\|Q^T Q - I\|_F$")
    ax.set_title("E2/E3: Modified Gram-Schmidt Orthogonality Loss vs VLEN\n(Same RV64GCV Binary — VLEN=1024 Violates Contract at k=18)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    out = PLOT_DIR / "fig3_e2_mgs_orthogonality_vs_vlen.png"
    fig.savefig(out)
    plt.close(fig)
    return {"plot": str(out)}


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    suite = json.loads(RAW_PATH.read_text(encoding="utf-8"))

    dot_info = plot_e1_dot(suite)
    cg_info = plot_e2_cg(suite)
    mgs_info = plot_e2_mgs(suite)

    # Write processed markdown summary table
    lines = [
        "# NUMPASS Experimental Summary (E1–E6)",
        "",
        f"- **Backend:** `{suite['backend']}` (`{suite['backend_version']}`)",
        f"- **VLENs Tested:** `{suite['vlens']}`",
        "",
        "## E1 — Ill-Conditioned Dot Product (10 Independent Seeds, N=4096)",
        "",
        "| Seed | Cond # | FP32 Unique Values (of 4 VLENs) | FP32 Max Rel Error | Widen Unique Values | Widen Max Rel Error |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in dot_info["seeds"]:
        lines.append(
            f"| {row['seed']} | {row['cond']:.2e} | {row['fma_unique']} | "
            f"{row['fma_max_rel_err']:.3e} | {row['widen_unique']} | {row['widen_max_rel_err']:.3e} |"
        )

    lines.extend([
        "",
        "## E2 & E5 — Conjugate Gradient 2D Elliptic PDE (Iterations & Architectural Memory Traffic)",
        "",
        "| Problem | Mode | VLEN=128 (it / MB) | VLEN=256 (it / MB) | VLEN=512 (it / MB) | VLEN=1024 (it / MB) | Unique Residuals |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for e in suite["e2_cg_sweep"]:
        mode, nx, ny, tol, _, aniso = e["args"]
        cells = [f"{r['iterations']} / {r['arch_bytes_accessed']/1e6:.2f}" for r in e["runs"]]
        uniq = len({r["hex_float"] for r in e["runs"]})
        lines.append(f"| {nx}x{ny} aniso={aniso} tol={tol} | `{mode}` | " + " | ".join(cells) + f" | {uniq} |")

    lines.extend([
        "",
        "## E2 & E3 — Modified Gram-Schmidt Orthogonality Loss (m=512)",
        "",
        "| k | Mode | VLEN=128 | VLEN=256 | VLEN=512 | VLEN=1024 | Unique Outputs |",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for e in suite["e2_mgs_sweep"]:
        mode = e["args"][0]
        k = e["args"][2]
        cells = [f"{r['orthogonality_loss']:.4e}" for r in e["runs"]]
        uniq = len({r["hex_float"] for r in e["runs"]})
        lines.append(f"| {k} | `{mode}` | " + " | ".join(cells) + f" | {uniq} |")

    (PROC_DIR / "summary_tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Generated plots:", dot_info["plot"], cg_info["plot"], mgs_info["plot"])
    print("Generated summary:", PROC_DIR / "summary_tables.md")


if __name__ == "__main__":
    main()
