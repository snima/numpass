"""Terminal, JSON, and HTML reporting for NUMPASS."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from numpass import __version__
from numpass.backends.base import BinaryMetadata, ExecutionRecord
from numpass.contract import ContractSpec, PortabilityEvaluation
from numpass.observe import RVVObservation


COVERAGE_DISCLAIMER = (
    "Empirical PASS/FAIL covers only the tested binary, input arguments, backend, "
    "and VLEN configurations. Empirical PASS does not prove numerical correctness "
    "for all inputs or all RVV microarchitectures."
)


def build_report_payload(
    *,
    binary: BinaryMetadata,
    spec: ContractSpec,
    records: list[ExecutionRecord],
    evaluation: PortabilityEvaluation,
    observation: RVVObservation | None = None,
) -> dict[str, Any]:
    """Assemble a canonical JSON-serializable report dictionary."""
    return {
        "tool": "NUMPASS",
        "version": __version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "binary": binary.to_dict(),
        "contract": {
            "name": spec.name,
            "isa": spec.isa,
            "vlens": spec.vlens,
            "elen": spec.elen,
            "precision": spec.precision,
            "args": spec.args,
            "absolute_error": spec.absolute_error,
            "relative_error": spec.relative_error,
            "max_ulp_diff": spec.max_ulp_diff,
            "max_cross_vlen_spread": spec.max_cross_vlen_spread,
            "max_cross_vlen_ulp": spec.max_cross_vlen_ulp,
            "finite_output": spec.finite_output,
            "metrics": spec.metrics,
        },
        "summary": {
            "isa_compliance": "PASS" if evaluation.isa_compliance_all else "FAIL",
            "numerical_accuracy": "PASS" if evaluation.numerical_accuracy_all else evaluation.overall_status,
            "numerical_portability": evaluation.numerical_portability,
            "disagreement_observed": evaluation.disagreement_observed,
            "unique_values_count": evaluation.unique_values_count,
            "cross_vlen_spread": evaluation.cross_vlen_spread,
            "cross_vlen_rel_spread": evaluation.cross_vlen_rel_spread,
            "cross_vlen_max_ulp": evaluation.cross_vlen_max_ulp,
            "reference_value": evaluation.reference_value,
            "reference_source": evaluation.reference_source,
            "ci_exit_code": evaluation.ci_exit_code(),
        },
        "evaluation": evaluation.to_dict(),
        "executions": [r.to_dict() for r in records],
        "observation": observation.to_dict() if observation else None,
        "coverage_limitations": COVERAGE_DISCLAIMER,
    }


def render_terminal_report(
    payload: dict[str, Any],
    *,
    console: Console | None = None,
) -> None:
    """Print a clear, structured terminal report using Rich."""
    con = console or Console()
    binary = payload["binary"]
    summary = payload["summary"]
    eval_data = payload["evaluation"]

    status_color = {
        "PASS": "bold green",
        "FAIL": "bold red",
        "UNKNOWN": "bold yellow",
    }.get(summary["numerical_portability"], "bold white")

    header = (
        f"[bold]Binary:[/bold] {Path(binary['path']).name}  "
        f"[dim](SHA-256: {binary['sha256'][:16]}...)[/dim]\n"
        f"[bold]Architecture:[/bold] {payload['contract']['isa'].upper()} "
        f"({binary['elf_class']}, {'static' if binary['is_static'] else 'dynamic'})\n"
        f"[bold]Reference:[/bold] "
        f"{summary['reference_value'] if summary['reference_value'] is not None else 'none'} "
        f"[dim]({summary['reference_source']})[/dim]"
    )
    con.print(Panel(header, title="NUMPASS — RISC-V Numerical Portability", border_style="cyan"))

    table = Table(show_header=True, header_style="bold")
    table.add_column("VLEN", justify="right")
    table.add_column("ISA", justify="center")
    table.add_column("Result", justify="right")
    table.add_column("Hex Float", justify="right")
    table.add_column("Abs Error", justify="right")
    table.add_column("Rel Error", justify="right")
    table.add_column("ULP", justify="right")
    table.add_column("Contract", justify="center")

    for r in eval_data["runs"]:
        c_style = {"PASS": "green", "FAIL": "red", "UNKNOWN": "yellow"}.get(r["status"], "white")
        val_str = f"{r['value']:.9g}" if r["value"] is not None else "-"
        abs_str = f"{r['abs_error']:.3e}" if r["abs_error"] is not None else "-"
        rel_str = f"{r['rel_error']:.3e}" if r["rel_error"] is not None else "-"
        ulp_str = str(r["ulp_error"]) if r["ulp_error"] is not None else "-"
        table.add_row(
            str(r["vlen"]),
            "[green]OK[/green]" if r["isa_compliant"] else "[red]ERR[/red]",
            val_str,
            r["hex_float"] or "-",
            abs_str,
            rel_str,
            ulp_str,
            f"[{c_style}]{r['status']}[/{c_style}]",
        )
    con.print(table)

    con.print(
        f"\n[bold]ISA Compliance:[/bold] {summary['isa_compliance']}  |  "
        f"[bold]Numerical Portability:[/bold] [{status_color}]{summary['numerical_portability']}[/{status_color}]"
    )

    if summary["disagreement_observed"]:
        spread = summary["cross_vlen_spread"]
        ulps = summary["cross_vlen_max_ulp"]
        con.print(
            f"[yellow]Observed disagreement:[/yellow] Same binary produced "
            f"{summary['unique_values_count']} distinct values across VLENs "
            f"(spread={spread:.3e}, max_cross_vlen_ulp={ulps})."
        )
    else:
        con.print("[green]Cross-VLEN agreement:[/green] All tested VLENs produced identical primary outputs.")

    for r in eval_data["runs"]:
        for v in r["violations"]:
            con.print(f"  [red]✗ VLEN={r['vlen']}:[/red] {v}")
    for gv in eval_data["global_violations"]:
        con.print(f"  [red]✗ Global:[/red] {gv}")

    obs = payload.get("observation")
    if obs and obs.get("available"):
        con.print("\n[bold cyan]RVV Observatory (Static Instruction Profile):[/bold cyan]")
        cats = obs.get("category_counts", {})
        cat_str = ", ".join(f"{k}={v}" for k, v in sorted(cats.items()))
        con.print(f"  Total RVV instructions: {obs['total_rvv_instructions']} ({cat_str})")
        for h in obs.get("hypotheses", []):
            con.print(f"  • {h}")

    con.print(f"\n[dim]Coverage note: {payload['coverage_limitations']}[/dim]")


def write_json_report(payload: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def write_html_report(payload: dict[str, Any], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary = payload["summary"]
    binary = payload["binary"]
    rows_html = []
    for r in payload["evaluation"]["runs"]:
        badge = r["status"]
        color = {"PASS": "#16a34a", "FAIL": "#dc2626", "UNKNOWN": "#d97706"}.get(badge, "#475569")
        val_s = f"{r['value']:.9g}" if r["value"] is not None else "-"
        abs_s = f"{r['abs_error']:.3e}" if r["abs_error"] is not None else "-"
        rel_s = f"{r['rel_error']:.3e}" if r["rel_error"] is not None else "-"
        ulp_s = str(r["ulp_error"]) if r["ulp_error"] is not None else "-"
        rows_html.append(
            f"<tr><td>{r['vlen']}</td><td>{'OK' if r['isa_compliant'] else 'ERR'}</td>"
            f"<td><code>{html.escape(val_s)}</code></td>"
            f"<td><code>{html.escape(r['hex_float'] or '-')}</code></td>"
            f"<td><code>{abs_s}</code></td><td><code>{rel_s}</code></td>"
            f"<td><code>{ulp_s}</code></td>"
            f"<td><span style='color:{color};font-weight:700'>{badge}</span></td></tr>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>NUMPASS Report — {html.escape(Path(binary['path']).name)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #0f172a; background: #f8fafc; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.5rem; margin-bottom: 1.5rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 1rem; }}
  th, td {{ padding: 0.6rem 0.8rem; border-bottom: 1px solid #e2e8f0; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  code {{ background: #f1f5f9; padding: 0.15rem 0.35rem; border-radius: 4px; }}
  .muted {{ color: #64748b; font-size: 0.9rem; }}
</style>
</head>
<body>
  <div class="card">
    <h1>NUMPASS Report</h1>
    <p><strong>Binary:</strong> <code>{html.escape(binary['path'])}</code><br/>
       <strong>SHA-256:</strong> <code>{html.escape(binary['sha256'])}</code><br/>
       <strong>ISA:</strong> <code>{html.escape(payload['contract']['isa'].upper())}</code> |
       <strong>Portability:</strong> <strong>{html.escape(summary['numerical_portability'])}</strong> |
       <strong>Disagreement Observed:</strong> {summary['disagreement_observed']}</p>
  </div>
  <div class="card">
    <h2>VLEN Comparison</h2>
    <table>
      <thead><tr><th>VLEN</th><th>ISA</th><th>Result</th><th>Hex Float</th><th>Abs Error</th><th>Rel Error</th><th>ULP</th><th>Contract</th></tr></thead>
      <tbody>{''.join(rows_html)}</tbody>
    </table>
  </div>
  <p class="muted">{html.escape(payload['coverage_limitations'])}</p>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out
