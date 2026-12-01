"""First Numerical Divergence detector: aligns execution checkpoints across VLENs."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from numpass.backends.base import BinaryMetadata, ExecutionRecord
from numpass.collector import float_bits_hex, ulp_distance

TRACE_PREFIXES = ("@NUMPASS_TRACE ", "@NUMAPORT_TRACE ")
TRACE_PREFIX = TRACE_PREFIXES[0]


@dataclass
class TraceEvent:
    """Single numerical checkpoint emitted during execution."""

    step: int
    stage: str
    value: float
    bits: str
    precision: str = "fp32"
    iteration: int | None = None


@dataclass
class StepComparison:
    """Cross-VLEN comparison at a single aligned trace step."""

    step: int
    stage: str
    iteration: int | None
    precision: str
    values_by_vlen: dict[int, float]
    bits_by_vlen: dict[int, str]
    diverged: bool
    max_ulp_diff: int | None
    spread: float | None
    rel_spread: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "stage": self.stage,
            "iteration": self.iteration,
            "precision": self.precision,
            "values_by_vlen": self.values_by_vlen,
            "bits_by_vlen": self.bits_by_vlen,
            "diverged": self.diverged,
            "max_ulp_diff": self.max_ulp_diff,
            "spread": self.spread,
            "rel_spread": self.rel_spread,
        }


@dataclass
class DivergenceReport:
    """Complete First Numerical Divergence analysis across VLENs."""

    vlens: list[int]
    total_checkpoints_aligned: int
    trace_lengths_by_vlen: dict[int, int]
    divergence_found: bool
    first_divergence: StepComparison | None
    max_divergence: StepComparison | None
    stage_first_divergence: dict[str, StepComparison] = field(default_factory=dict)
    trajectory_sample: list[StepComparison] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vlens": self.vlens,
            "total_checkpoints_aligned": self.total_checkpoints_aligned,
            "trace_lengths_by_vlen": self.trace_lengths_by_vlen,
            "divergence_found": self.divergence_found,
            "first_divergence": self.first_divergence.to_dict() if self.first_divergence else None,
            "max_divergence": self.max_divergence.to_dict() if self.max_divergence else None,
            "stage_first_divergence": {
                k: v.to_dict() for k, v in self.stage_first_divergence.items()
            },
            "trajectory_sample": [s.to_dict() for s in self.trajectory_sample],
        }


def parse_trace_events(record: ExecutionRecord) -> list[TraceEvent]:
    """Parse @NUMPASS_TRACE JSON lines from stderr (and stdout fallback)."""
    events: list[TraceEvent] = []
    combined = (record.stderr or "") + "\n" + (record.stdout or "")
    for idx, line in enumerate(combined.splitlines()):
        matched_prefix = next((p for p in TRACE_PREFIXES if line.startswith(p)), None)
        if not matched_prefix:
            continue
        raw = line[len(matched_prefix) :].strip()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        prec = str(obj.get("precision", "fp32"))
        val = float(obj["value"])
        bits = str(obj.get("bits") or float_bits_hex(val, prec))
        events.append(
            TraceEvent(
                step=int(obj.get("step", len(events) + 1)),
                stage=str(obj.get("stage", f"step_{idx}")),
                value=val,
                bits=bits.lower(),
                precision=prec,
                iteration=int(obj["iter"]) if "iter" in obj and obj["iter"] is not None else None,
            )
        )
    return events


def analyze_divergence(records: list[ExecutionRecord]) -> DivergenceReport:
    """Align checkpoint traces across VLENs and locate the First Numerical Divergence."""
    traces: dict[int, list[TraceEvent]] = {
        rec.config.vlen: parse_trace_events(rec) for rec in records
    }
    vlens = [rec.config.vlen for rec in records]
    lengths = {v: len(ev) for v, ev in traces.items()}
    min_len = min(lengths.values()) if lengths else 0

    first_div: StepComparison | None = None
    max_div: StepComparison | None = None
    stage_first: dict[str, StepComparison] = {}
    all_steps: list[StepComparison] = []

    for i in range(min_len):
        ref_ev = traces[vlens[0]][i]
        vals = {v: traces[v][i].value for v in vlens}
        bits = {v: traces[v][i].bits for v in vlens}
        unique_bits = set(bits.values())
        diverged = len(unique_bits) > 1

        finite_vals = [x for x in vals.values() if math.isfinite(x)]
        spread: float | None = None
        rel_spread: float | None = None
        max_ulp: int | None = None

        if len(finite_vals) >= 2:
            spread = max(finite_vals) - min(finite_vals)
            scale = max(abs(x) for x in finite_vals)
            rel_spread = spread / scale if scale > 0.0 else 0.0
            ulps = [
                ulp_distance(finite_vals[a], finite_vals[b], precision=ref_ev.precision)
                for a in range(len(finite_vals))
                for b in range(a + 1, len(finite_vals))
            ]
            valid_ulps = [u for u in ulps if u is not None]
            max_ulp = max(valid_ulps) if valid_ulps else None

        sc = StepComparison(
            step=ref_ev.step,
            stage=ref_ev.stage,
            iteration=ref_ev.iteration,
            precision=ref_ev.precision,
            values_by_vlen=vals,
            bits_by_vlen=bits,
            diverged=diverged,
            max_ulp_diff=max_ulp,
            spread=spread,
            rel_spread=rel_spread,
        )
        all_steps.append(sc)

        if diverged:
            if first_div is None:
                first_div = sc
            if ref_ev.stage not in stage_first:
                stage_first[ref_ev.stage] = sc
            if max_div is None or (sc.max_ulp_diff or 0) > (max_div.max_ulp_diff or 0):
                max_div = sc

    # Keep a concise trajectory sample (first 10 diverged steps + final step)
    div_steps = [s for s in all_steps if s.diverged]
    sample = div_steps[:8]
    if div_steps and div_steps[-1] not in sample:
        sample.append(div_steps[-1])

    return DivergenceReport(
        vlens=vlens,
        total_checkpoints_aligned=min_len,
        trace_lengths_by_vlen=lengths,
        divergence_found=(first_div is not None) or (len(set(lengths.values())) > 1),
        first_divergence=first_div,
        max_divergence=max_div,
        stage_first_divergence=stage_first,
        trajectory_sample=sample,
    )


def render_divergence_report(
    binary: BinaryMetadata,
    report: DivergenceReport,
    *,
    console: Console | None = None,
) -> None:
    """Render a clear terminal diagnosis of the First Numerical Divergence."""
    con = console or Console()
    header = (
        f"[bold]Binary:[/bold] {binary.path}  [dim](SHA-256: {binary.sha256[:16]}...)[/dim]\n"
        f"[bold]VLENs:[/bold] {report.vlens}  |  "
        f"[bold]Checkpoints aligned:[/bold] {report.total_checkpoints_aligned}  "
        f"[dim](per-VLEN counts: {report.trace_lengths_by_vlen})[/dim]"
    )
    con.print(Panel(header, title="NUMPASS Divergence — First Numerical Disagreement", border_style="magenta"))

    if report.total_checkpoints_aligned == 0:
        con.print(
            "[yellow]No @NUMPASS_TRACE checkpoints detected.[/yellow] "
            "Include kernels/common/numpass_trace.h or emit '@NUMPASS_TRACE {...}' lines to stderr."
        )
        return

    if not report.divergence_found:
        con.print(
            f"[bold green]ZERO DIVERGENCE:[/bold green] All {report.total_checkpoints_aligned} checkpoints "
            f"matched bit-for-bit across VLEN={report.vlens}."
        )
        return

    fd = report.first_divergence
    if fd is not None:
        con.print(
            f"[bold red]FIRST NUMERICAL DIVERGENCE DETECTED[/bold red]\n"
            f"  Step: [bold]{fd.step}[/bold]  |  Iteration: [bold]{fd.iteration}[/bold]  |  "
            f"Stage: [bold yellow]{fd.stage}[/bold yellow]  |  Precision: {fd.precision}\n"
            f"  Max ULP diff: [bold]{fd.max_ulp_diff}[/bold]  |  "
            f"Rel spread: {fd.rel_spread:.3e}"
        )
        t = Table(show_header=True, header_style="bold")
        t.add_column("VLEN", justify="right")
        t.add_column("Value", justify="right")
        t.add_column("Exact IEEE-754 Bits", justify="right")
        for v in report.vlens:
            t.add_row(str(v), f"{fd.values_by_vlen[v]:.9g}", fd.bits_by_vlen[v])
        con.print(t)

    if report.stage_first_divergence:
        con.print("\n[bold cyan]First Divergence by Stage:[/bold cyan]")
        st = Table(show_header=True, header_style="bold")
        st.add_column("Stage")
        st.add_column("First Step", justify="right")
        st.add_column("Iter", justify="right")
        st.add_column("ULP Diff", justify="right")
        st.add_column("Rel Spread", justify="right")
        for stage, sc in report.stage_first_divergence.items():
            st.add_row(
                stage,
                str(sc.step),
                str(sc.iteration) if sc.iteration is not None else "-",
                str(sc.max_ulp_diff),
                f"{sc.rel_spread:.3e}" if sc.rel_spread is not None else "-",
            )
        con.print(st)
