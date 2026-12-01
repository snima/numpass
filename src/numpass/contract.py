"""Numerical contract specification and evaluation engine for NUMPASS."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from numpass.backends.base import ExecutionRecord
from numpass.collector import ulp_distance


class ContractError(ValueError):
    """Raised when a numerical contract YAML is malformed or invalid."""


@dataclass
class ContractSpec:
    """Declarative numerical portability contract."""

    name: str = "default"
    isa: str = "rv64gcv"
    vlens: list[int] = field(default_factory=lambda: [128, 256, 512])
    elen: int = 64
    precision: str = "fp32"
    args: list[str] = field(default_factory=list)
    metric_key: str = "result"
    absolute_error: float | None = None
    relative_error: float | None = None
    max_ulp_diff: int | None = None
    max_cross_vlen_spread: float | None = None
    max_cross_vlen_ulp: int | None = None
    finite_output: bool = True
    metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    reference_type: str | None = None  # "value", "command", "none"
    reference_value: float | None = None
    reference_command: list[str] | None = None
    report_formats: list[str] = field(default_factory=lambda: ["terminal"])

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ContractSpec":
        p = Path(path)
        if not p.exists():
            raise ContractError(f"Contract file not found: {p}")
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ContractError(f"Invalid YAML in contract {p}: {exc}") from exc

        if not isinstance(raw, dict):
            raise ContractError(f"Contract root must be a YAML mapping: {p}")

        arch = raw.get("architecture", {}) or {}
        nc = raw.get("numerical_contract", {}) or {}
        ref = raw.get("reference", {}) or {}
        rep = raw.get("report", {}) or {}

        vlens = arch.get("vlen", [128, 256, 512])
        if isinstance(vlens, int):
            vlens = [vlens]
        vlens = [int(v) for v in vlens]

        args = raw.get("args", [])
        if isinstance(args, str):
            args = args.split()
        else:
            args = [str(a) for a in args]

        ref_type = ref.get("type")
        ref_val = ref.get("value")
        if ref_val is not None:
            ref_val = float(ref_val)
        ref_cmd = ref.get("command")
        if isinstance(ref_cmd, str):
            ref_cmd = ref_cmd.split()

        return cls(
            name=str(raw.get("name", p.stem)),
            isa=str(arch.get("isa", "rv64gcv")),
            vlens=vlens,
            elen=int(arch.get("elen", 64)),
            precision=str(nc.get("precision", "fp32")),
            args=args,
            metric_key=str(nc.get("metric_key", "result")),
            absolute_error=(
                float(nc["absolute_error"]) if nc.get("absolute_error") is not None else None
            ),
            relative_error=(
                float(nc["relative_error"]) if nc.get("relative_error") is not None else None
            ),
            max_ulp_diff=(
                int(nc["max_ulp_diff"]) if nc.get("max_ulp_diff") is not None else None
            ),
            max_cross_vlen_spread=(
                float(nc["max_cross_vlen_spread"])
                if nc.get("max_cross_vlen_spread") is not None
                else None
            ),
            max_cross_vlen_ulp=(
                int(nc["max_cross_vlen_ulp"])
                if nc.get("max_cross_vlen_ulp") is not None
                else None
            ),
            finite_output=bool(nc.get("finite_output", True)),
            metrics=dict(nc.get("metrics", {}) or {}),
            reference_type=ref_type,
            reference_value=ref_val,
            reference_command=ref_cmd,
            report_formats=list(rep.get("formats", ["terminal"])),
        )


@dataclass
class RunEvaluation:
    """Contract evaluation for a single VLEN execution."""

    vlen: int
    status: str  # "PASS", "FAIL", "UNKNOWN"
    isa_compliant: bool
    value: float | None
    hex_float: str | None
    abs_error: float | None
    rel_error: float | None
    ulp_error: int | None
    violations: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vlen": self.vlen,
            "status": self.status,
            "isa_compliant": self.isa_compliant,
            "value": self.value,
            "hex_float": self.hex_float,
            "abs_error": self.abs_error,
            "rel_error": self.rel_error,
            "ulp_error": self.ulp_error,
            "violations": self.violations,
            "metrics": self.metrics,
        }


@dataclass
class PortabilityEvaluation:
    """Aggregate contract evaluation across all tested VLEN configurations."""

    overall_status: str  # "PASS", "FAIL", "UNKNOWN"
    isa_compliance_all: bool
    numerical_accuracy_all: bool
    numerical_portability: str  # "PASS", "FAIL", "UNKNOWN"
    reference_value: float | None
    reference_source: str
    cross_vlen_spread: float | None
    cross_vlen_rel_spread: float | None
    cross_vlen_max_ulp: int | None
    unique_values_count: int
    disagreement_observed: bool
    runs: list[RunEvaluation] = field(default_factory=list)
    global_violations: list[str] = field(default_factory=list)

    def ci_exit_code(self) -> int:
        if self.overall_status == "PASS":
            return 0
        if self.overall_status == "FAIL":
            return 1
        return 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "isa_compliance_all": self.isa_compliance_all,
            "numerical_accuracy_all": self.numerical_accuracy_all,
            "numerical_portability": self.numerical_portability,
            "reference_value": self.reference_value,
            "reference_source": self.reference_source,
            "cross_vlen_spread": self.cross_vlen_spread,
            "cross_vlen_rel_spread": self.cross_vlen_rel_spread,
            "cross_vlen_max_ulp": self.cross_vlen_max_ulp,
            "unique_values_count": self.unique_values_count,
            "disagreement_observed": self.disagreement_observed,
            "global_violations": self.global_violations,
            "runs": [r.to_dict() for r in self.runs],
        }


def resolve_reference(spec: ContractSpec) -> tuple[float | None, str]:
    """Resolve the independent numerical reference value if configured."""
    if spec.reference_value is not None:
        return spec.reference_value, spec.reference_type or "inline-value"

    if spec.reference_type == "command" and spec.reference_command:
        proc = subprocess.run(
            spec.reference_command,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            raise ContractError(
                f"Reference command failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        return float(proc.stdout.strip().splitlines()[-1]), f"command: {' '.join(spec.reference_command)}"

    return None, "none"


def evaluate_contract(
    records: list[ExecutionRecord],
    spec: ContractSpec,
    *,
    override_reference: float | None = None,
) -> PortabilityEvaluation:
    """Evaluate all execution records against a numerical contract."""
    if override_reference is not None:
        ref_val, ref_src = override_reference, "cli-override"
    else:
        ref_val, ref_src = resolve_reference(spec)

    run_evals: list[RunEvaluation] = []
    finite_vals: list[float] = []
    any_unknown = False

    for rec in records:
        violations: list[str] = []
        val = rec.parsed_value
        abs_err: float | None = None
        rel_err: float | None = None
        ulp_err: int | None = None

        if not rec.isa_compliant:
            violations.append(f"Non-zero exit status ({rec.returncode}); ISA execution failed.")

        if val is not None:
            if spec.finite_output and not math.isfinite(val):
                violations.append(f"Non-finite output: {val}")
            elif math.isfinite(val):
                finite_vals.append(val)

            if ref_val is not None and math.isfinite(val) and math.isfinite(ref_val):
                abs_err = abs(val - ref_val)
                denom = abs(ref_val) if abs(ref_val) > 0.0 else 1.0
                rel_err = abs_err / denom
                ulp_err = ulp_distance(val, ref_val, precision=spec.precision)

                if spec.absolute_error is not None and abs_err > spec.absolute_error:
                    violations.append(
                        f"abs_error={abs_err:.3e} exceeds limit {spec.absolute_error:.3e}"
                    )
                if spec.relative_error is not None and rel_err > spec.relative_error:
                    violations.append(
                        f"rel_error={rel_err:.3e} exceeds limit {spec.relative_error:.3e}"
                    )
                if (
                    spec.max_ulp_diff is not None
                    and ulp_err is not None
                    and ulp_err > spec.max_ulp_diff
                ):
                    violations.append(
                        f"ulp_error={ulp_err} exceeds limit {spec.max_ulp_diff}"
                    )
            elif (
                spec.absolute_error is not None
                or spec.relative_error is not None
                or spec.max_ulp_diff is not None
            ) and ref_val is None:
                any_unknown = True

        # Check custom metric bounds (e.g. iterations, residual_norm, orthogonality_loss)
        for m_name, bounds in spec.metrics.items():
            if m_name not in rec.parsed_metrics:
                violations.append(f"Missing required metric '{m_name}'")
                continue
            m_val = rec.parsed_metrics[m_name]
            if "eq" in bounds and m_val != bounds["eq"]:
                violations.append(f"metric {m_name}={m_val!r} != {bounds['eq']!r}")
            if isinstance(m_val, (int, float)):
                if "max" in bounds and m_val > bounds["max"]:
                    violations.append(f"metric {m_name}={m_val} > max {bounds['max']}")
                if "min" in bounds and m_val < bounds["min"]:
                    violations.append(f"metric {m_name}={m_val} < min {bounds['min']}")

        if violations:
            status = "FAIL"
        elif any_unknown:
            status = "UNKNOWN"
        else:
            status = "PASS"

        run_evals.append(
            RunEvaluation(
                vlen=rec.config.vlen,
                status=status,
                isa_compliant=rec.isa_compliant,
                value=val,
                hex_float=rec.hex_float,
                abs_error=abs_err,
                rel_error=rel_err,
                ulp_error=ulp_err,
                violations=violations,
                metrics=dict(rec.parsed_metrics),
            )
        )

    # Cross-VLEN portability statistics
    spread: float | None = None
    rel_spread: float | None = None
    max_cross_ulp: int | None = None
    unique_count = len({r.value for r in run_evals if r.value is not None})
    disagreement = unique_count > 1

    if len(finite_vals) >= 2:
        spread = max(finite_vals) - min(finite_vals)
        scale = max(abs(v) for v in finite_vals)
        rel_spread = spread / scale if scale > 0.0 else 0.0
        ulps = [
            ulp_distance(finite_vals[i], finite_vals[j], precision=spec.precision)
            for i in range(len(finite_vals))
            for j in range(i + 1, len(finite_vals))
        ]
        valid_ulps = [u for u in ulps if u is not None]
        if valid_ulps:
            max_cross_ulp = max(valid_ulps)
    elif len(finite_vals) == 1:
        spread = 0.0
        rel_spread = 0.0
        max_cross_ulp = 0

    global_violations: list[str] = []
    if (
        spec.max_cross_vlen_spread is not None
        and spread is not None
        and spread > spec.max_cross_vlen_spread
    ):
        global_violations.append(
            f"cross_vlen_spread={spread:.3e} exceeds limit {spec.max_cross_vlen_spread:.3e}"
        )
    if (
        spec.max_cross_vlen_ulp is not None
        and max_cross_ulp is not None
        and max_cross_ulp > spec.max_cross_vlen_ulp
    ):
        global_violations.append(
            f"cross_vlen_max_ulp={max_cross_ulp} exceeds limit {spec.max_cross_vlen_ulp}"
        )

    isa_all = all(r.isa_compliant for r in run_evals)
    acc_all = all(r.status == "PASS" for r in run_evals)

    if any(r.status == "FAIL" for r in run_evals) or global_violations:
        overall = "FAIL"
    elif any(r.status == "UNKNOWN" for r in run_evals):
        overall = "UNKNOWN"
    else:
        overall = "PASS"

    return PortabilityEvaluation(
        overall_status=overall,
        isa_compliance_all=isa_all,
        numerical_accuracy_all=acc_all,
        numerical_portability=overall,
        reference_value=ref_val,
        reference_source=ref_src,
        cross_vlen_spread=spread,
        cross_vlen_rel_spread=rel_spread,
        cross_vlen_max_ulp=max_cross_ulp,
        unique_values_count=unique_count,
        disagreement_observed=disagreement,
        runs=run_evals,
        global_violations=global_violations,
    )
