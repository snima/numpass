"""Command-line interface for NUMPASS."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path

from rich.console import Console

from numpass import __version__
from numpass.backends.base import BackendError, ExecutionConfig, inspect_elf_binary
from numpass.backends.qemu import QemuBackend
from numpass.collector import CollectorError, extract_result
from numpass.contract import ContractError, ContractSpec, evaluate_contract
from numpass.divergence import analyze_divergence, render_divergence_report
from numpass.observe import observe_binary
from numpass.report import (
    build_report_payload,
    render_terminal_report,
    write_html_report,
    write_json_report,
)


def _parse_vlen_list(raw: str) -> list[int]:
    try:
        vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid VLEN list: {raw!r}") from exc
    if not vals:
        raise argparse.ArgumentTypeError("VLEN list must not be empty.")
    return vals


def _run_compare(args: argparse.Namespace) -> int:
    console = Console()
    binary = inspect_elf_binary(args.binary)
    backend = QemuBackend(qemu_path=args.qemu)

    vlens = _parse_vlen_list(args.vlen)
    bin_args = tuple(shlex.split(args.args)) if args.args else ()

    spec = ContractSpec(
        name="compare",
        vlens=vlens,
        elen=args.elen,
        precision=args.precision,
        args=list(bin_args),
        metric_key=args.metric_key,
        absolute_error=args.abs_tol,
        relative_error=args.rel_tol,
        max_cross_vlen_spread=args.max_spread,
        max_cross_vlen_ulp=args.max_ulp,
        finite_output=True,
        reference_value=args.ref,
        reference_type="cli-reference" if args.ref is not None else "none",
    )

    records = []
    for vlen in vlens:
        cfg = ExecutionConfig(
            vlen=vlen,
            elen=args.elen,
            args=bin_args,
            timeout_seconds=args.timeout,
        )
        rec = backend.run(binary, cfg)
        if rec.isa_compliant:
            extract_result(rec, mode=args.parse_mode, metric_key=args.metric_key, regex_pattern=args.regex)
        records.append(rec)

    evaluation = evaluate_contract(records, spec)
    obs = observe_binary(binary) if args.observe else None

    payload = build_report_payload(
        binary=binary,
        spec=spec,
        records=records,
        evaluation=evaluation,
        observation=obs,
    )

    if not args.quiet:
        render_terminal_report(payload, console=console)
    if args.json:
        write_json_report(payload, args.json)
    if args.html:
        write_html_report(payload, args.html)

    return evaluation.ci_exit_code()


def _run_verify(args: argparse.Namespace) -> int:
    console = Console()
    binary = inspect_elf_binary(args.binary)
    spec = ContractSpec.from_yaml(args.contract)
    backend = QemuBackend(qemu_path=args.qemu)

    bin_args = tuple(shlex.split(args.args)) if args.args else tuple(spec.args)

    records = []
    for vlen in spec.vlens:
        cfg = ExecutionConfig(
            vlen=vlen,
            elen=spec.elen,
            isa=spec.isa,
            args=bin_args,
            timeout_seconds=args.timeout,
        )
        rec = backend.run(binary, cfg)
        if rec.isa_compliant:
            extract_result(rec, mode=args.parse_mode, metric_key=spec.metric_key, regex_pattern=args.regex)
        records.append(rec)

    evaluation = evaluate_contract(records, spec, override_reference=args.ref)
    obs = observe_binary(binary) if args.observe else None

    payload = build_report_payload(
        binary=binary,
        spec=spec,
        records=records,
        evaluation=evaluation,
        observation=obs,
    )

    if not args.quiet:
        render_terminal_report(payload, console=console)
    if args.json:
        write_json_report(payload, args.json)
    if args.html:
        write_html_report(payload, args.html)

    return evaluation.ci_exit_code()


def _run_observe(args: argparse.Namespace) -> int:
    console = Console()
    binary = inspect_elf_binary(args.binary)
    obs = observe_binary(binary)

    out = {
        "tool": "NUMPASS",
        "version": __version__,
        "binary": binary.to_dict(),
        "observation": obs.to_dict(),
    }

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")

    if not args.quiet:
        console.print(f"[bold cyan]NUMPASS Observe[/bold cyan] — {Path(binary.path).name}")
        console.print(f"SHA-256: {binary.sha256}")
        if not obs.available:
            console.print(f"[yellow]Unavailable:[/yellow] {obs.note}")
            return 2
        console.print(f"Disassembler: {obs.disassembler}")
        console.print(f"VLA detected: {obs.vla_detected} | Total RVV instructions: {obs.total_rvv_instructions}")
        console.print(f"Categories: {obs.category_counts}")
        for h in obs.hypotheses:
            console.print(f"  • {h}")
    return 0


def _run_divergence(args: argparse.Namespace) -> int:
    console = Console()
    binary = inspect_elf_binary(args.binary)
    backend = QemuBackend(qemu_path=args.qemu)
    vlens = _parse_vlen_list(args.vlen)
    bin_args = tuple(shlex.split(args.args)) if args.args else ()

    records = []
    for vlen in vlens:
        cfg = ExecutionConfig(
            vlen=vlen,
            elen=args.elen,
            args=bin_args,
            env={"NUMPASS_TRACE": "1", "NUMAPORT_TRACE": "1"},
            timeout_seconds=args.timeout,
        )
        rec = backend.run(binary, cfg)
        if not rec.isa_compliant:
            raise BackendError(f"Execution failed at VLEN={vlen} (rc={rec.returncode}): {rec.stderr.strip()}")
        records.append(rec)

    report = analyze_divergence(records)
    if args.json:
        out = {
            "tool": "NUMPASS",
            "version": __version__,
            "binary": binary.to_dict(),
            "divergence": report.to_dict(),
        }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(out, indent=2), encoding="utf-8")

    if not args.quiet:
        render_divergence_report(binary, report, console=console)

    return 1 if report.divergence_found else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="numpass",
        description="NUMPASS: Numerical Portability Testing & Observability for RISC-V Vector Software",
    )
    p.add_argument("--version", action="version", version=f"numpass {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # compare
    c = sub.add_parser("compare", help="Run the same RVV binary across multiple VLENs and compare numerical outputs.")
    c.add_argument("binary", help="Path to RV64GCV ELF binary.")
    c.add_argument("--vlen", default="128,256,512,1024", help="Comma-separated VLEN values (default: 128,256,512,1024).")
    c.add_argument("--elen", type=int, default=64, help="RVV ELEN (32 or 64, default: 64).")
    c.add_argument("--precision", choices=["fp32", "fp64"], default="fp32", help="Precision for ULP comparison.")
    c.add_argument("--args", default="", help="Arguments forwarded to the RISC-V binary.")
    c.add_argument("--ref", type=float, default=None, help="Independent high-precision reference value.")
    c.add_argument("--abs-tol", type=float, default=None, help="Maximum allowed absolute error vs reference.")
    c.add_argument("--rel-tol", type=float, default=None, help="Maximum allowed relative error vs reference.")
    c.add_argument("--max-spread", type=float, default=None, help="Maximum allowed spread across VLENs.")
    c.add_argument("--max-ulp", type=int, default=None, help="Maximum allowed ULP spread across VLENs.")
    c.add_argument("--metric-key", default="result", help="Primary metric key to extract (default: result).")
    c.add_argument("--parse-mode", choices=["auto", "json", "regex"], default="auto")
    c.add_argument("--regex", default=None, help="Regex pattern when --parse-mode=regex.")
    c.add_argument("--qemu", default=None, help="Explicit path to qemu-riscv64 / qemu-riscv64-static.")
    c.add_argument("--timeout", type=float, default=120.0, help="Per-run timeout in seconds.")
    c.add_argument("--observe", action="store_true", help="Include static RVV instruction observatory profile.")
    c.add_argument("--json", default=None, help="Write JSON report to path.")
    c.add_argument("--html", default=None, help="Write HTML report to path.")
    c.add_argument("--quiet", action="store_true", help="Suppress terminal report.")
    c.set_defaults(func=_run_compare)

    # verify
    v = sub.add_parser("verify", help="Verify an RVV binary against a declarative YAML numerical contract.")
    v.add_argument("binary", help="Path to RV64GCV ELF binary.")
    v.add_argument("--contract", required=True, help="Path to YAML contract file.")
    v.add_argument("--args", default="", help="Override arguments forwarded to the RISC-V binary.")
    v.add_argument("--ref", type=float, default=None, help="Override numerical reference value.")
    v.add_argument("--parse-mode", choices=["auto", "json", "regex"], default="auto")
    v.add_argument("--regex", default=None, help="Regex pattern when --parse-mode=regex.")
    v.add_argument("--qemu", default=None, help="Explicit path to qemu-riscv64 / qemu-riscv64-static.")
    v.add_argument("--timeout", type=float, default=120.0, help="Per-run timeout in seconds.")
    v.add_argument("--observe", action="store_true", help="Include static RVV instruction observatory profile.")
    v.add_argument("--json", default=None, help="Write JSON report to path.")
    v.add_argument("--html", default=None, help="Write HTML report to path.")
    v.add_argument("--quiet", action="store_true", help="Suppress terminal report.")
    v.set_defaults(func=_run_verify)

    # observe
    o = sub.add_parser("observe", help="Inspect static RVV floating-point and memory instructions in an ELF binary.")
    o.add_argument("binary", help="Path to RV64GCV ELF binary.")
    o.add_argument("--json", default=None, help="Write observation JSON to path.")
    o.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    o.set_defaults(func=_run_observe)

    # divergence
    d = sub.add_parser(
        "divergence",
        help="Pinpoint the First Numerical Divergence across VLENs via aligned execution checkpoints.",
    )
    d.add_argument("binary", help="Path to RV64GCV ELF binary.")
    d.add_argument("--vlen", default="128,256,512,1024", help="Comma-separated VLEN values.")
    d.add_argument("--elen", type=int, default=64, help="RVV ELEN (32 or 64, default: 64).")
    d.add_argument("--args", default="", help="Arguments forwarded to the RISC-V binary.")
    d.add_argument("--qemu", default=None, help="Explicit path to qemu-riscv64 / qemu-riscv64-static.")
    d.add_argument("--timeout", type=float, default=120.0, help="Per-run timeout in seconds.")
    d.add_argument("--json", default=None, help="Write divergence report JSON to path.")
    d.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    d.set_defaults(func=_run_divergence)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (BackendError, CollectorError, ContractError) as exc:
        Console(stderr=True).print(f"[bold red]NUMPASS ERROR (exit 2):[/bold red] {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
