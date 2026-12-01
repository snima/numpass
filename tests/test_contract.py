"""Unit tests for NUMPASS contract evaluation engine."""

from numpass.backends.base import ExecutionConfig, ExecutionRecord
from numpass.contract import ContractSpec, evaluate_contract


def _rec(vlen: int, val: float, metrics: dict | None = None) -> ExecutionRecord:
    return ExecutionRecord(
        config=ExecutionConfig(vlen=vlen),
        backend_name="dummy",
        backend_version="0.0",
        command=["dummy"],
        returncode=0,
        stdout="",
        stderr="",
        wall_time_seconds=0.01,
        binary_sha256="a" * 64,
        isa_compliant=True,
        parsed_value=val,
        parsed_metrics=metrics or {"result": val},
    )


def test_contract_pass_all():
    spec = ContractSpec(
        vlens=[128, 256, 512],
        absolute_error=1e-4,
        relative_error=1e-4,
        reference_value=10.0,
        reference_type="inline",
    )
    recs = [_rec(128, 10.00001), _rec(256, 9.99999), _rec(512, 10.00002)]
    ev = evaluate_contract(recs, spec)
    assert ev.overall_status == "PASS"
    assert ev.ci_exit_code() == 0
    assert ev.disagreement_observed is True
    assert ev.isa_compliance_all is True


def test_contract_partial_fail():
    spec = ContractSpec(
        vlens=[128, 256, 512],
        absolute_error=1e-4,
        reference_value=10.0,
        reference_type="inline",
    )
    recs = [_rec(128, 10.00001), _rec(256, 10.005), _rec(512, 10.00002)]
    ev = evaluate_contract(recs, spec)
    assert ev.overall_status == "FAIL"
    assert ev.ci_exit_code() == 1
    assert ev.runs[0].status == "PASS"
    assert ev.runs[1].status == "FAIL"
    assert ev.runs[2].status == "PASS"


def test_contract_custom_metrics():
    spec = ContractSpec(
        vlens=[128, 256],
        metrics={"converged": {"eq": True}, "iterations": {"max": 300}},
    )
    recs = [
        _rec(128, 1e-6, {"result": 1e-6, "converged": True, "iterations": 250}),
        _rec(256, 1e-3, {"result": 1e-3, "converged": False, "iterations": 300}),
    ]
    ev = evaluate_contract(recs, spec)
    assert ev.overall_status == "FAIL"
    assert ev.runs[0].status == "PASS"
    assert ev.runs[1].status == "FAIL"


def test_contract_rejects_nan_and_inf():
    spec = ContractSpec(
        vlens=[128, 256, 512],
        finite_output=True,
        reference_value=0.0,
        absolute_error=1e-3,
    )
    recs = [_rec(128, 0.0), _rec(256, float("nan")), _rec(512, float("inf"))]
    ev = evaluate_contract(recs, spec)
    assert ev.overall_status == "FAIL"
    assert ev.runs[0].status == "PASS"
    assert ev.runs[1].status == "FAIL"
    assert ev.runs[2].status == "FAIL"
    assert any("Non-finite" in v for v in ev.runs[1].violations)
    assert any("Non-finite" in v for v in ev.runs[2].violations)


def test_contract_zero_reference_no_div_by_zero():
    spec = ContractSpec(
        vlens=[128, 256],
        reference_value=0.0,
        relative_error=1e-4,
    )
    recs = [_rec(128, 0.0), _rec(256, -0.0)]
    ev = evaluate_contract(recs, spec)
    assert ev.overall_status == "PASS"
    assert ev.runs[0].rel_error == 0.0
    assert ev.runs[1].rel_error == 0.0
