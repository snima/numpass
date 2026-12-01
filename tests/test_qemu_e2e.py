"""End-to-end tests running real RV64GCV ELF binaries under QEMU via NUMPASS CLI."""

from pathlib import Path
import pytest

from numpass.cli import main

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "kernels" / "bin"
CONTRACTS_DIR = ROOT / "contracts"


@pytest.mark.skipif(not (BIN_DIR / "dot").exists(), reason="RV64GCV binaries not compiled")
def test_e2e_dot_contract_fail_then_widen_pass(tmp_path):
    json_fail = tmp_path / "dot_fail.json"
    rc_fail = main([
        "verify",
        str(BIN_DIR / "dot"),
        "--contract",
        str(CONTRACTS_DIR / "dot_fp32.yaml"),
        "--json",
        str(json_fail),
        "--quiet",
    ])
    assert rc_fail == 1
    assert json_fail.exists()

    json_pass = tmp_path / "dot_pass.json"
    rc_pass = main([
        "verify",
        str(BIN_DIR / "dot"),
        "--contract",
        str(CONTRACTS_DIR / "dot_fp32.yaml"),
        "--args",
        "widen 4096 100 7",
        "--json",
        str(json_pass),
        "--quiet",
    ])
    assert rc_pass == 0
    assert json_pass.exists()


@pytest.mark.skipif(not (BIN_DIR / "cg_rvv").exists(), reason="RV64GCV binaries not compiled")
def test_e2e_cg_contract_fail_then_widen_pass(tmp_path):
    rc_fail = main([
        "verify",
        str(BIN_DIR / "cg_rvv"),
        "--contract",
        str(CONTRACTS_DIR / "cg_2d_pde.yaml"),
        "--quiet",
    ])
    assert rc_fail == 1

    rc_pass = main([
        "verify",
        str(BIN_DIR / "cg_rvv"),
        "--contract",
        str(CONTRACTS_DIR / "cg_2d_pde.yaml"),
        "--args",
        "widen_dot 64 64 1e-6 1500 1000",
        "--quiet",
    ])
    assert rc_pass == 0


def test_e2e_missing_binary_returns_exit_2():
    rc = main(["compare", "/nonexistent/binary", "--quiet"])
    assert rc == 2


@pytest.mark.skipif(
    not ((BIN_DIR / "cg_stencil_buggy").exists() and (BIN_DIR / "cg_rvv").exists()),
    reason="Stencil case study binaries not compiled",
)
def test_e2e_stencil_overlap_bug_regression_and_divergence(tmp_path):
    """Regression test: NUMPASS divergence catches the stencil-overlap bug at iter 1 spmv_Ap_checksum."""
    import json

    buggy_json = tmp_path / "div_buggy.json"
    rc_buggy = main([
        "divergence",
        str(BIN_DIR / "cg_stencil_buggy"),
        "--vlen",
        "128,256,512,1024",
        "--args",
        "widen_dot 64 64 1e-6 1500 1000",
        "--json",
        str(buggy_json),
        "--quiet",
    ])
    assert rc_buggy == 1
    data_b = json.loads(buggy_json.read_text(encoding="utf-8"))
    assert data_b["divergence"]["divergence_found"] is True
    assert data_b["divergence"]["first_divergence"]["stage"] == "spmv_Ap_checksum"
    assert data_b["divergence"]["first_divergence"]["iteration"] == 1

    fixed_json = tmp_path / "div_fixed.json"
    rc_fixed = main([
        "divergence",
        str(BIN_DIR / "cg_rvv"),
        "--vlen",
        "128,256,512,1024",
        "--args",
        "widen_dot 64 64 1e-6 1500 1000",
        "--json",
        str(fixed_json),
        "--quiet",
    ])
    assert rc_fixed == 0
    data_f = json.loads(fixed_json.read_text(encoding="utf-8"))
    assert data_f["divergence"]["divergence_found"] is False
    assert data_f["divergence"]["total_checkpoints_aligned"] == 145
