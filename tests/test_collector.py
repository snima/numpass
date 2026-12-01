"""Unit tests for NUMPASS collector and IEEE-754 ULP utilities."""

import math
import struct
from numpass.backends.base import ExecutionConfig, ExecutionRecord
from numpass.collector import extract_result, float_bits_hex, ulp_distance


def _dummy_record(stdout: str, vlen: int = 128) -> ExecutionRecord:
    return ExecutionRecord(
        config=ExecutionConfig(vlen=vlen),
        backend_name="dummy",
        backend_version="0.0",
        command=["dummy"],
        returncode=0,
        stdout=stdout,
        stderr="",
        wall_time_seconds=0.01,
        binary_sha256="0" * 64,
        isa_compliant=True,
    )


def test_extract_json():
    rec = _dummy_record('{"result": 1.25, "hex_float": "0x1.4p+0", "iterations": 42}')
    extract_result(rec)
    assert rec.parsed_value == 1.25
    assert rec.hex_float == "0x1.4p+0"
    assert rec.parsed_metrics["iterations"] == 42


def test_extract_json_prefers_lossless_fp32_bits():
    # Decimal "1.0" would hide a 1-ULP difference; fp32_bits 0x3f800001 is 1.0 + 2^-23
    rec = _dummy_record('{"result": 1.0, "fp32_bits": "0x3f800001"}')
    extract_result(rec)
    assert ulp_distance(rec.parsed_value, 1.0, "fp32") == 1
    assert float_bits_hex(rec.parsed_value, "fp32") == "0x3f800001"


def test_extract_kv():
    rec = _dummy_record("result = 3.5\niterations = 10\n")
    extract_result(rec)
    assert rec.parsed_value == 3.5
    assert rec.parsed_metrics["iterations"] == 10


def test_extract_plain_float():
    rec = _dummy_record("  -42.75e-2  \n")
    extract_result(rec)
    assert abs(rec.parsed_value - (-0.4275)) < 1e-12


def test_ulp_distance_fp32_and_edge_cases():
    assert ulp_distance(1.0, 1.0, "fp32") == 0
    assert ulp_distance(1.0, 1.0 + 2**-23, "fp32") == 1
    assert ulp_distance(1.0, 1.0 - 2**-24, "fp32") == 1  # exponent boundary!
    assert ulp_distance(1.0, 1.0 + 3 * 2**-23, "fp32") == 3
    assert ulp_distance(0.0, -0.0, "fp32") == 0
    # Subnormal step: smallest positive FP32 subnormal is 2^-149
    min_sub = struct.unpack("<f", struct.pack("<I", 1))[0]
    assert ulp_distance(0.0, min_sub, "fp32") == 1
    assert ulp_distance(-min_sub, min_sub, "fp32") == 2
    # NaN, Inf, and FP32 overflow return None cleanly
    assert ulp_distance(float("nan"), 1.0, "fp32") is None
    assert ulp_distance(float("inf"), 1.0, "fp32") is None
    assert ulp_distance(float("-inf"), float("inf"), "fp32") is None
    assert ulp_distance(1e300, 1.0, "fp32") is None
    assert math.isfinite(1e300) and ulp_distance(1e300, 1e300, "fp64") == 0
