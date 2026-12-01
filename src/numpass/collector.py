"""Result collector and IEEE-754 ULP comparison utilities for NUMPASS."""

from __future__ import annotations

import json
import math
import re
import struct
from typing import Any

from numpass.backends.base import ExecutionRecord

_FLOAT_RE = re.compile(
    r"[-+]?(?:(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?|inf|infinity|nan)",
    re.IGNORECASE,
)
_KV_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.\-]*)\s*[:=]\s*(.+?)\s*$")


class CollectorError(ValueError):
    """Raised when a numerical result cannot be extracted from execution output."""


def _parse_scalar(text: str) -> Any:
    s = text.strip()
    low = s.lower()
    if low in ("true", "false"):
        return low == "true"
    if low.startswith("0x") and "p" in low:
        try:
            return float.fromhex(s)
        except ValueError:
            pass
    try:
        if re.fullmatch(r"[-+]?\d+", s):
            return int(s)
        return float(s)
    except ValueError:
        return s


def _decode_exact_float(data: dict[str, Any]) -> float | None:
    """Decode lossless IEEE-754 value when exact bit pattern or hex float is provided."""
    fp32_bits = data.get("fp32_bits")
    if isinstance(fp32_bits, str) and fp32_bits.lower().startswith("0x"):
        try:
            u32 = int(fp32_bits, 16)
            if 0 <= u32 <= 0xFFFFFFFF:
                return struct.unpack("<f", struct.pack("<I", u32))[0]
        except ValueError:
            pass
    fp64_bits = data.get("fp64_bits")
    if isinstance(fp64_bits, str) and fp64_bits.lower().startswith("0x"):
        try:
            u64 = int(fp64_bits, 16)
            if 0 <= u64 <= 0xFFFFFFFFFFFFFFFF:
                return struct.unpack("<d", struct.pack("<Q", u64))[0]
        except ValueError:
            pass
    hex_f = data.get("hex_float")
    if isinstance(hex_f, str) and "p" in hex_f.lower():
        try:
            return float.fromhex(hex_f)
        except ValueError:
            pass
    return None


def extract_result(
    record: ExecutionRecord,
    *,
    mode: str = "auto",
    metric_key: str = "result",
    regex_pattern: str | None = None,
) -> ExecutionRecord:
    """Populate parsed_value, hex_float, and parsed_metrics on an ExecutionRecord."""
    text = record.stdout.strip()
    if not text:
        raise CollectorError(
            f"Empty stdout from {record.config.label()} (returncode={record.returncode}, stderr={record.stderr.strip()!r})"
        )

    if mode == "regex":
        if not regex_pattern:
            raise CollectorError("regex mode requires a regex_pattern.")
        m = re.search(regex_pattern, text)
        if not m:
            raise CollectorError(f"Regex {regex_pattern!r} did not match stdout: {text!r}")
        raw_val = m.group(1) if m.groups() else m.group(0)
        val = float(_parse_scalar(raw_val))
        record.parsed_value = val
        record.parsed_metrics = {metric_key: val}
        return record

    # Try JSON first (in auto or json mode)
    if mode in ("auto", "json"):
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                record.parsed_metrics = data
                if "hex_float" in data and isinstance(data["hex_float"], str):
                    record.hex_float = data["hex_float"]
                # Prefer lossless bit-pattern decoding when metric_key is the primary "result"
                if metric_key == "result":
                    exact = _decode_exact_float(data)
                    if exact is not None:
                        record.parsed_value = exact
                        return record
                if metric_key in data and isinstance(data[metric_key], (int, float)):
                    record.parsed_value = float(data[metric_key])
                elif "result" in data and isinstance(data["result"], (int, float)):
                    record.parsed_value = float(data["result"])
                elif "value" in data and isinstance(data["value"], (int, float)):
                    record.parsed_value = float(data["value"])
                if record.parsed_value is not None:
                    return record
                # If JSON dict has no scalar primary result, allow metric-only contracts
                if mode == "json":
                    return record
            elif isinstance(data, (int, float)):
                record.parsed_value = float(data)
                record.parsed_metrics = {metric_key: float(data)}
                return record
        except json.JSONDecodeError:
            if mode == "json":
                raise CollectorError(f"Failed to parse JSON stdout: {text!r}")

    # Try key=value or key: value lines
    metrics: dict[str, Any] = {}
    for line in text.splitlines():
        m = _KV_RE.match(line)
        if m:
            k, v = m.group(1), _parse_scalar(m.group(2))
            metrics[k] = v

    if metrics:
        record.parsed_metrics = metrics
        if "hex_float" in metrics and isinstance(metrics["hex_float"], str):
            record.hex_float = metrics["hex_float"]
        for cand in (metric_key, "result", "value", "sum", "dot", "norm", "residual"):
            if cand in metrics and isinstance(metrics[cand], (int, float)):
                record.parsed_value = float(metrics[cand])
                return record

    # Fallback: extract first floating-point number from stdout
    floats = _FLOAT_RE.findall(text)
    if floats:
        val = float(floats[0])
        record.parsed_value = val
        record.parsed_metrics.setdefault(metric_key, val)
        return record

    raise CollectorError(f"Could not extract any numerical result from stdout: {text!r}")


def _float32_to_ordered_int(x: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    if bits & 0x80000000:
        return 0x80000000 - (bits & 0x7FFFFFFF)
    return bits + 0x80000000


def _float64_to_ordered_int(x: float) -> int:
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    if bits & 0x8000000000000000:
        return 0x8000000000000000 - (bits & 0x7FFFFFFFFFFFFFFF)
    return bits + 0x8000000000000000


def ulp_distance(a: float, b: float, precision: str = "fp32") -> int | None:
    """Exact ULP distance between two finite floats in IEEE-754 fp32 or fp64."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    try:
        if precision == "fp32":
            return abs(_float32_to_ordered_int(a) - _float32_to_ordered_int(b))
        if precision == "fp64":
            return abs(_float64_to_ordered_int(a) - _float64_to_ordered_int(b))
    except OverflowError:
        return None
    raise ValueError(f"Unsupported precision for ULP distance: {precision!r}")


def float_bits_hex(x: float, precision: str = "fp32") -> str:
    """Return canonical IEEE-754 hex bit pattern (e.g. '0x3f800000' for FP32 1.0)."""
    try:
        if precision == "fp32":
            bits = struct.unpack("<I", struct.pack("<f", x))[0]
            return f"0x{bits:08x}"
        if precision == "fp64":
            bits = struct.unpack("<Q", struct.pack("<d", x))[0]
            return f"0x{bits:016x}"
    except OverflowError:
        return "overflow"
    raise ValueError(f"Unsupported precision: {precision!r}")
