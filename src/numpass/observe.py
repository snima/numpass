"""Lightweight RVV Numerical Observatory: static RVV instruction classification and diagnosis."""

from __future__ import annotations

import re
import shutil
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from numpass.backends.base import BinaryMetadata


_INSN_LINE_RE = re.compile(r"^\s*[0-9a-f]+:\s+[0-9a-f]+\s+([a-z][a-z0-9._]*)\b(.*)$")


@dataclass
class RVVObservation:
    """Static RVV instruction profile and causal hypotheses for a RISC-V ELF binary."""

    available: bool
    disassembler: str
    total_rvv_instructions: int = 0
    instruction_counts: dict[str, int] = field(default_factory=dict)
    categories: dict[str, list[str]] = field(default_factory=dict)
    category_counts: dict[str, int] = field(default_factory=dict)
    vla_detected: bool = False
    hypotheses: list[str] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "disassembler": self.disassembler,
            "total_rvv_instructions": self.total_rvv_instructions,
            "vla_detected": self.vla_detected,
            "category_counts": self.category_counts,
            "instruction_counts": self.instruction_counts,
            "hypotheses": self.hypotheses,
            "note": self.note,
        }


def _classify_rvv_mnemonic(mnem: str) -> str | None:
    """Classify an RVV mnemonic into numerical / memory categories, or None if non-RVV."""
    if mnem in ("vsetvli", "vsetvl", "vsetivli"):
        return "vla_config"
    if mnem.startswith(("vfredosum", "vfwredosum")):
        return "fp_reduction_ordered"
    if mnem.startswith(("vfredusum", "vfwredusum")):
        return "fp_reduction_unordered"
    if mnem.startswith(("vfredmax", "vfredmin", "vfmax", "vfmin")):
        return "fp_minmax"
    if mnem.startswith(("vfwadd", "vfwsub", "vfwmacc", "vfwnmacc", "vfwmsac", "vfwnmsac", "vfwmul")):
        return "fp_widening"
    if mnem.startswith(
        ("vfadd", "vfsub", "vfmacc", "vfnmacc", "vfmsac", "vfnmsac", "vfmadd", "vfnmadd", "vfmsub", "vfnmsub")
    ):
        return "fp_accum_lane"
    if mnem.startswith(("vfmul", "vfdiv", "vfsqrt", "vfrdiv", "vfcvt", "vfmv")):
        return "fp_other"
    if mnem.startswith(("vluxei", "vloxei", "vsuxei", "vsoxei")):
        return "mem_indexed"
    if mnem.startswith(("vlse", "vsse")):
        return "mem_strided"
    if mnem.startswith(("vle", "vse")):
        return "mem_unit_stride"
    if mnem.startswith("v"):
        # Catch other RVV instructions (vadd, vslide, vrgather, vmerge, etc.)
        if re.match(r"^v[a-z0-9]+\.[a-z]+$", mnem):
            return "rvv_other"
    return None


def _run_objdump(binary_path: Path) -> tuple[str | None, str]:
    """Disassemble a RISC-V binary using native objdump or Docker toolchain."""
    for tool in ("riscv64-linux-gnu-objdump", "riscv64-unknown-elf-objdump", "llvm-objdump"):
        found = shutil.which(tool)
        if found:
            proc = subprocess.run(
                [found, "-d", str(binary_path)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout, tool

    # Fallback: use Docker numpass-rvv-toolchain if present
    docker = shutil.which("docker")
    if docker:
        parent = binary_path.parent.resolve()
        name = binary_path.name
        proc = subprocess.run(
            [
                docker,
                "run",
                "--rm",
                "-v",
                f"{parent}:/mnt:ro",
                "numpass-rvv-toolchain",
                "riscv64-linux-gnu-objdump",
                "-d",
                f"/mnt/{name}",
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout, "docker:numpass-rvv-toolchain/riscv64-linux-gnu-objdump"

    return None, "unavailable"


def observe_binary(binary: BinaryMetadata) -> RVVObservation:
    """Inspect a RISC-V ELF binary statically for RVV numerical and memory patterns."""
    disasm, tool = _run_objdump(Path(binary.path))
    if disasm is None:
        return RVVObservation(
            available=False,
            disassembler=tool,
            note="No riscv64 objdump found locally or via numpass-rvv-toolchain Docker image.",
        )

    mnem_counts: Counter[str] = Counter()
    cat_counts: Counter[str] = Counter()
    cat_mnems: dict[str, set[str]] = {}

    for line in disasm.splitlines():
        m = _INSN_LINE_RE.match(line)
        if not m:
            continue
        mnem = m.group(1)
        cat = _classify_rvv_mnemonic(mnem)
        if cat is not None:
            mnem_counts[mnem] += 1
            cat_counts[cat] += 1
            cat_mnems.setdefault(cat, set()).add(mnem)

    total_rvv = sum(mnem_counts.values())
    vla_detected = ("vsetvli" in mnem_counts) or ("vsetvl" in mnem_counts)

    hypotheses: list[str] = []
    if vla_detected:
        hypotheses.append(
            "VLA strip-mining detected (vsetvli/vsetvl): active vector length vl adapts dynamically to hardware VLEN."
        )
    if cat_counts["fp_accum_lane"] > 0:
        insns = ", ".join(sorted(cat_mnems.get("fp_accum_lane", set())))
        hypotheses.append(
            f"Lane-parallel FP accumulation present ({insns}): partial sums are grouped into VLMAX = (VLEN * LMUL) / SEW lanes, making floating-point associativity VLEN-dependent."
        )
    if cat_counts["fp_reduction_ordered"] > 0 and cat_counts["fp_accum_lane"] > 0:
        hypotheses.append(
            "Ordered reduction (vfredosum) is preceded by lane-parallel accumulation: vfredosum guarantees deterministic reduction of the final vector register, NOT VLEN-independence of the preceding strip-mined partial sums."
        )
    if cat_counts["fp_reduction_unordered"] > 0:
        hypotheses.append(
            "Unordered FP reduction (vfredusum/vfwredusum) present: RVV 1.0 permits implementation-defined reduction tree order across microarchitectures and VLENs."
        )
    if cat_counts["fp_widening"] > 0:
        insns = ", ".join(sorted(cat_mnems.get("fp_widening", set())))
        hypotheses.append(
            f"Widening FP accumulation present ({insns}): wider accumulator precision mitigates rounding drift across VLENs (at higher vector register pressure)."
        )
    if cat_counts["mem_indexed"] > 0 or cat_counts["mem_strided"] > 0:
        hypotheses.append(
            f"Non-unit-stride vector memory access detected (strided={cat_counts['mem_strided']}, indexed={cat_counts['mem_indexed']}): architectural traffic and cache locality diverge from contiguous unit-stride access."
        )

    return RVVObservation(
        available=True,
        disassembler=tool,
        total_rvv_instructions=total_rvv,
        instruction_counts=dict(mnem_counts.most_common()),
        categories={k: sorted(v) for k, v in sorted(cat_mnems.items())},
        category_counts=dict(cat_counts),
        vla_detected=vla_detected,
        hypotheses=hypotheses,
        note="Static disassembly analysis identifies candidate numerical mechanisms; dynamic execution across VLENs provides causal confirmation.",
    )
