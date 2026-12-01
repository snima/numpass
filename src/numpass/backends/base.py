"""Base abstractions and ELF inspection utilities for NUMPASS execution backends."""

from __future__ import annotations

import hashlib
import struct
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


EM_RISCV = 243
ELF_MAGIC = b"\x7fELF"


class BackendError(RuntimeError):
    """Raised when execution or binary inspection fails (CI exit code 2)."""


@dataclass(frozen=True)
class BinaryMetadata:
    """Cryptographic and ELF identity of the tested binary."""

    path: str
    sha256: str
    size_bytes: int
    elf_class: str  # "ELF64" or "ELF32"
    elf_machine: int
    is_riscv: bool
    is_static: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "elf_class": self.elf_class,
            "elf_machine": self.elf_machine,
            "is_riscv": self.is_riscv,
            "is_static": self.is_static,
        }


@dataclass(frozen=True)
class ExecutionConfig:
    """Architectural configuration for a single RVV run."""

    vlen: int
    elen: int = 64
    isa: str = "rv64gcv"
    extra_cpu_flags: tuple[str, ...] = ()
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    timeout_seconds: float = 120.0

    def label(self) -> str:
        return f"VLEN={self.vlen}"


@dataclass
class ExecutionRecord:
    """Raw and parsed evidence from a single execution of a binary."""

    config: ExecutionConfig
    backend_name: str
    backend_version: str
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    wall_time_seconds: float  # NOTE: Emulator wall time, NEVER hardware latency
    binary_sha256: str
    isa_compliant: bool  # True iff clean architectural termination (no SIGILL/SIGSEGV/etc.)
    parsed_value: float | None = None
    parsed_metrics: dict[str, Any] = field(default_factory=dict)
    hex_float: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vlen": self.config.vlen,
            "elen": self.config.elen,
            "isa": self.config.isa,
            "backend": self.backend_name,
            "backend_version": self.backend_version,
            "command": self.command,
            "returncode": self.returncode,
            "isa_compliant": self.isa_compliant,
            "wall_time_seconds": round(self.wall_time_seconds, 6),
            "wall_time_note": "Emulator wall time; not representative of physical silicon latency.",
            "binary_sha256": self.binary_sha256,
            "parsed_value": self.parsed_value,
            "hex_float": self.hex_float,
            "parsed_metrics": self.parsed_metrics,
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


def inspect_elf_binary(binary_path: str | Path) -> BinaryMetadata:
    """Verify ELF header and compute SHA-256 of the binary."""
    path = Path(binary_path).resolve()
    if not path.exists():
        raise BackendError(f"Binary not found: {path}")
    if not path.is_file():
        raise BackendError(f"Not a regular file: {path}")

    raw = path.read_bytes()
    if len(raw) < 64 or raw[:4] != ELF_MAGIC:
        raise BackendError(f"File is not a valid ELF binary: {path}")

    ei_class = raw[4]
    ei_data = raw[5]
    if ei_class == 1:
        elf_class = "ELF32"
    elif ei_class == 2:
        elf_class = "ELF64"
    else:
        raise BackendError(f"Unknown ELF class ({ei_class}) in {path}")

    endian = "<" if ei_data == 1 else ">"
    e_machine = struct.unpack(f"{endian}H", raw[18:20])[0]

    # Check PT_INTERP (type 3) in program headers to detect static vs dynamic
    is_static = True
    if elf_class == "ELF64" and len(raw) >= 64:
        e_phoff = struct.unpack(f"{endian}Q", raw[32:40])[0]
        e_phentsize = struct.unpack(f"{endian}H", raw[54:56])[0]
        e_phnum = struct.unpack(f"{endian}H", raw[56:58])[0]
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            if off + 4 <= len(raw):
                p_type = struct.unpack(f"{endian}I", raw[off : off + 4])[0]
                if p_type == 3:  # PT_INTERP
                    is_static = False
                    break

    sha256 = hashlib.sha256(raw).hexdigest()
    return BinaryMetadata(
        path=str(path),
        sha256=sha256,
        size_bytes=len(raw),
        elf_class=elf_class,
        elf_machine=e_machine,
        is_riscv=(e_machine == EM_RISCV),
        is_static=is_static,
    )


class ExecutionBackend(ABC):
    """Abstract interface for executing RISC-V binaries."""

    name: str

    @abstractmethod
    def version(self) -> str:
        """Return version string of the underlying emulator or hardware runner."""

    @abstractmethod
    def run(self, binary: BinaryMetadata, config: ExecutionConfig) -> ExecutionRecord:
        """Execute a single RISC-V binary under the given RVV configuration."""
