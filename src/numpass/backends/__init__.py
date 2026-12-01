"""Execution backends for running RISC-V binaries under configurable RVV parameters."""

from numpass.backends.base import (
    BinaryMetadata,
    ExecutionConfig,
    ExecutionRecord,
    ExecutionBackend,
    inspect_elf_binary,
)
from numpass.backends.qemu import QemuBackend

__all__ = [
    "BinaryMetadata",
    "ExecutionConfig",
    "ExecutionRecord",
    "ExecutionBackend",
    "QemuBackend",
    "inspect_elf_binary",
]
