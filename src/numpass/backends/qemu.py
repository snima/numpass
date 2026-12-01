"""QEMU user-mode execution backend for RISC-V Vector (RVV 1.0) binaries."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from numpass.backends.base import (
    BackendError,
    BinaryMetadata,
    ExecutionBackend,
    ExecutionConfig,
    ExecutionRecord,
)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def find_qemu_riscv64(explicit_path: str | None = None) -> Path:
    """Discover a usable qemu-riscv64 / qemu-riscv64-static executable."""
    candidates: list[Path] = []

    if explicit_path:
        candidates.append(Path(explicit_path))

    env_path = os.environ.get("NUMPASS_QEMU")
    if env_path:
        candidates.append(Path(env_path))

    for name in ("qemu-riscv64", "qemu-riscv64-static"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))

    # Project-local extracted binary (rootless setup)
    repo_root = Path(__file__).resolve().parents[3]
    candidates.append(repo_root / ".tools" / "root" / "usr" / "bin" / "qemu-riscv64-static")
    candidates.append(Path.cwd() / ".tools" / "root" / "usr" / "bin" / "qemu-riscv64-static")

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()

    raise BackendError(
        "Could not locate qemu-riscv64 or qemu-riscv64-static. "
        "Install qemu-user-static, add it to PATH, or set NUMPASS_QEMU=/path/to/qemu-riscv64-static."
    )


class QemuBackend(ExecutionBackend):
    """Runs RV64GCV ELF binaries under QEMU user-mode emulation with configurable VLEN."""

    name = "qemu-user"

    def __init__(self, qemu_path: str | None = None) -> None:
        self.qemu_bin = find_qemu_riscv64(qemu_path)
        self._version_cache: str | None = None

    def version(self) -> str:
        if self._version_cache is None:
            proc = subprocess.run(
                [str(self.qemu_bin), "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            first_line = (proc.stdout or proc.stderr).strip().splitlines()
            self._version_cache = first_line[0] if first_line else "unknown"
        return self._version_cache

    def _build_cpu_flag(self, config: ExecutionConfig) -> str:
        if not _is_power_of_two(config.vlen) or config.vlen < 64 or config.vlen > 65536:
            raise BackendError(
                f"Invalid VLEN={config.vlen}. RVV 1.0 requires VLEN to be a power of 2 in [64, 65536]."
            )
        if config.elen not in (32, 64):
            raise BackendError(f"Invalid ELEN={config.elen}. Must be 32 or 64.")

        parts = [
            "rv64",
            "v=true",
            f"vlen={config.vlen}",
            f"elen={config.elen}",
            "vext_spec=v1.0",
        ]
        parts.extend(config.extra_cpu_flags)
        return ",".join(parts)

    def run(self, binary: BinaryMetadata, config: ExecutionConfig) -> ExecutionRecord:
        if not binary.is_riscv:
            raise BackendError(
                f"Binary {binary.path} is not a RISC-V ELF (e_machine={binary.elf_machine})."
            )

        cpu_flag = self._build_cpu_flag(config)
        cmd = [
            str(self.qemu_bin),
            "-cpu",
            cpu_flag,
            binary.path,
            *config.args,
        ]

        env = os.environ.copy()
        env.update(config.env)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=config.timeout_seconds,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise BackendError(
                f"Execution timed out after {config.timeout_seconds}s for {config.label()}: {cmd}"
            ) from exc
        except OSError as exc:
            raise BackendError(f"Failed to invoke QEMU ({self.qemu_bin}): {exc}") from exc

        elapsed = time.perf_counter() - t0
        isa_compliant = proc.returncode == 0

        return ExecutionRecord(
            config=config,
            backend_name=self.name,
            backend_version=self.version(),
            command=cmd,
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            wall_time_seconds=elapsed,
            binary_sha256=binary.sha256,
            isa_compliant=isa_compliant,
        )
