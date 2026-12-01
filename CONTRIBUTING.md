# Contributing to numpass

Contributions are welcome, especially new execution backends, real RVV 1.0 hardware reports, and benchmark kernels.

## Development setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

You also need `qemu-riscv64` or `qemu-riscv64-static` in `PATH`, or pointed to via `NUMPASS_QEMU`:

```bash
export NUMPASS_QEMU=/path/to/qemu-riscv64-static
pytest -v
```

## Areas where help is most useful

1. **Backends (`src/numpass/backends/`):** Adding a Spike (`riscv-isa-sim`) backend or an SSH runner for physical RVV 1.0 boards (SpacemiT K1, Kendryte K230, etc.). Implement the `ExecutionBackend` interface in `src/numpass/backends/base.py`.
2. **Benchmarks and contracts (`benchmarks/`, `contracts/`):** Small, self-contained C kernels (intrinsics or compiler auto-vectorized) that exhibit interesting cross-VLEN numerical behavior.
3. **Tests (`tests/`):** Unit tests for contract rules, collector parsing, and divergence alignment, plus regression tests for real VLA numerical bugs.

## Pull request guidelines

- Keep changes focused and include tests for new behavior.
- Never report QEMU wall-clock time as hardware performance.
- State exact toolchain versions (`gcc`, `qemu-riscv64`, `VLEN` list) when adding empirical results.
