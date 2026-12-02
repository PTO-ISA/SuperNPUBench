# PTO-C CPU-SIM Validation & Migration Guide

This document describes the PTO-C CPU-SIM validation harness under [`tools/ptoc_cpu_sim/`](../tools/ptoc_cpu_sim/), which runs `benchmark/one-level-arch` operators and end-to-end solution workloads on a standard Linux host C++20/23 compiler via the Linx PTO-C CPU simulator (`PTO_CPU_SIM_TARGET_LINX` in `pto-isa`), without modifying in-tree benchmark kernels.

---

## 1. Directory & Component Overview

| Path | Responsibility |
| --- | --- |
| `tools/ptoc_cpu_sim/run_ptoc_cpu_sim.py` | End-to-end 612-case manifest runner supporting `cpu` (PTO-C CPU-SIM) and/or `upstream` (`clang` + `gfrun`) routes |
| `tools/ptoc_cpu_sim/test_ptoc_cpu_sim.py` | Unit tests covering manifest integrity, `host_adapter.py` source rewrites, `results.py` status logic, CLI validation, and `benchmark_adapter.cpp` |
| `tools/ptoc_cpu_sim/cases.json` | Canonical 612-configuration manifest across all 42 active `kernel/` and `solution/` test suites, PE counts, and numerical tolerances |
| `tools/ptoc_cpu_sim/host_adapter.py` | Deterministic source adapter migrating legacy device-only idioms to `<pto/pto-inst.hpp>` in a scratch copy and emitting `host-adapter.patch` |
| `tools/ptoc_cpu_sim/bridge/benchmark_ptoc.hpp` | Host C++20/23 bridge helpers (`bench_ptoc::*`) built strictly on `<pto/pto-inst.hpp>` |
| `tools/ptoc_cpu_sim/bridge/common/*.hpp` | Compatibility forwarding headers (`<common/pto_tileop.hpp>`, `<common/pto_tile.hpp>`, `<common/global_iterator.hpp>`) for unmodified test common headers |
| `tools/ptoc_cpu_sim/bridge/pto/pto_instr.hpp` | Compatibility forwarding header for `<pto/pto_instr.hpp>` |
| `tools/ptoc_cpu_sim/bridge/multi_thread_res_check.h` | Host `std::atomic`-backed multi-PE `RES_CHECK` synchronization barrier |
| `tools/ptoc_cpu_sim/cxx.py` | Host compiler wrapper invoking `LINX_HOST_CXX` and renaming `main` to `supernpubench_main` via `objcopy --redefine-sym` |
| `tools/ptoc_cpu_sim/launcher.cpp` | Multi-PE host entry registering simulated GM memory regions (`0x0` and `0x4000800000`) and launching `supernpubench_main()` across `PES` threads via `pto::linx_cpu::runCore` |
| `tools/ptoc_cpu_sim/benchmark_oracles.py` | Input generators, embedded-symbol assembly builders, and NumPy/PyTorch golden checkers |
| `tools/ptoc_cpu_sim/results.py` | Single-route and paired A/B status classification (`NUMERIC_PASS`, `RUN_OK_UNCHECKED`, `BUILD_FAIL`, `NUMERIC_FAIL`, etc.) |
| `tools/ptoc_cpu_sim/benchmark_adapter.cpp` | Standalone C++ unit test executable exercising `bench_ptoc` helpers |

---

## 2. Non-Intrusive Source Migration & Host Bridge

In-tree `benchmark/one-level-arch` sources remain untouched. When `run_ptoc_cpu_sim.py` runs with `--routes cpu`, `host_adapter.prepare()` copies `benchmark/one-level-arch` into `<output-dir>/host/SuperNPUBench/benchmark/one-level-arch` and writes a complete unified diff to `<output-dir>/host/SuperNPUBench/benchmark/host-adapter.patch`:

1. **Unified PTO Entry Header**: Rewrites `#include <common/pto_tileop.hpp>` to `#include <pto/pto-inst.hpp>` (`-D__CPU_SIM -DPTO_CPU_SIM_TARGET_LINX`).
2. **Tile Partitioning & Assembly**: Migrates `TPARTVIEW` / `TileArray` / `TASSEMBLY` patterns to `pto::TileReader`, `pto::TileWriter`, `bench_ptoc::slot`, and `bench_ptoc::prefix`.
3. **Predicate Comparisons & Selections**: Bridges value-mask `TCMP` / `TCMPS` / `TSEL` / `TSELS` calls onto `pto::PredicateTile` via `bench_ptoc::compare`, `bench_ptoc::select`, and `bench_ptoc::select_scalar`.
4. **Writable Bit Reinterpretation**: Rewrites mutating `reinterpret_tile<U>(tile)` aliases to `bench_ptoc::bits_copy<U>(tile)` followed by `pto::TMOV` writeback.
5. **Indexed Memory & Atomic CAS**: Adapts row-coalesced `MGATHER` (`bench_ptoc::gatherRows`), `uint16_t`-offset `MSCATTER` (`bench_ptoc::scatterNarrow`), and `FP32` bitwise `MGATHER_CAS` (`bench_ptoc::casBits`).
6. **Scalar Storage Bits & Type Traits**: Rewrites `__*_STORAGE(x)` macros to `bench_ptoc::storageBits(x)` (`std::bit_cast`-backed for builtin `__bf16`/`_Float16`) and qualifies `pto::linx_cpu::type_traits` / `pto::linx_cpu::tile_type_traits`.
7. **Multi-PE Synchronization & Finishers**: Maps `__builtin_linx_sync_core()` to `pto::linx_cpu::syncCore()` and checks MMIO finisher writes via `bench_ptoc::writeFinisher`.

---

## 3. Prerequisites

- **Host C++ Compiler**: GCC 14+ or Clang supporting C++20/C++23, `_Float16`, and `__bf16` (e.g., `g++-15`), plus binutils `objcopy`.
- **Python 3.10+**: `numpy`, `ml_dtypes`, and `torch` (CPU) for golden input generation and numerical verification.
- **`pto-isa` Checkout**: A `pto-isa` tree containing `include/pto/cpu/linx/pto_instr.hpp`, supplied via `--pto-isa /path/to/pto-isa` or `PTO_ISA_ROOT`.

---

## 4. Usage

### Unit Tests

```bash
# Run Python + manifest + in-repo migration tests
python3 tools/ptoc_cpu_sim/test_ptoc_cpu_sim.py -v

# Also compile and run C++ bridge tests against pto-isa headers
PTO_ISA_ROOT=/path/to/pto-isa LINX_HOST_CXX=g++-15 \
  python3 tools/ptoc_cpu_sim/test_ptoc_cpu_sim.py -v
```

### Smoke & Numerical Runs on CPU-SIM

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0

# Run representative cases (4-PE cooperative kernels + numerical res_check + matmul precision)
python3 tools/ptoc_cpu_sim/run_ptoc_cpu_sim.py \
  --pto-isa /path/to/pto-isa \
  --compiler g++-15 \
  --ids C0001,N0001,N0006,P0001,P0009 \
  --jobs 8 \
  --output-dir /tmp/snb-ptoc-smoke

# Run with AddressSanitizer + UndefinedBehaviorSanitizer
python3 tools/ptoc_cpu_sim/run_ptoc_cpu_sim.py \
  --pto-isa /path/to/pto-isa \
  --compiler g++-15 \
  --sanitize \
  --ids N0001,P0001 \
  --output-dir /tmp/snb-ptoc-asan
```

### Paired A/B Validation (`cpu` vs `upstream` `gfrun`)

```bash
python3 tools/ptoc_cpu_sim/run_ptoc_cpu_sim.py \
  --pto-isa /path/to/pto-isa \
  --compiler g++-15 \
  --routes cpu,upstream \
  --upstream /path/to/Linx-TileOP-API \
  --toolchain /path/to/linx_blockisa_llvm_musl \
  --model /path/to/SuperScalarModel \
  --ids N0001,P0001 \
  --output-dir /tmp/snb-ptoc-ab
```

---

## 5. Output Artifacts

Every run writes structured provenance and per-case logs into `--output-dir`:

- `provenance.json`: Git commits and SHA-256 digests of `SuperNPUBench`, `pto-isa` headers, harness files, and compilers.
- `host/SuperNPUBench/benchmark/host-adapter.patch`: Unified diff of all host source-portability edits.
- `inputs/<ID>/`: Generated or reused binary inputs and `golden.npy` reference arrays.
- `results/<ID>/<route>/`: `build.log`, `run.log`, compiled `.elf`, and `result.json` (exact command lines, exit codes, input digests, max absolute/relative error, and status).
- `results.json`: Aggregate status counts (`NUMERIC_PASS`, `RUN_OK_UNCHECKED`, `BUILD_FAIL`, etc.) and all per-case records.
