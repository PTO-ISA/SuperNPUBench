# PTO-C CPU-SIM Validation Harness (`tools/ptoc_cpu_sim`)

Self-contained source-migration adapter, C++20/23 bridge headers, and 612-case manifest runner for compiling, executing, and numerically checking `benchmark/one-level-arch` operators on the Linx PTO-C CPU simulator (`PTO_CPU_SIM_TARGET_LINX`), with optional paired A/B comparison against the native Linx toolchain + `SuperScalarModel` (`gfrun`).

## Quick Start

### 1. Run Harness Unit Tests

```bash
# Stdlib-only unit tests (manifest integrity, source adapter, result status, CLI checks)
python3 tools/ptoc_cpu_sim/test_ptoc_cpu_sim.py -v

# Include C++ bridge unit test (benchmark_adapter.cpp) with Linx CPU-SIM headers
PTO_ISA_ROOT=/path/to/pto-isa LINX_HOST_CXX=g++-15 \
  python3 tools/ptoc_cpu_sim/test_ptoc_cpu_sim.py -v
```

### 2. Run Selected Benchmark Cases on CPU-SIM

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0

python3 tools/ptoc_cpu_sim/run_ptoc_cpu_sim.py \
  --pto-isa /path/to/pto-isa \
  --compiler g++-15 \
  --ids C0001,N0001,N0006,P0001,P0009 \
  --jobs 8 \
  --output-dir /tmp/snb-ptoc-smoke
```

### 3. Run the Full 612-Case Manifest

```bash
python3 tools/ptoc_cpu_sim/run_ptoc_cpu_sim.py \
  --pto-isa /path/to/pto-isa \
  --compiler g++-15 \
  --jobs 16 \
  --timeout 240 \
  --output-dir /tmp/snb-ptoc-full
```

See [`docs/ptoc_cpu_sim.md`](../../docs/ptoc_cpu_sim.md) for full architecture, source-migration rules, bridge API details, and output artifact layout.
