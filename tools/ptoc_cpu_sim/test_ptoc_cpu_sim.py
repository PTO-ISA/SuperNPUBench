#!/usr/bin/env python3
"""Unit tests for the SuperNPUBench PTO-C host migration and runner harness."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
HARNESS = Path(__file__).resolve().parent
sys.path.insert(0, str(HARNESS))
import host_adapter  # noqa: E402
from results import failed_results  # noqa: E402


def find_linx_cxx():
    candidates = []
    for env_key in ("LINX_HOST_CXX", "CXX"):
        value = os.environ.get(env_key)
        if value:
            candidates.append(value)
    candidates.extend(["g++-15", "g++-14", "g++", "clang++"])
    probe = (
        "#if __cplusplus < 202002L\n#error c++20\n#endif\n"
        "int main() { _Float16 a = _Float16(1.0f); __bf16 b = __bf16(1.0f); return int(float(a) + float(b)) - 2; }\n"
    )
    seen = set()
    for candidate in candidates:
        resolved = shutil.which(candidate) or candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        for std_flag in ("-std=c++23", "-std=c++20"):
            try:
                proc = subprocess.run(
                    [resolved, std_flag, "-x", "c++", "-", "-fsyntax-only"],
                    input=probe,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except (OSError, subprocess.TimeoutExpired):
                break
            if proc.returncode == 0:
                return resolved, std_flag
    return None, None


class ResultStatusTests(unittest.TestCase):
    def test_cpu_failures(self):
        for status in ("BUILD_FAIL", "BUILD_TIMEOUT", "COMPILER_CRASH", "RUN_FAIL", "RUN_TIMEOUT", "NUMERIC_FAIL"):
            with self.subTest(status=status):
                record = {"case": "case", "route": "cpu", "status": status}
                self.assertTrue(failed_results([{"id": "case"}], [record], ["cpu"]))
                other = {"case": "case", "route": "upstream", "status": "BUILD_FAIL"}
                self.assertTrue(failed_results([{"id": "case"}], [record, other], ["cpu", "upstream"]))

    def test_missing_and_unchecked_numeric(self):
        case = {"id": "case", "numeric": {"oracle": "reference"}}
        self.assertTrue(failed_results([case], [], ["cpu"]))
        record = {"case": "case", "route": "cpu", "status": "RUN_OK_UNCHECKED"}
        self.assertTrue(failed_results([case], [record], ["cpu"]))
        record["status"] = "NUMERIC_PASS"
        self.assertFalse(failed_results([case], [record], ["cpu"]))
        self.assertTrue(failed_results([case], [record], ["cpu", "upstream"]))

    def test_paired_upstream_failures(self):
        case = {"id": "case"}
        cpu = {"case": "case", "route": "cpu", "status": "RUN_OK_UNCHECKED"}
        native = {"case": "case", "route": "upstream", "status": "RUN_FAIL"}
        self.assertFalse(failed_results([case], [cpu, native], ["cpu", "upstream"]))
        self.assertTrue(failed_results([case], [native], ["upstream"]))
        native["status"] = "RUN_OK_UNCHECKED"
        self.assertFalse(failed_results([case], [native], ["upstream"]))


class HostAdapterTests(unittest.TestCase):
    def test_migrate_core_constructs(self):
        src = (
            "void kernel(float* ptr, int rows, int cols) {\n"
            "    __builtin_linx_sync_core();\n"
            "    global_tensor<float, RowMajor<DYNAMIC, DYNAMIC>> gm(ptr, rows, cols);\n"
            "    auto view = pto::TPARTVIEW<PartTile, 1, 2>(parent);\n"
            "    pto::TileArray<PartTile, 1, 2> out;\n"
            "    TCMP<CmpMode::LT>(mask, view[0][0], b);\n"
            "    TSEL(selected, mask, yes);\n"
            "    TADDS(out[0][1], selected, 2.0f);\n"
            "    auto done = TASSEMBLY<FullTile>(std::move(out));\n"
            "    TMATMUL_ACC(accOut, accIn, left, right);\n"
            "    auto alias = pto::reinterpret_tile<uint32_t>(buf);\n"
            "    TADDS(alias, alias, 1u);\n"
            "}\n"
        )
        out = host_adapter.migrate(src)
        self.assertIn("pto::linx_cpu::syncCore()", out)
        self.assertIn(
            "auto gm=bench_ptoc::memory<global_tensor<float, RowMajor<DYNAMIC, DYNAMIC>>>(ptr, rows, cols)", out
        )
        self.assertIn("auto view = pto::TileReader(parent);", out)
        self.assertIn("view.template read<PartTile>((0)*PartTile::LogicalTileBytes/128)", out)
        self.assertIn("pto::TileWriter<FullTile> out;", out)
        self.assertIn("bench_ptoc::compare<CmpMode::LT>(", out)
        self.assertIn("bench_ptoc::select(selected, mask, yes)", out)
        self.assertIn("TADDS(bench_ptoc::slot<PartTile,2>(out,1), selected, 2.0f)", out)
        self.assertIn("out.finish()", out)
        self.assertIn("auto previous=accIn; TMATMUL_ACC(accOut, previous, left, right);", out)
        self.assertIn("auto alias = bench_ptoc::bits_copy<uint32_t>(buf)", out)
        self.assertIn("pto::TMOV(buf,pto::reinterpret_tile<", out)

    def test_migrate_headers_storage_and_traits(self):
        src = (
            "#include <common/pto_tileop.hpp>\n"
            "#include <type_traits>\n"
            "void f(__bf16 x, __fp8_e4m3 y) {\n"
            "    auto bx = __BF16_STORAGE(x);\n"
            "    auto by = __F8E4M3_STORAGE(y);\n"
            "    constexpr auto tc = type_traits<float>::TypeCode;\n"
            "    using TT = tile_type_traits<MyTile>;\n"
            "    TIMG2COL_SPART<Shape>(dst, src, params, 4);\n"
            "}\n"
        )
        out = host_adapter.migrate(src)
        self.assertIn("#include <pto/pto-inst.hpp>", out)
        self.assertNotIn("<common/pto_tileop.hpp>", out)
        self.assertIn("#include <type_traits>", out)
        self.assertIn("bench_ptoc::storageBits(x)", out)
        self.assertIn("bench_ptoc::storageBits(y)", out)
        self.assertIn("pto::linx_cpu::type_traits<float>::TypeCode", out)
        self.assertIn("pto::linx_cpu::tile_type_traits<MyTile>", out)
        self.assertIn("TIMG2COL<Shape,4>(dst, src, params)", out)

    def test_prepare_records_unified_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = base / "src"
            dst = base / "host" / "bench"
            (src / "kernels/basic_op/gather/detail").mkdir(parents=True)
            (src / "kernels/basic_op/gather/detail/gather.hpp").write_text(
                "void f() { __builtin_linx_sync_core(); MGATHER(dst, table, rows); }\n"
            )
            host_adapter.prepare(src, dst)
            migrated = (dst / "kernels/basic_op/gather/detail/gather.hpp").read_text()
            patch_text = (base / "host/host-adapter.patch").read_text()
            self.assertIn("pto::linx_cpu::syncCore()", migrated)
            self.assertIn("bench_ptoc::gatherRows(dst, table, rows)", migrated)
            self.assertIn("--- a/kernels/basic_op/gather/detail/gather.hpp", patch_text)
            self.assertIn("+++ b/kernels/basic_op/gather/detail/gather.hpp", patch_text)

    def test_manifest_suites_and_in_repo_migration(self):
        cases = json.loads((HARNESS / "cases.json").read_text())
        self.assertEqual(len(cases), 612)
        self.assertEqual(len({c["id"] for c in cases}), 612)
        bench_test = ROOT / "benchmark/one-level-arch/test"
        for suite in sorted({c["suite"] for c in cases}):
            self.assertTrue((bench_test / suite).is_dir(), suite)
        conv_hdr = ROOT / "benchmark/one-level-arch/kernels/solution/conv2d/conv2d_img2col.hpp"
        migrated = host_adapter.migrate(conv_hdr.read_text())
        self.assertIn("TIMG2COL<", migrated)
        self.assertNotIn("<common/pto_tileop.hpp>", migrated)


class BridgeCppTests(unittest.TestCase):
    def test_benchmark_adapter_cpp(self):
        raw_pto = os.environ.get("PTO_ISA_ROOT")
        if not raw_pto:
            self.skipTest("PTO_ISA_ROOT is not set")
        pto_isa = Path(raw_pto).resolve()
        if not (pto_isa / "include/pto/cpu/linx/pto_instr.hpp").is_file():
            self.skipTest(f"Linx CPU-SIM headers are not present under {pto_isa / 'include'}")
        compiler, std_flag = find_linx_cxx()
        if not compiler:
            self.skipTest("No C++20/23 compiler with _Float16 and __bf16 support found")
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp) / "benchmark_adapter"
            cmd = [
                compiler,
                std_flag,
                "-O2",
                "-ffp-contract=off",
                "-pthread",
                "-D__CPU_SIM",
                "-DPTO_CPU_SIM_TARGET_LINX",
                f"-I{pto_isa / 'include'}",
                str(HARNESS / "benchmark_adapter.cpp"),
                "-o",
                str(exe),
            ]
            build = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

            legacy_src = Path(tmp) / "legacy_include.cpp"
            legacy_exe = Path(tmp) / "legacy_include"
            legacy_src.write_text(
                "#include <common/pto_tileop.hpp>\n"
                "int main() {\n"
                "    pto::Tile<pto::Location::Vec, float, 1, 32> t;\n"
                "    pto::TEXPANDS(t, 4.0f);\n"
                "    return pto::linx_cpu::read(t, 0, 0) == 4.0f ? 0 : 1;\n"
                "}\n"
            )
            legacy_cmd = [
                compiler,
                std_flag,
                "-O2",
                "-pthread",
                "-D__CPU_SIM",
                "-DPTO_CPU_SIM_TARGET_LINX",
                f"-I{HARNESS / 'bridge'}",
                f"-I{pto_isa / 'include'}",
                str(legacy_src),
                "-o",
                str(legacy_exe),
            ]
            legacy_build = subprocess.run(legacy_cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(legacy_build.returncode, 0, legacy_build.stdout + legacy_build.stderr)
            legacy_run = subprocess.run([str(legacy_exe)], capture_output=True, text=True, timeout=30)
            self.assertEqual(legacy_run.returncode, 0, legacy_run.stdout + legacy_run.stderr)

    def test_runner_cli_validates_missing_pto_isa(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            bench = base / "bench"
            bench.mkdir()
            empty_pto = base / "empty_pto"
            empty_pto.mkdir()
            proc = subprocess.run(
                [
                    sys.executable,
                    str(HARNESS / "run_ptoc_cpu_sim.py"),
                    "--benchmark",
                    str(bench),
                    "--pto-isa",
                    str(empty_pto),
                    "--routes",
                    "cpu",
                    "--output-dir",
                    str(base / "out"),
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Linx CPU-SIM headers not found", proc.stderr)


if __name__ == "__main__":
    unittest.main()
