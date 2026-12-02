#include <array>
#include <atomic>
#include <cstdio>
#include <pto/cpu/linx/runtime.hpp>
#ifndef PES
#define PES 4
#endif
extern "C" int supernpubench_main();
int main()
{
    std::atomic<int> status{0};
    std::vector<std::byte> low(1 << 20), high(16 << 20);
    std::array<pto::linx_cpu::MemoryRegion, 2> regions{{{0, low}, {0x4000800000ULL, high}}};
    try {
        pto::linx_cpu::runCore(
            [&] {
                int r = supernpubench_main();
                if (r) status.store(r);
            },
            {PES, regions});
    } catch (const std::exception& e) {
        std::fprintf(stderr, "CPU_EXCEPTION: %s\n", e.what());
        return 90;
    }
#if LINX_BENCH_DUMP_BYTES
    constexpr size_t bytes = LINX_BENCH_DUMP_BYTES;
    if (bytes > high.size() - 0x2000) return 91;
    auto* file = std::fopen("data/dump.bin", "wb");
    if (!file) return 91;
    const auto written = std::fwrite(high.data() + 0x2000, 1, bytes, file);
    if (std::fclose(file) != 0 || written != bytes) return 91;
#endif
    return status.load();
}
