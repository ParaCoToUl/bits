// The default parameters as a function of the problem and of the GPU. No GPU is needed: the GPUs
// and their kernel instances are made up.
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "bits/bits.hpp"

namespace
{

std::size_t total = 0;
std::size_t failed = 0;

void expect(bool condition, const std::string& message)
{
    ++total;
    if (!condition)
    {
        ++failed;
        std::printf("FAILED: %s\n", message.c_str());
    }
}

bits::device_info make_device(int sm_count, int max_threads_per_sm, std::size_t l2_mib)
{
    bits::device_info device;
    device.sm_count = sm_count;
    device.max_threads_per_sm = max_threads_per_sm;
    device.max_blocks_per_sm = 32;
    device.regs_per_sm = 65536;
    device.shared_mem_per_sm = 100 * 1024;
    device.shared_mem_per_block = 48 * 1024;
    device.l2_cache_bytes = l2_mib * 1024 * 1024;
    return device;
}

/** The menu of the library; every kernel uses `registers(block size, batch size, max k)`.
 */
template <class Registers>
std::vector<bits::select_variant> make_select_variants(const bits::device_info& device, Registers&& registers)
{
    std::vector<bits::select_variant> variants;
    const int sets[][2] = {{128, 1}, {128, 2}, {256, 1}, {256, 2}, {512, 1}, {512, 2}, {512, 4}};
    for (const auto& set : sets)
    {
        for (const int batch : {4, 6, 8, 12, 16})
        {
            bits::select_variant v{};
            v.block_size = set[0];
            v.batch_size = batch;
            v.max_k = set[0] * set[1];
            v.registers = registers(v.block_size, batch, v.max_k);
            v.blocks_per_sm =
                std::min(device.max_threads_per_sm / v.block_size, device.regs_per_sm / (v.registers * v.block_size));
            variants.push_back(v);
        }
    }
    return variants;
}

std::vector<bits::fused_variant> make_fused_variants()
{
    std::vector<bits::fused_variant> variants;
    for (const int max_k : {16, 32, 64, 128, 256})
    {
        for (const auto& dims : {std::pair{1, 1}, std::pair{1, 2}, std::pair{2, 2}})
        {
            const auto add = [&](int query_threads, int query_regs, int point_regs) {
                bits::fused_variant v{};
                v.params = {query_threads, query_regs, point_regs, dims.first, dims.second};
                v.max_k = max_k;
                v.registers = 128;
                v.blocks_per_sm = 2;
                variants.push_back(v);
            };
            add(1, 4, 8);
            if (max_k <= 128)
            {
                add(1, 8, 4);
                add(2, 8, 4);
            }
            else
            {
                add(2, 4, 8);
            }
        }
    }
    return variants;
}

std::string text(const bits::select_params& p)
{
    return std::to_string(p.block_size) + "/" + std::to_string(p.batch_size) + "/" + std::to_string(p.partitions);
}

} // namespace

int main()
{
    // 100 SMs, 2048 threads per SM, a large cache; every kernel uses 60 registers, so 1024
    // threads (two blocks of 512, four of 256, eight of 128) fit on an SM
    const auto device = make_device(100, 2048, 64);
    const auto uniform = make_select_variants(device, [](int, int, int) { return 60; });
    const auto select = [&](std::size_t rows, std::size_t cols, std::size_t k) {
        return bits::default_select_params(rows, cols, k, device, uniform);
    };
    constexpr std::size_t LONG = std::size_t{1} << 20;

    // --- thread block size ------------------------------------------------------------------------
    expect(select(100, LONG, 64).block_size == 512, "a thread block per SM: block size 512");
    expect(select(200, LONG, 64).block_size == 512, "two thread blocks of 512 per SM still fit");
    expect(select(300, LONG, 64).block_size == 256, "300 thread blocks fit at once with 256");
    expect(select(700, LONG, 64).block_size == 128, "700 thread blocks fit at once with 128");
    expect(select(100000, LONG, 64).block_size == 256, "saturated GPU, long rows: 256");
    expect(select(100000, 1000, 64).block_size == 128, "saturated GPU, short rows: 128");
    expect(select(100000, 1000, 300).block_size == 256, "k = 300 needs the lists of 256 or 512");
    expect(select(100000, LONG, 2048).block_size == 512, "k = 2048 needs block size 512");

    // --- batch size -------------------------------------------------------------------------------
    expect(select(100, LONG, 64).batch_size == 16, "long rows, large cache: the largest batch");
    {
        // 6 MiB of L2 cache are 6 MiB / (16 B * 100 * 1024 threads) = 3.8 batch units
        const auto small_cache = make_device(100, 2048, 6);
        expect(bits::default_select_params(100000, LONG, 64, small_cache, uniform).batch_size == 4,
               "small cache, saturated GPU: the smallest batch");
        expect(bits::default_select_params(60, LONG, 64, small_cache, uniform).batch_size == 12,
               "small cache, few threads: 6 MiB / (16 B * 60 * 512) = 12.8, so 12");
    }
    {
        // batches of 12 and 16 need more registers and lose a thread block of 512 per SM
        const auto cliff = make_select_variants(device, [](int, int batch, int) { return batch >= 12 ? 70 : 60; });
        expect(bits::default_select_params(100000, LONG, 2048, device, cliff).batch_size == 8,
               "saturated GPU: the largest batch that keeps the thread blocks per SM");
        expect(bits::default_select_params(100, LONG, 2048, device, cliff).batch_size == 16,
               "a thread block per SM: registers do not limit the batch");
    }
    {
        // the kernel with batch 16 was slowed down to save registers
        auto slowed = uniform;
        for (auto& v : slowed)
        {
            v.stack_bytes = v.batch_size == 16 ? 8 : 0;
        }
        expect(bits::default_select_params(100, LONG, 64, device, slowed).batch_size == 12,
               "all thread blocks fit: kernels that pay for occupancy are left out");
    }
    // short rows: a batch may cause 2 merges at the start: 2 * 512^2 / (512 * k)
    expect(select(100, 50000, 256).batch_size == 4, "short rows, k = 256: batch 4");
    expect(select(100, 50000, 64).batch_size == 16, "short rows, k = 64: batch 16");

    // --- partitions -------------------------------------------------------------------------------
    expect(select(1, std::size_t{1} << 26, 64).partitions == 100, "one long row: a partition per SM");
    expect(select(8, std::size_t{1} << 26, 64).partitions == 12, "8 rows: 12 partitions each");
    expect(select(50, std::size_t{1} << 26, 64).partitions == 2, "50 rows: 2 partitions each");
    expect(select(51, std::size_t{1} << 26, 64).partitions == 1, "more than half the SMs busy: none");
    // sqrt(0.4 * 2^20 / 1024) = 20.2
    expect(select(1, LONG, 1024).partitions == 20, "large k: the merging pass limits the partitions");
    expect(select(1, 100, 64).partitions == 1, "a row shorter than 2.5 k is not partitioned");
    expect(select(1, std::size_t{1} << 26, 64).block_size == 512, "partitions use block size 512");
    {
        // given parameters are kept and the others are chosen to go with them
        bits::select_params given;
        given.partitions = 8;
        const auto params = bits::default_select_params(100, LONG, 64, device, uniform, given);
        expect(params.partitions == 8 && params.block_size == 128,
               "8 given partitions of 100 rows: 800 thread blocks fit at once with 128");
        given = {};
        given.block_size = 512;
        expect(bits::default_select_params(100000, LONG, 64, device, uniform, given).block_size == 512,
               "a given block size is kept");
    }

    // --- every problem gets a kernel that exists ----------------------------------------------------
    for (const std::size_t rows : {1, 7, 99, 1000, 100000})
    {
        for (const std::size_t cols : {1, 100, 5000, 1 << 20})
        {
            for (const std::size_t k : {1, 16, 129, 500, 2048})
            {
                const auto params = select(rows, cols, k);
                const bool exists = std::any_of(uniform.begin(), uniform.end(), [&](const bits::select_variant& v) {
                    return v.block_size == params.block_size && v.batch_size == params.batch_size;
                });
                expect(exists && params.partitions >= 1, "kernel exists: " + text(params));
            }
        }
    }
    bool thrown = false;
    try
    {
        select(10, 10, bits::max_select_k + 1);
    }
    catch (const std::invalid_argument&)
    {
        thrown = true;
    }
    expect(thrown, "k above the limit is refused");

    // --- bits-fused -------------------------------------------------------------------------------
    const auto fused_variants = make_fused_variants();
    const auto fused = [&](std::size_t queries, std::size_t dim, std::size_t k) {
        return bits::default_fused_params(queries, 1000000, dim, k, device, fused_variants);
    };
    const auto queries_per_block = [](const bits::fused_params& p) { return p.query_threads * p.query_regs; };
    const auto dim_tile = [](const bits::fused_params& p) { return p.dim_regs * p.dim_mult; };

    // tiles of 8 queries need 0.85 thread blocks per SM, tiles of 16 need 1.5
    expect(queries_per_block(fused(600, 8, 16)) == 4, "600 queries: 4 per thread block");
    expect(queries_per_block(fused(700, 8, 16)) == 8, "700 queries: 8 per thread block");
    expect(queries_per_block(fused(2300, 8, 16)) == 8, "2300 queries: 8 per thread block");
    expect(queries_per_block(fused(2500, 8, 16)) == 16, "2500 queries: 16 per thread block");
    // 1.7 times more with top k lists of 8 registers per thread (16 queries x 128 values)
    expect(queries_per_block(fused(4000, 8, 128)) == 8, "k = 128, 4000 queries: 8");
    expect(queries_per_block(fused(4100, 8, 128)) == 16, "k = 128, 4100 queries: 16");
    expect(queries_per_block(fused(100000, 8, 256)) == 8, "k = 256: at most 8 per thread block");
    expect(queries_per_block(fused(1, 8, 16)) == 4, "one query: the smallest tile");

    expect(dim_tile(fused(1000, 1, 16)) == 1, "dimension 1: tile of 1");
    expect(dim_tile(fused(1000, 3, 16)) == 2, "dimension 3: tile of 2");
    expect(dim_tile(fused(1000, 4, 16)) == 2, "dimension 4: two tiles of 2");
    expect(dim_tile(fused(1000, 8, 16)) == 4, "dimension 8: two tiles of 4");
    expect(dim_tile(fused(1000, 100, 16)) == 4, "dimension 100: tiles of 4");
    expect(dim_tile(fused(1000, 100, 256)) == 2, "k = 256: tiles of 2");
    expect(fused(1000, 8, 17).query_regs != 0, "k = 17 uses the lists of 32");

    thrown = false;
    try
    {
        fused(1000, 8, bits::max_fused_k + 1);
    }
    catch (const std::invalid_argument&)
    {
        thrown = true;
    }
    expect(thrown, "k above the limit is refused");

    std::printf("test_defaults: %zu of %zu checks passed\n", total - failed, total);
    return failed == 0 ? 0 : 1;
}
