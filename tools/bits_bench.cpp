// bits-bench: shows what the library knows about the GPU, measures bits::select() and
// bits::fused_knn() with their default parameters and, on request, with every compiled kernel
// instance, so that the defaults can be checked on a GPU without tuning anything.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "bits/bits.hpp"

#include "../tests/gpu_test.hpp"

namespace
{

using gpu_test::device_array;

const char* const USAGE = R"(usage:
  bits-bench info
      GPU characteristics and the compiled kernel instances.

  bits-bench describe
      The same as a device description: a text file that `bits-bench plan` reads.

  bits-bench plan DESCRIPTION
      Default parameters on the described GPU; this needs no GPU. Problems are read from the
      standard input, one per line: `select ROWS COLS K [largest]` or
      `fused QUERIES POINTS DIM K`. The parameters are printed as CSV.

  bits-bench select [--rows R] [--cols C] [--k K] [--largest] [--runs L]
                    [--block B] [--batch N] [--partitions P] [--sweep] [--sweep-partitions]
      Top k of every row of a random R x C matrix. --block, --batch and --partitions override
      the defaults. --sweep also measures every compiled kernel instance and
      --sweep-partitions every power-of-two number of partitions. With --runs, every row
      consists of sorted runs of L values, best value first (the input of a merging pass).

  bits-bench fused [--queries Q] [--points N] [--dim D] [--k K] [--sweep]
      k nearest points of Q random queries among N random points of dimension D. --sweep also
      measures every compiled kernel instance.

common options:
  --repeat N   measured runs after the warm-up; the median is reported (default 15)
  --csv        machine-readable output
)";

struct arguments
{
    std::map<std::string, std::string> values;

    bool has(const std::string& name) const { return values.count(name) != 0; }

    std::size_t get(const std::string& name, std::size_t fallback) const
    {
        const auto it = values.find(name);
        return it == values.end() ? fallback : std::strtoull(it->second.c_str(), nullptr, 10);
    }
};

arguments parse(int argc, char** argv, const std::vector<std::string>& flags)
{
    arguments args;
    for (int i = 2; i < argc; ++i)
    {
        const std::string name = argv[i];
        if (name.rfind("--", 0) != 0)
        {
            throw std::invalid_argument{"unexpected argument: " + name};
        }
        if (std::find(flags.begin(), flags.end(), name) != flags.end())
        {
            args.values[name] = "1";
        }
        else if (i + 1 < argc)
        {
            args.values[name] = argv[++i];
        }
        else
        {
            throw std::invalid_argument{"missing value of " + name};
        }
    }
    return args;
}

/** Median time of @p run in seconds; @p run enqueues work on the default stream.
 */
template <class Run>
double measure(std::size_t repeat, Run&& run)
{
    const auto timed = [&] {
        gpu_test::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        const auto start = std::chrono::steady_clock::now();
        run();
        gpu_test::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    };

    // warm up: at least 3 runs and long enough for the GPU to leave its idle clocks
    double warmed_up = 0;
    for (int i = 0; i < 3 || warmed_up < 0.05; ++i)
    {
        warmed_up += timed();
    }
    std::vector<double> times(std::max<std::size_t>(repeat, 1));
    for (auto& time : times)
    {
        time = timed();
    }
    std::nth_element(times.begin(), times.begin() + times.size() / 2, times.end());
    return times[times.size() / 2];
}

int info()
{
    const auto device = bits::query_device();
    std::printf("device %d: compute capability %d.%d\n", device.ordinal, device.compute_major,
                device.compute_minor);
    std::printf("  SMs                       %d\n", device.sm_count);
    std::printf("  threads per SM            %d\n", device.max_threads_per_sm);
    std::printf("  thread blocks per SM      %d\n", device.max_blocks_per_sm);
    std::printf("  registers per SM          %d\n", device.regs_per_sm);
    std::printf("  shared memory per SM      %zu KiB\n", device.shared_mem_per_sm / 1024);
    std::printf("  shared memory per block   %zu KiB\n", device.shared_mem_per_block / 1024);
    std::printf("  L2 cache                  %.1f MiB\n",
                static_cast<double>(device.l2_cache_bytes) / (1024.0 * 1024.0));

    for (const auto order : {bits::select_order::smallest, bits::select_order::largest})
    {
        std::printf("\nbits kernels (%s): block size, batch size, max k, registers, blocks per SM, "
                    "stack bytes\n",
                    order == bits::select_order::largest ? "largest" : "smallest");
        for (const auto& v : bits::select_variants(order))
        {
            std::printf("  %4d %3d %5d %4d %3d %3d\n", v.block_size, v.batch_size, v.max_k,
                        v.registers, v.blocks_per_sm, v.stack_bytes);
        }
    }

    std::printf("\nbits-fused kernels: query threads x query registers / point registers / "
                "dimension registers x multiplier, max k, registers, blocks per SM, shared memory\n");
    for (const auto& v : bits::fused_variants())
    {
        std::printf("  %dx%d/%d/%dx%d %4d %4d %3d %6zu B\n", v.params.query_threads,
                    v.params.query_regs, v.params.point_regs, v.params.dim_regs, v.params.dim_mult,
                    v.max_k, v.registers, v.blocks_per_sm, v.shared_bytes);
    }
    return 0;
}

// --- device descriptions --------------------------------------------------------------------------

struct description
{
    bits::device_info device;
    // indexed by `largest`
    std::vector<bits::select_variant> select[2];
    std::vector<bits::fused_variant> fused;
};

void describe(const description& d)
{
    std::printf("# device description for `bits-bench plan`\n");
    std::printf("compute_capability %d.%d\n", d.device.compute_major, d.device.compute_minor);
    std::printf("sm_count %d\n", d.device.sm_count);
    std::printf("max_threads_per_sm %d\n", d.device.max_threads_per_sm);
    std::printf("max_blocks_per_sm %d\n", d.device.max_blocks_per_sm);
    std::printf("regs_per_sm %d\n", d.device.regs_per_sm);
    std::printf("shared_mem_per_sm %zu\n", d.device.shared_mem_per_sm);
    std::printf("shared_mem_per_block %zu\n", d.device.shared_mem_per_block);
    std::printf("l2_cache_bytes %zu\n", d.device.l2_cache_bytes);
    std::printf("# select LARGEST BLOCK_SIZE BATCH_SIZE MAX_K REGISTERS STACK_BYTES [BLOCKS_PER_SM]\n");
    for (const int largest : {0, 1})
    {
        for (const auto& v : d.select[largest])
        {
            std::printf("select %d %d %d %d %d %d %d\n", largest, v.block_size, v.batch_size,
                        v.max_k, v.registers, v.stack_bytes, v.blocks_per_sm);
        }
    }
    std::printf("# fused QUERY_THREADS QUERY_REGS POINT_REGS DIM_REGS DIM_MULT MAX_K REGISTERS "
                "SHARED_BYTES [BLOCKS_PER_SM]\n");
    for (const auto& v : d.fused)
    {
        std::printf("fused %d %d %d %d %d %d %d %zu %d\n", v.params.query_threads,
                    v.params.query_regs, v.params.point_regs, v.params.dim_regs, v.params.dim_mult,
                    v.max_k, v.registers, v.shared_bytes, v.blocks_per_sm);
    }
}

/** Thread blocks per SM of a kernel with the given needs (what the CUDA runtime reports for a
 * kernel on an installed GPU).
 */
int occupancy(const bits::device_info& device, int block_size, int registers,
              std::size_t shared_bytes)
{
    long blocks = device.max_threads_per_sm / block_size;
    if (device.max_blocks_per_sm > 0)
    {
        blocks = std::min<long>(blocks, device.max_blocks_per_sm);
    }
    if (registers > 0 && device.regs_per_sm > 0)
    {
        blocks = std::min<long>(blocks, device.regs_per_sm / (static_cast<long>(registers) * block_size));
    }
    if (shared_bytes > 0 && device.shared_mem_per_sm > 0)
    {
        blocks = std::min<long>(blocks, static_cast<long>(device.shared_mem_per_sm / shared_bytes));
    }
    return static_cast<int>(blocks);
}

description read_description(const std::string& path)
{
    std::FILE* const file = std::fopen(path.c_str(), "r");
    if (file == nullptr)
    {
        throw std::runtime_error{"cannot open " + path};
    }

    description d;
    d.device.regs_per_sm = 65536;
    char line[512];
    while (std::fgets(line, sizeof(line), file) != nullptr)
    {
        char key[64];
        int consumed = 0;
        if (line[0] == '#' || std::sscanf(line, "%63s %n", key, &consumed) != 1)
        {
            continue;
        }
        const char* const rest = line + consumed;
        const std::string name = key;
        if (name == "select")
        {
            int largest = 0;
            bits::select_variant v{};
            v.blocks_per_sm = -1;
            if (std::sscanf(rest, "%d %d %d %d %d %d %d", &largest, &v.block_size, &v.batch_size,
                            &v.max_k, &v.registers, &v.stack_bytes, &v.blocks_per_sm) < 6)
            {
                throw std::runtime_error{path + ": malformed line: " + line};
            }
            d.select[largest != 0].push_back(v);
        }
        else if (name == "fused")
        {
            bits::fused_variant v{};
            v.blocks_per_sm = -1;
            if (std::sscanf(rest, "%d %d %d %d %d %d %d %zu %d", &v.params.query_threads,
                            &v.params.query_regs, &v.params.point_regs, &v.params.dim_regs,
                            &v.params.dim_mult, &v.max_k, &v.registers, &v.shared_bytes,
                            &v.blocks_per_sm) < 8)
            {
                throw std::runtime_error{path + ": malformed line: " + line};
            }
            d.fused.push_back(v);
        }
        else if (name == "compute_capability")
        {
            std::sscanf(rest, "%d.%d", &d.device.compute_major, &d.device.compute_minor);
        }
        else
        {
            const auto value = std::strtoull(rest, nullptr, 10);
            if (name == "sm_count") d.device.sm_count = static_cast<int>(value);
            else if (name == "max_threads_per_sm") d.device.max_threads_per_sm = static_cast<int>(value);
            else if (name == "max_blocks_per_sm") d.device.max_blocks_per_sm = static_cast<int>(value);
            else if (name == "regs_per_sm") d.device.regs_per_sm = static_cast<int>(value);
            else if (name == "shared_mem_per_sm") d.device.shared_mem_per_sm = value;
            else if (name == "shared_mem_per_block") d.device.shared_mem_per_block = value;
            else if (name == "l2_cache_bytes") d.device.l2_cache_bytes = value;
            else throw std::runtime_error{path + ": unknown key: " + name};
        }
    }
    std::fclose(file);

    if (d.device.sm_count <= 0 || d.device.max_threads_per_sm <= 0)
    {
        throw std::runtime_error{path + ": sm_count and max_threads_per_sm are required"};
    }
    // occupancy that the description leaves out follows from the registers
    for (auto& variants : d.select)
    {
        for (auto& v : variants)
        {
            if (v.blocks_per_sm < 0)
            {
                v.blocks_per_sm = occupancy(d.device, v.block_size, v.registers, 0);
            }
        }
    }
    for (auto& v : d.fused)
    {
        if (v.blocks_per_sm < 0)
        {
            v.blocks_per_sm = occupancy(d.device, 256, v.registers, v.shared_bytes);
        }
    }
    return d;
}

int describe_current()
{
    description d;
    d.device = bits::query_device();
    d.select[0] = bits::select_variants(bits::select_order::smallest);
    d.select[1] = bits::select_variants(bits::select_order::largest);
    d.fused = bits::fused_variants();
    describe(d);
    return 0;
}

int plan(const std::string& path)
{
    const auto d = read_description(path);

    std::printf("problem,a,b,c,d,p1,p2,p3,p4,p5\n");
    char line[512];
    while (std::fgets(line, sizeof(line), stdin) != nullptr)
    {
        char kind[16];
        char option[16] = "";
        std::size_t a = 0, b = 0, c = 0, e = 0;
        const int fields = std::sscanf(line, "%15s %zu %zu %zu %zu", kind, &a, &b, &c, &e);
        if (fields < 1 || kind[0] == '#')
        {
            continue;
        }
        if (std::string{kind} == "select" && fields >= 4)
        {
            std::sscanf(line, "%*s %*u %*u %*u %15s", option);
            const bool largest = std::string{option} == "largest";
            const auto params = bits::default_select_params(a, b, c, d.device, d.select[largest]);
            std::printf("select,%zu,%zu,%zu,%d,%d,%d,%d,,\n", a, b, c, largest, params.block_size,
                        params.batch_size, params.partitions);
        }
        else if (std::string{kind} == "fused" && fields == 5)
        {
            const auto params = bits::default_fused_params(a, b, c, e, d.device, d.fused);
            std::printf("fused,%zu,%zu,%zu,%zu,%d,%d,%d,%d,%d\n", a, b, c, e, params.query_threads,
                        params.query_regs, params.point_regs, params.dim_regs, params.dim_mult);
        }
        else
        {
            throw std::invalid_argument{std::string{"malformed problem: "} + line};
        }
    }
    return 0;
}

int bench_select(const arguments& args)
{
    const auto rows = args.get("--rows", 1024);
    const auto cols = args.get("--cols", std::size_t{1} << 19);
    const auto k = args.get("--k", 64);
    const auto repeat = args.get("--repeat", 15);
    const bool csv = args.has("--csv");
    const auto order =
        args.has("--largest") ? bits::select_order::largest : bits::select_order::smallest;

    auto values = gpu_test::uniform_values(rows * cols, 17);
    if (const auto run_length = args.get("--runs", 0); run_length != 0)
    {
        for (std::size_t row = 0; row < rows; ++row)
        {
            for (std::size_t begin = 0; begin < cols; begin += run_length)
            {
                const auto first = values.begin() + row * cols + begin;
                const auto last = values.begin() + row * cols + std::min(begin + run_length, cols);
                if (order == bits::select_order::largest)
                {
                    std::sort(first, last, std::greater<>{});
                }
                else
                {
                    std::sort(first, last);
                }
            }
        }
    }
    const device_array<float> in{values};
    const device_array<float> out{rows * k};
    const device_array<std::int32_t> out_labels{rows * k};

    const auto defaults = bits::default_select_params(rows, cols, k, order);
    // the parameters that are not given are chosen to go with the given ones
    bits::select_params given;
    given.block_size = static_cast<int>(args.get("--block", 0));
    given.batch_size = static_cast<int>(args.get("--batch", 0));
    given.partitions = static_cast<int>(args.get("--partitions", 0));
    const auto base = bits::default_select_params(rows, cols, k, order, given);

    const double gib = static_cast<double>(rows * cols * sizeof(float)) / (1024.0 * 1024.0 * 1024.0);
    if (csv)
    {
        std::printf("rows,cols,k,order,block_size,batch_size,partitions,default,time_ms,GiB_per_s\n");
    }
    else
    {
        std::printf("select: %zu x %zu, k = %zu, %s (%.2f GiB)\n", rows, cols, k,
                    order == bits::select_order::largest ? "largest" : "smallest", gib);
        std::printf("%6s %6s %10s %10s %9s\n", "block", "batch", "partitions", "time [ms]",
                    "GiB/s");
    }

    double default_time = 0;
    double best_time = 0;
    bits::select_params best{};
    const auto run = [&](const bits::select_params& params) {
        // a workspace of the caller keeps the allocation out of the measured time
        const device_array<char> workspace{bits::select_workspace_bytes(rows, cols, k, params)};
        bits::select_options options;
        options.order = order;
        options.params = params;
        options.workspace = workspace.get();
        options.workspace_bytes = workspace.size();

        const double time = measure(repeat, [&] {
            bits::select(in.get(), nullptr, rows, cols, k, out.get(), out_labels.get(), nullptr,
                         options);
        });
        const bool is_default = params.block_size == defaults.block_size &&
                                params.batch_size == defaults.batch_size &&
                                params.partitions == defaults.partitions;
        if (is_default)
        {
            default_time = time;
        }
        if (best_time == 0 || time < best_time)
        {
            best_time = time;
            best = params;
        }
        if (csv)
        {
            std::printf("%zu,%zu,%zu,%s,%d,%d,%d,%d,%.6f,%.2f\n", rows, cols, k,
                        order == bits::select_order::largest ? "largest" : "smallest",
                        params.block_size, params.batch_size, params.partitions, is_default,
                        time * 1e3, gib / time);
        }
        else
        {
            std::printf("%6d %6d %10d %10.4f %9.1f%s\n", params.block_size, params.batch_size,
                        params.partitions, time * 1e3, gib / time, is_default ? "  (default)" : "");
        }
        std::fflush(stdout);
    };

    run(base);
    if (args.has("--sweep"))
    {
        const auto first_k = base.partitions == 1
                                 ? k
                                 : std::min(k, cols / base.partitions + (cols % base.partitions != 0));
        for (const auto& v : bits::select_variants(order))
        {
            // only the instances with the smallest top k list for k values, like the library
            bool smallest_list = static_cast<std::size_t>(v.max_k) >= first_k;
            for (const auto& other : bits::select_variants(order))
            {
                smallest_list &= other.block_size != v.block_size || other.max_k >= v.max_k ||
                                 static_cast<std::size_t>(other.max_k) < first_k;
            }
            if (smallest_list &&
                (v.block_size != base.block_size || v.batch_size != base.batch_size))
            {
                run({v.block_size, v.batch_size, base.partitions});
            }
        }
    }
    if (args.has("--sweep-partitions"))
    {
        for (std::size_t partitions = 1; partitions <= cols && partitions <= 65536; partitions *= 2)
        {
            if (static_cast<int>(partitions) != base.partitions)
            {
                // the default kernel instance for this number of partitions
                bits::select_params with_partitions;
                with_partitions.partitions = static_cast<int>(partitions);
                run(bits::default_select_params(rows, cols, k, order, with_partitions));
            }
        }
    }

    if (!csv && default_time != 0 && best_time != 0)
    {
        std::printf("default: %.4f ms; best measured: %.4f ms (block %d, batch %d, %d partitions); "
                    "default / best = %.3f\n",
                    default_time * 1e3, best_time * 1e3, best.block_size, best.batch_size,
                    best.partitions, default_time / best_time);
    }
    return 0;
}

int bench_fused(const arguments& args)
{
    const auto num_queries = args.get("--queries", 4096);
    const auto num_points = args.get("--points", std::size_t{1} << 20);
    const auto dim = args.get("--dim", 8);
    const auto k = args.get("--k", 32);
    const auto repeat = args.get("--repeat", 15);
    const bool csv = args.has("--csv");

    // random coordinates, so the layout (one dimension after another) needs no transposition
    const device_array<float> queries{gpu_test::uniform_values(num_queries * dim, 5)};
    const device_array<float> points{gpu_test::uniform_values(num_points * dim, 7)};
    const device_array<float> out_dist{num_queries * k};
    const device_array<std::int32_t> out_label{num_queries * k};

    const auto defaults = bits::default_fused_params(num_queries, num_points, dim, k);
    const auto same = [](const bits::fused_params& a, const bits::fused_params& b) {
        return a.query_threads == b.query_threads && a.query_regs == b.query_regs &&
               a.point_regs == b.point_regs && a.dim_regs == b.dim_regs &&
               a.dim_mult == b.dim_mult;
    };

    const double pairs = static_cast<double>(num_queries) * static_cast<double>(num_points);
    if (csv)
    {
        std::printf("queries,points,dim,k,query_threads,query_regs,point_regs,dim_regs,dim_mult,"
                    "default,time_ms,Gpairs_per_s\n");
    }
    else
    {
        std::printf("fused: %zu queries, %zu points, dimension %zu, k = %zu\n", num_queries,
                    num_points, dim, k);
        std::printf("%-12s %10s %10s\n", "parameters", "time [ms]", "Gpairs/s");
    }

    double default_time = 0;
    double best_time = 0;
    bits::fused_params best{};
    const auto run = [&](const bits::fused_params& params) {
        bits::fused_options options;
        options.params = params;
        const double time = measure(repeat, [&] {
            bits::fused_knn(queries.get(), points.get(), dim, num_queries, num_points, k,
                            out_dist.get(), out_label.get(), nullptr, options);
        });
        const bool is_default = same(params, defaults);
        if (is_default)
        {
            default_time = time;
        }
        if (best_time == 0 || time < best_time)
        {
            best_time = time;
            best = params;
        }
        if (csv)
        {
            std::printf("%zu,%zu,%zu,%zu,%d,%d,%d,%d,%d,%d,%.6f,%.3f\n", num_queries, num_points,
                        dim, k, params.query_threads, params.query_regs, params.point_regs,
                        params.dim_regs, params.dim_mult, is_default, time * 1e3,
                        pairs / time * 1e-9);
        }
        else
        {
            const auto text = std::to_string(params.query_threads) + "x" +
                              std::to_string(params.query_regs) + "/" +
                              std::to_string(params.point_regs) + "/" +
                              std::to_string(params.dim_regs) + "x" +
                              std::to_string(params.dim_mult);
            std::printf("%-12s %10.4f %10.2f%s\n", text.c_str(), time * 1e3, pairs / time * 1e-9,
                        is_default ? "  (default)" : "");
        }
        std::fflush(stdout);
    };

    run(defaults);
    if (args.has("--sweep"))
    {
        // the instances with the smallest top k lists for k values, like the library
        int max_k = 0;
        for (const auto& v : bits::fused_variants())
        {
            if (static_cast<std::size_t>(v.max_k) >= k && (max_k == 0 || v.max_k < max_k))
            {
                max_k = v.max_k;
            }
        }
        for (const auto& v : bits::fused_variants())
        {
            if (v.max_k == max_k && !same(v.params, defaults) &&
                static_cast<std::size_t>(v.params.dim_regs * v.params.dim_mult) <= dim)
            {
                run(v.params);
            }
        }
    }

    if (!csv && default_time != 0 && best_time != 0)
    {
        std::printf("default: %.4f ms; best measured: %.4f ms (%dx%d/%d/%dx%d); "
                    "default / best = %.3f\n",
                    default_time * 1e3, best_time * 1e3, best.query_threads, best.query_regs,
                    best.point_regs, best.dim_regs, best.dim_mult, default_time / best_time);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        const std::string command = argc > 1 ? argv[1] : "";
        if (command == "info")
        {
            return info();
        }
        if (command == "describe")
        {
            return describe_current();
        }
        if (command == "plan" && argc == 3)
        {
            return plan(argv[2]);
        }
        if (command == "select")
        {
            return bench_select(parse(argc, argv, {"--largest", "--sweep", "--sweep-partitions", "--csv"}));
        }
        if (command == "fused")
        {
            return bench_fused(parse(argc, argv, {"--sweep", "--csv"}));
        }
        std::fputs(USAGE, command == "--help" || command == "-h" ? stdout : stderr);
        return command == "--help" || command == "-h" ? 0 : 2;
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "bits-bench: %s\n", error.what());
        return 1;
    }
}
