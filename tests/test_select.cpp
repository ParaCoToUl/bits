// bits::select() against std::partial_sort.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "bits/bits.hpp"

#include "gpu_test.hpp"

namespace
{

using gpu_test::device_array;

enum class data_kind
{
    uniform,
    // many equal values
    few_distinct,
    // every value enters the top k list of the smallest (ascending) or largest (descending) order
    ascending,
    descending
};

const char* name(data_kind kind)
{
    switch (kind)
    {
    case data_kind::uniform:
        return "uniform";
    case data_kind::few_distinct:
        return "few-distinct";
    case data_kind::ascending:
        return "ascending";
    default:
        return "descending";
    }
}

std::vector<float> make_values(std::size_t rows, std::size_t cols, data_kind kind, std::uint32_t seed)
{
    auto values = gpu_test::uniform_values(rows * cols, seed);
    for (std::size_t i = 0; i < values.size(); ++i)
    {
        const auto col = static_cast<float>(i % std::max<std::size_t>(cols, 1));
        switch (kind)
        {
        case data_kind::uniform:
            values[i] = values[i] * 2.0f - 1.0f;
            break;
        case data_kind::few_distinct:
            values[i] = static_cast<float>(static_cast<int>(values[i] * 7.0f)) - 3.0f;
            break;
        case data_kind::ascending:
            values[i] = col + values[i] * 0.5f;
            break;
        case data_kind::descending:
            values[i] = -col - values[i] * 0.5f;
            break;
        }
    }
    return values;
}

// labels that differ from the column indices: label = 3 * column + row
std::int32_t custom_label(std::size_t row, std::size_t col) { return static_cast<std::int32_t>(3 * col + row); }

struct problem
{
    std::size_t rows;
    std::size_t cols;
    std::size_t k;
    bits::select_order order = bits::select_order::smallest;
    data_kind kind = data_kind::uniform;
    bool custom_labels = false;
    bits::select_params params{};
    bool own_workspace = false;

    std::string describe() const
    {
        return "rows=" + std::to_string(rows) + " cols=" + std::to_string(cols) + " k=" + std::to_string(k) +
               (order == bits::select_order::largest ? " largest " : " smallest ") + name(kind) +
               (custom_labels ? " labels" : "") + " block=" + std::to_string(params.block_size) +
               " batch=" + std::to_string(params.batch_size) + " partitions=" + std::to_string(params.partitions) +
               (own_workspace ? " workspace" : "");
    }
};

void run(const problem& p, gpu_test::checker& checks)
{
    const bool largest = p.order == bits::select_order::largest;
    const auto values = make_values(p.rows, p.cols, p.kind, 17 + p.rows + 31 * p.cols + p.k);

    std::vector<std::int32_t> labels;
    if (p.custom_labels)
    {
        labels.resize(values.size());
        for (std::size_t row = 0; row < p.rows; ++row)
        {
            for (std::size_t col = 0; col < p.cols; ++col)
            {
                labels[row * p.cols + col] = custom_label(row, col);
            }
        }
    }

    const device_array<float> in{values};
    const device_array<std::int32_t> in_labels{labels};
    const device_array<float> out{p.rows * p.k};
    const device_array<std::int32_t> out_labels{p.rows * p.k};

    bits::select_options options;
    options.order = p.order;
    options.params = p.params;

    std::size_t workspace_bytes = 0;
    if (p.own_workspace)
    {
        auto params = bits::default_select_params(p.rows, p.cols, p.k, p.order);
        if (p.params.partitions != 0)
        {
            params.partitions = p.params.partitions;
        }
        options.params.partitions = params.partitions;
        workspace_bytes = bits::select_workspace_bytes(p.rows, p.cols, p.k, params);
    }
    const device_array<char> workspace{workspace_bytes};
    options.workspace = workspace.get();
    options.workspace_bytes = workspace_bytes;

    bits::select(in.get(), p.custom_labels ? in_labels.get() : nullptr, p.rows, p.cols, p.k, out.get(),
                 out_labels.get(), nullptr, options);
    gpu_test::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    const auto got = out.download();
    const auto got_labels = out_labels.download();

    const float sentinel = largest ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    const auto valid = std::min(p.k, p.cols);
    bool values_ok = true;
    bool labels_ok = true;
    bool padding_ok = true;
    std::vector<float> expected(p.cols);
    for (std::size_t row = 0; row < p.rows; ++row)
    {
        const auto begin = values.begin() + row * p.cols;
        std::copy(begin, begin + p.cols, expected.begin());
        if (largest)
        {
            std::partial_sort(expected.begin(), expected.begin() + valid, expected.end(), std::greater<>{});
        }
        else
        {
            std::partial_sort(expected.begin(), expected.begin() + valid, expected.end());
        }

        std::set<std::int32_t> seen;
        for (std::size_t i = 0; i < p.k; ++i)
        {
            const auto value = got[row * p.k + i];
            const auto label = got_labels[row * p.k + i];
            if (i >= valid)
            {
                padding_ok &= value == sentinel && label == -1;
                continue;
            }
            values_ok &= value == expected[i];

            // the label must name a column that holds the value, and no column twice
            const auto col =
                p.custom_labels ? (static_cast<std::size_t>(label) - row) / 3 : static_cast<std::size_t>(label);
            labels_ok &= label >= 0 && col < p.cols && begin[col] == value &&
                         (!p.custom_labels || label == custom_label(row, col)) && seen.insert(label).second;
        }
    }
    checks.expect(values_ok, "values: " + p.describe());
    checks.expect(labels_ok, "labels: " + p.describe());
    checks.expect(padding_ok, "padding: " + p.describe());
}

template <class Call>
void expect_invalid(gpu_test::checker& checks, const std::string& what, Call&& call)
{
    bool thrown = false;
    try
    {
        call();
    }
    catch (const std::invalid_argument&)
    {
        thrown = true;
    }
    checks.expect(thrown, "std::invalid_argument expected: " + what);
}

} // namespace

int main()
{
    gpu_test::checker checks;
    const auto orders = {bits::select_order::smallest, bits::select_order::largest};

    // default parameters over many shapes
    for (const std::size_t rows : {1, 3, 70, 700})
    {
        for (const std::size_t cols : {1, 5, 127, 128, 129, 1000, 4097, 100000})
        {
            for (const std::size_t k : {1, 2, 10, 16, 100, 256, 257, 512, 1000, 2048})
            {
                if (rows * cols > 30'000'000)
                {
                    continue;
                }
                for (const auto order : orders)
                {
                    run({.rows = rows, .cols = cols, .k = k, .order = order}, checks);
                }
            }
        }
    }

    // inputs that are hard for the buffer, ties and custom labels
    for (const auto kind : {data_kind::few_distinct, data_kind::ascending, data_kind::descending})
    {
        for (const std::size_t k : {1, 33, 512, 2048})
        {
            for (const auto order : orders)
            {
                run({.rows = 9, .cols = 70001, .k = k, .order = order, .kind = kind}, checks);
                run({.rows = 2, .cols = 300000, .k = k, .order = order, .kind = kind, .custom_labels = true}, checks);
            }
        }
    }

    // every compiled kernel instance, with and without partitions
    for (const auto order : orders)
    {
        for (const auto& variant : bits::select_variants(order))
        {
            for (const int partitions : {1, 3, 64})
            {
                for (const std::size_t k : {std::size_t{1}, static_cast<std::size_t>(variant.max_k)})
                {
                    run({.rows = 5,
                         .cols = 50021,
                         .k = k,
                         .order = order,
                         .params = {.block_size = variant.block_size,
                                    .batch_size = variant.batch_size,
                                    .partitions = partitions}},
                        checks);
                }
            }
        }
    }

    // partitions: explicit counts (also more than the columns allow to fill), caller's workspace
    for (const int partitions : {2, 7, 100, 4096})
    {
        for (const std::size_t k : {1, 100, 2048})
        {
            for (const auto order : orders)
            {
                run({.rows = 3,
                     .cols = 262144 + 13,
                     .k = k,
                     .order = order,
                     .params = {.partitions = partitions},
                     .own_workspace = partitions == 7},
                    checks);
                run({.rows = 4,
                     .cols = 5000,
                     .k = k,
                     .order = order,
                     .custom_labels = true,
                     .params = {.partitions = partitions}},
                    checks);
            }
        }
    }
    // a single long row gets partitions by default
    for (const std::size_t k : {1, 64, 2048})
    {
        run({.rows = 1, .cols = 1 << 24, .k = k}, checks);
        run({.rows = 1, .cols = 1 << 24, .k = k, .own_workspace = true}, checks);
    }
    checks.expect(bits::default_select_params(1, std::size_t{1} << 24, 64).partitions > 1,
                  "a single long row is partitioned by default");
    checks.expect(bits::default_select_params(100000, 1024, 64).partitions == 1,
                  "many rows are not partitioned by default");

    // unsupported arguments
    {
        const device_array<float> in{1000};
        const device_array<float> out{4096};
        const device_array<std::int32_t> out_labels{4096};
        const auto call = [&](std::size_t k, const bits::select_params& params) {
            bits::select_options options;
            options.params = params;
            bits::select(in.get(), nullptr, 1, 1000, k, out.get(), out_labels.get(), nullptr, options);
        };
        expect_invalid(checks, "k = 0", [&] { call(0, {}); });
        expect_invalid(checks, "k = 2049", [&] { call(bits::max_select_k + 1, {}); });
        expect_invalid(checks, "block size 100", [&] { call(10, {.block_size = 100}); });
        expect_invalid(checks, "batch size 1000", [&] { call(10, {.batch_size = 1000}); });
        expect_invalid(checks, "more partitions than columns", [&] { call(10, {.partitions = 1001}); });
        expect_invalid(checks, "k too large for block size 128", [&] { call(2048, {.block_size = 128}); });
        expect_invalid(checks, "null output",
                       [&] { bits::select(in.get(), nullptr, 1, 1000, 10, nullptr, out_labels.get()); });
        gpu_test::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    }

    return checks.finish("test_select");
}
