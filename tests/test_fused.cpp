// bits::fused_knn() against a brute-force search in double precision.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

struct problem
{
    std::size_t dim;
    std::size_t num_queries;
    std::size_t num_points;
    std::size_t k;
    bits::fused_distance distance = bits::fused_distance::squared_l2;
    bits::fused_params params{};

    std::string describe() const
    {
        return "dim=" + std::to_string(dim) + " queries=" + std::to_string(num_queries) +
               " points=" + std::to_string(num_points) + " k=" + std::to_string(k) +
               (distance == bits::fused_distance::partial_l2 ? " partial" : "") +
               " params=" + std::to_string(params.query_threads) + "x" + std::to_string(params.query_regs) + "/" +
               std::to_string(params.point_regs) + "/" + std::to_string(params.dim_regs) + "x" +
               std::to_string(params.dim_mult);
    }
};

double squared_norm(const float* vector, std::size_t dim)
{
    double norm = 0;
    for (std::size_t d = 0; d < dim; ++d)
    {
        norm += static_cast<double>(vector[d]) * vector[d];
    }
    return norm;
}

void run(const problem& p, gpu_test::checker& checks)
{
    // vectors one after another on the host, transposed on the device
    const auto queries = gpu_test::uniform_values(p.num_queries * p.dim, 5 + p.dim + p.k);
    const auto points = gpu_test::uniform_values(p.num_points * p.dim, 77 + p.num_points);

    const device_array<float> queries_rows{queries};
    const device_array<float> points_rows{points};
    const device_array<float> queries_dims{queries.size()};
    const device_array<float> points_dims{points.size()};
    bits::transpose(queries_rows.get(), queries_dims.get(), p.num_queries, p.dim);
    bits::transpose(points_rows.get(), points_dims.get(), p.num_points, p.dim);

    const device_array<float> out_dist{p.num_queries * p.k};
    const device_array<std::int32_t> out_label{p.num_queries * p.k};

    bits::fused_options options;
    options.distance = p.distance;
    options.params = p.params;
    bits::fused_knn(queries_dims.get(), points_dims.get(), p.dim, p.num_queries, p.num_points, p.k, out_dist.get(),
                    out_label.get(), nullptr, options);
    gpu_test::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

    const auto got_dist = out_dist.download();
    const auto got_label = out_label.download();

    const auto valid = std::min(p.k, p.num_points);
    bool distances_ok = true;
    bool neighbors_ok = true;
    bool sorted_ok = true;
    bool padding_ok = true;
    std::vector<double> exact(p.num_points);
    std::vector<double> sorted(p.num_points);
    for (std::size_t q = 0; q < p.num_queries; ++q)
    {
        const float* const query = queries.data() + q * p.dim;
        const double query_norm = squared_norm(query, p.dim);
        double max_point_norm = 0;
        for (std::size_t i = 0; i < p.num_points; ++i)
        {
            const float* const point = points.data() + i * p.dim;
            double dist = 0;
            for (std::size_t d = 0; d < p.dim; ++d)
            {
                const double diff = static_cast<double>(query[d]) - point[d];
                dist += diff * diff;
            }
            exact[i] = dist;
            max_point_norm = std::max(max_point_norm, squared_norm(point, p.dim));
        }
        sorted = exact;
        std::partial_sort(sorted.begin(), sorted.begin() + valid, sorted.end());

        // single precision evaluates |p|^2 - 2<q, p> + |q|^2 with an error relative to the norms
        const double tolerance = 1e-5 * (query_norm + max_point_norm) + 1e-6;
        std::set<std::int32_t> seen;
        for (std::size_t i = 0; i < p.k; ++i)
        {
            const auto dist = got_dist[q * p.k + i];
            const auto label = got_label[q * p.k + i];
            if (i >= valid)
            {
                padding_ok &= std::isinf(dist) && dist > 0 && label == -1;
                continue;
            }
            if (label < 0 || static_cast<std::size_t>(label) >= p.num_points || !seen.insert(label).second)
            {
                neighbors_ok = false;
                continue;
            }
            const double reported = p.distance == bits::fused_distance::partial_l2 ? dist + query_norm : dist;
            distances_ok &= std::abs(reported - exact[label]) <= tolerance;
            // a neighbor may only be replaced by a point at (nearly) the same distance
            neighbors_ok &= std::abs(exact[label] - sorted[i]) <= 2 * tolerance;
            sorted_ok &= i == 0 || got_dist[q * p.k + i - 1] <= dist;
        }
    }
    checks.expect(distances_ok, "distances: " + p.describe());
    checks.expect(neighbors_ok, "neighbors: " + p.describe());
    checks.expect(sorted_ok, "sorted: " + p.describe());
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

    // default parameters: dimensions around the tile sizes, k around the top k list sizes
    for (const std::size_t dim : {1, 2, 3, 4, 5, 8, 16, 33})
    {
        for (const std::size_t k : {1, 10, 16, 17, 100, 256})
        {
            run({.dim = dim, .num_queries = 300, .num_points = 5003, .k = k}, checks);
        }
    }

    // query counts around the tile sizes and enough queries for the larger tiles
    for (const std::size_t num_queries : {1, 3, 4, 5, 15, 16, 17, 1000, 20000})
    {
        for (const std::size_t k : {5, 128, 256})
        {
            run({.dim = 3, .num_queries = num_queries, .num_points = 3001, .k = k}, checks);
        }
    }

    // point counts around the window sizes, and fewer points than k
    for (const std::size_t num_points : {1, 7, 255, 256, 257, 1023, 1024, 1025, 2047, 2048, 2049})
    {
        for (const std::size_t k : {1, 16, 200})
        {
            run({.dim = 4, .num_queries = 37, .num_points = num_points, .k = k}, checks);
        }
    }

    run({.dim = 3, .num_queries = 2000, .num_points = 200003, .k = 10}, checks);
    run({.dim = 10, .num_queries = 2000, .num_points = 100003, .k = 100, .distance = bits::fused_distance::partial_l2},
        checks);

    // every compiled kernel instance
    for (const auto& variant : bits::fused_variants())
    {
        for (const std::size_t k : {std::size_t{1}, static_cast<std::size_t>(variant.max_k)})
        {
            run({.dim = 9, .num_queries = 133, .num_points = 4099, .k = k, .params = variant.params}, checks);
        }
    }

    // the defaults pick a tile of dimensions that fits the data
    for (const std::size_t dim : {1, 2, 3, 4, 100})
    {
        const auto params = bits::default_fused_params(1000, 1000, dim, 10);
        checks.expect(static_cast<std::size_t>(params.dim_regs * params.dim_mult) <= dim,
                      "tile of dimensions for dimension " + std::to_string(dim));
    }

    // unsupported arguments
    {
        const device_array<float> data{4096};
        const device_array<float> out_dist{4096};
        const device_array<std::int32_t> out_label{4096};
        const auto call = [&](std::size_t dim, std::size_t k, const bits::fused_params& params) {
            bits::fused_options options;
            options.params = params;
            bits::fused_knn(data.get(), data.get(), dim, 4, 4, k, out_dist.get(), out_label.get(), nullptr, options);
        };
        expect_invalid(checks, "k = 0", [&] { call(3, 0, {}); });
        expect_invalid(checks, "k = 257", [&] { call(3, bits::max_fused_k + 1, {}); });
        expect_invalid(checks, "dimension 0", [&] { call(0, 5, {}); });
        expect_invalid(checks, "parameters that are not compiled", [&] { call(3, 5, {3, 5, 7, 1, 1}); });
        expect_invalid(checks, "tile of 4 dimensions for 3 dimensions", [&] { call(3, 5, {1, 4, 8, 2, 2}); });
        gpu_test::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    }

    return checks.finish("test_fused");
}
