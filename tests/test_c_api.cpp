// The C interface: the same results as a CPU reference and errors reported as codes.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "bits/c_api.h"

#include "gpu_test.hpp"

int main()
{
    using gpu_test::device_array;
    gpu_test::checker checks;

    // --- bits_select -----------------------------------------------------------------------------
    {
        constexpr std::size_t rows = 11, cols = 30011, k = 37;
        const auto values = gpu_test::uniform_values(rows * cols, 3);
        const device_array<float> in{values};
        const device_array<float> out{rows * k};
        const device_array<std::int32_t> out_labels{rows * k};

        for (const int largest : {0, 1})
        {
            const int status =
                bits_select(in.get(), nullptr, rows, cols, k, largest, out.get(), out_labels.get(), nullptr, 0, 0, 0);
            checks.expect(status == BITS_SUCCESS, "bits_select succeeds");
            gpu_test::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

            const auto got = out.download();
            const auto got_labels = out_labels.download();
            bool ok = true;
            for (std::size_t row = 0; row < rows; ++row)
            {
                std::vector<float> expected(values.begin() + row * cols, values.begin() + (row + 1) * cols);
                std::sort(expected.begin(), expected.end());
                if (largest)
                {
                    std::reverse(expected.begin(), expected.end());
                }
                for (std::size_t i = 0; i < k; ++i)
                {
                    ok &=
                        got[row * k + i] == expected[i] && values[row * cols + got_labels[row * k + i]] == expected[i];
                }
            }
            checks.expect(ok, largest ? "bits_select: largest" : "bits_select: smallest");
        }

        int block_size = 0, batch_size = 0, partitions = 0;
        checks.expect(bits_select_default_params(rows, cols, k, 0, &block_size, &batch_size, &partitions) ==
                              BITS_SUCCESS &&
                          block_size > 0 && batch_size > 0 && partitions > 0,
                      "bits_select_default_params");

        checks.expect(bits_select(in.get(), nullptr, rows, cols, bits_max_select_k() + 1, 0, out.get(),
                                  out_labels.get(), nullptr, 0, 0, 0) == BITS_INVALID_ARGUMENT &&
                          std::strlen(bits_last_error()) != 0,
                      "bits_select reports an unsupported k");
    }

    // --- bits_fused_knn and bits_transpose ----------------------------------------------------------
    {
        constexpr std::size_t dim = 3, num_queries = 200, num_points = 7001, k = 5;
        const auto queries = gpu_test::uniform_values(num_queries * dim, 8);
        const auto points = gpu_test::uniform_values(num_points * dim, 9);
        const device_array<float> queries_rows{queries};
        const device_array<float> points_rows{points};
        const device_array<float> queries_dims{queries.size()};
        const device_array<float> points_dims{points.size()};
        const device_array<float> out_dist{num_queries * k};
        const device_array<std::int32_t> out_label{num_queries * k};

        int status = bits_transpose(queries_rows.get(), queries_dims.get(), num_queries, dim, nullptr);
        status |= bits_transpose(points_rows.get(), points_dims.get(), num_points, dim, nullptr);
        status |= bits_fused_knn(queries_dims.get(), points_dims.get(), dim, num_queries, num_points, k, 0,
                                 out_dist.get(), out_label.get(), nullptr);
        checks.expect(status == BITS_SUCCESS, "bits_transpose and bits_fused_knn succeed");
        gpu_test::check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize");

        const auto got_dist = out_dist.download();
        const auto got_label = out_label.download();
        bool ok = true;
        std::vector<double> exact(num_points);
        for (std::size_t q = 0; q < num_queries; ++q)
        {
            for (std::size_t i = 0; i < num_points; ++i)
            {
                exact[i] = 0;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    const double diff = static_cast<double>(queries[q * dim + d]) - points[i * dim + d];
                    exact[i] += diff * diff;
                }
            }
            auto sorted = exact;
            std::partial_sort(sorted.begin(), sorted.begin() + k, sorted.end());
            for (std::size_t i = 0; i < k; ++i)
            {
                const auto label = got_label[q * k + i];
                ok &= label >= 0 && static_cast<std::size_t>(label) < num_points &&
                      std::abs(exact[label] - sorted[i]) < 1e-4 && std::abs(got_dist[q * k + i] - sorted[i]) < 1e-4;
            }
        }
        checks.expect(ok, "bits_fused_knn: neighbors and distances");

        int params[5] = {};
        checks.expect(bits_fused_default_params(num_queries, num_points, dim, k, &params[0], &params[1], &params[2],
                                                &params[3], &params[4]) == BITS_SUCCESS &&
                          params[0] > 0 && params[3] * params[4] <= static_cast<int>(dim),
                      "bits_fused_default_params");
        checks.expect(bits_fused_knn(queries_dims.get(), points_dims.get(), 0, num_queries, num_points, k, 0,
                                     out_dist.get(), out_label.get(), nullptr) == BITS_INVALID_ARGUMENT,
                      "bits_fused_knn reports dimension 0");
    }

    return checks.finish("test_c_api");
}
