// Using the bits library from another project: the top k of the rows of a matrix (bits::select)
// and the k nearest neighbors in three dimensions (bits::fused_knn). Both results are compared
// with a computation on the CPU, so the program also serves as a quick check of an installation.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>

#include <bits/bits.hpp>

namespace
{

void check(cudaError_t status)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error{cudaGetErrorString(status)};
    }
}

/** Device memory for `size` values of type T; the library works on device pointers.
 */
template <class T>
class device_array
{
public:
    explicit device_array(std::size_t size) : size_(size) { check(cudaMalloc(&data_, size * sizeof(T))); }

    explicit device_array(const std::vector<T>& values) : device_array(values.size())
    {
        check(cudaMemcpy(data_, values.data(), size_ * sizeof(T), cudaMemcpyHostToDevice));
    }

    device_array(const device_array&) = delete;
    device_array& operator=(const device_array&) = delete;

    ~device_array() { cudaFree(data_); }

    T* get() const { return static_cast<T*>(data_); }

    /** Copy the values to the host. This also waits for the kernels that produce them.
     */
    std::vector<T> download() const
    {
        std::vector<T> values(size_);
        check(cudaMemcpy(values.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
        return values;
    }

private:
    void* data_ = nullptr;
    std::size_t size_;
};

std::vector<float> random_values(std::size_t count, unsigned seed)
{
    std::mt19937 generator{seed};
    std::uniform_real_distribution<float> distribution{0.0f, 1.0f};
    std::vector<float> values(count);
    for (auto& value : values)
    {
        value = distribution(generator);
    }
    return values;
}

/** The 5 smallest values of every row of a 4 x 1,000,000 matrix.
 */
bool select_example()
{
    constexpr std::size_t rows = 4, cols = 1'000'000, k = 5;
    const auto values = random_values(rows * cols, 1);

    const device_array<float> matrix{values};
    const device_array<float> top_values{rows * k};
    const device_array<std::int32_t> top_columns{rows * k};

    // nullptr: label the values with their column indices
    bits::select(matrix.get(), nullptr, rows, cols, k, top_values.get(), top_columns.get());

    const auto result = top_values.download();
    const auto columns = top_columns.download();
    std::printf("select: the %zu smallest of row 0:", k);
    for (std::size_t i = 0; i < k; ++i)
    {
        std::printf(" %.3g (column %d)", result[i], columns[i]);
    }
    std::printf("\n");

    bool correct = true;
    for (std::size_t row = 0; row < rows; ++row)
    {
        std::vector<float> expected(values.begin() + row * cols, values.begin() + (row + 1) * cols);
        std::partial_sort(expected.begin(), expected.begin() + k, expected.end());
        for (std::size_t i = 0; i < k; ++i)
        {
            correct &= result[row * k + i] == expected[i] && values[row * cols + columns[row * k + i]] == expected[i];
        }
    }
    return correct;
}

/** The 4 nearest of 100,000 points in 3D for each of 1,000 queries.
 */
bool knn_example()
{
    constexpr std::size_t dim = 3, num_points = 100'000, num_queries = 1'000, k = 4;
    // the usual layout: one vector after another (x0 y0 z0 x1 y1 z1 ...)
    const auto point_values = random_values(num_points * dim, 2);
    const auto query_values = random_values(num_queries * dim, 3);

    // fused_knn() wants one array per dimension (x0 x1 ... y0 y1 ... z0 z1 ...)
    const device_array<float> points_rows{point_values}, queries_rows{query_values};
    const device_array<float> points{num_points * dim}, queries{num_queries * dim};
    bits::transpose(points_rows.get(), points.get(), num_points, dim);
    bits::transpose(queries_rows.get(), queries.get(), num_queries, dim);

    const device_array<float> distances{num_queries * k};
    const device_array<std::int32_t> neighbors{num_queries * k};
    bits::fused_knn(queries.get(), points.get(), dim, num_queries, num_points, k, distances.get(), neighbors.get());

    const auto result = distances.download();
    const auto indices = neighbors.download();
    std::printf("fused_knn: the %zu nearest points of query 0:", k);
    for (std::size_t i = 0; i < k; ++i)
    {
        std::printf(" %d (squared distance %.3g)", indices[i], result[i]);
    }
    std::printf("\n");

    // brute force on the CPU; the distances agree up to rounding
    bool correct = true;
    std::vector<float> expected(num_points);
    for (std::size_t query = 0; query < num_queries; ++query)
    {
        for (std::size_t point = 0; point < num_points; ++point)
        {
            float distance = 0;
            for (std::size_t d = 0; d < dim; ++d)
            {
                const float difference = query_values[query * dim + d] - point_values[point * dim + d];
                distance += difference * difference;
            }
            expected[point] = distance;
        }
        for (std::size_t i = 0; i < k; ++i)
        {
            const auto neighbor = indices[query * k + i];
            correct &= neighbor >= 0 && static_cast<std::size_t>(neighbor) < num_points &&
                       std::abs(expected[neighbor] - result[query * k + i]) < 1e-5f;
        }
        std::partial_sort(expected.begin(), expected.begin() + k, expected.end());
        for (std::size_t i = 0; i < k; ++i)
        {
            correct &= std::abs(expected[i] - result[query * k + i]) < 1e-5f;
        }
    }
    return correct;
}

} // namespace

int main()
{
    try
    {
        const bool correct = select_example() & knn_example();
        std::printf("%s\n", correct ? "Both results match the CPU." : "MISMATCH with the CPU results.");
        return correct ? 0 : 1;
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}
