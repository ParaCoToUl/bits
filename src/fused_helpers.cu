#include <cstddef>

#include <cuda_runtime.h>

#include "detail/fused_helpers.hpp"

namespace bits::detail
{

namespace
{

constexpr unsigned HELPER_BLOCK_SIZE = 256;

// one thread per query
__global__ void add_query_norms_kernel(float* out_dist, const float* queries, std::size_t dim, std::size_t num_queries,
                                       std::size_t k)
{
    const auto query = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (query >= num_queries)
    {
        return;
    }

    float norm = 0;
    for (std::size_t d = 0; d < dim; ++d)
    {
        const float value = queries[d * num_queries + query];
        norm += value * value;
    }

    float* const row = out_dist + query * k;
    for (std::size_t i = 0; i < k; ++i)
    {
        // rounding can make the distance of (nearly) identical vectors negative
        row[i] = fmaxf(row[i] + norm, 0.0f);
    }
}

// one thread per row of the input
__global__ void transpose_kernel(const float* in, float* out, std::size_t rows, std::size_t cols)
{
    const auto row = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (row >= rows)
    {
        return;
    }

    for (std::size_t col = 0; col < cols; ++col)
    {
        out[col * rows + row] = in[row * cols + col];
    }
}

unsigned grid_for(std::size_t count)
{
    return static_cast<unsigned>((count + HELPER_BLOCK_SIZE - 1) / HELPER_BLOCK_SIZE);
}

} // namespace

cudaError_t launch_add_query_norms(float* out_dist, const float* queries, std::size_t dim, std::size_t num_queries,
                                   std::size_t k, cudaStream_t stream)
{
    add_query_norms_kernel<<<grid_for(num_queries), HELPER_BLOCK_SIZE, 0, stream>>>(out_dist, queries, dim, num_queries,
                                                                                    k);
    return cudaGetLastError();
}

cudaError_t launch_transpose(const float* in, float* out, std::size_t rows, std::size_t cols, cudaStream_t stream)
{
    transpose_kernel<<<grid_for(rows), HELPER_BLOCK_SIZE, 0, stream>>>(in, out, rows, cols);
    return cudaGetLastError();
}

} // namespace bits::detail
