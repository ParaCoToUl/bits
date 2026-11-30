#ifndef BITS_DETAIL_FUSED_VARIANT_HPP_
#define BITS_DETAIL_FUSED_VARIANT_HPP_

#include <cstddef>
#include <cstdint>
#include <span>

#include <cuda_runtime.h>

namespace bits::detail
{

/** Arguments of the bits-fused kernel.
 */
struct fused_args
{
    // query vectors, one contiguous array per dimension: queries[d * num_queries + i]
    const float* queries;
    // points, one contiguous array per dimension: points[d * num_points + i]
    const float* points;
    std::int32_t dim;
    std::int32_t num_queries;
    std::int32_t num_points;
    std::int32_t k;
    // output: `k` distances and labels per query
    float* out_dist;
    std::int32_t* out_label;
};

/** A compiled instance of the bits-fused kernel.
 */
struct fused_kernel_variant
{
    int query_threads;
    int query_regs;
    int point_regs;
    int dim_regs;
    int dim_mult;
    int max_k;
    // dynamic shared memory of a thread block
    std::size_t shared_bytes;

    cudaError_t (*launch)(const fused_args& args, cudaStream_t stream);
    // registers per thread and the number of thread blocks that fit on an SM of the current device;
    // also raises the kernel's shared memory limit when it needs more than the default.
    cudaError_t (*prepare)(std::size_t default_shared_limit, int* registers, int* blocks_per_sm);
};

} // namespace bits::detail

#endif // BITS_DETAIL_FUSED_VARIANT_HPP_
