#ifndef BITS_DETAIL_SELECT_VARIANT_HPP_
#define BITS_DETAIL_SELECT_VARIANT_HPP_

#include <cstddef>
#include <cstdint>
#include <span>

#include <cuda_runtime.h>

namespace bits::detail
{

/** Arguments of the bits kernel.
 */
struct select_args
{
    // input matrix: rows of `cols` values, `in_pitch` values between the starts of two rows
    const float* in;
    // labels of the input values (same shape as `in`) or nullptr to use column indices
    const std::int32_t* in_label;
    std::size_t in_pitch;
    std::size_t cols;
    // output: one row of `k` values and labels per (row, partition)
    float* out;
    std::int32_t* out_label;
    std::size_t k;
    // number of thread blocks per row and the number of columns each of them selects from
    std::size_t partitions;
    std::size_t partition_size;
};

/** A compiled instance of the bits kernel.
 */
struct select_kernel_variant
{
    bool largest;
    bool prefetch;
    int block_size;
    int batch_size;
    int items_per_thread;

    cudaError_t (*launch)(const select_args& args, unsigned grid, cudaStream_t stream);
    // registers and stack bytes per thread and the number of thread blocks that fit on an SM of
    // the current device
    cudaError_t (*occupancy)(int* registers, int* stack_bytes, int* blocks_per_sm);
};

} // namespace bits::detail

#endif // BITS_DETAIL_SELECT_VARIANT_HPP_
