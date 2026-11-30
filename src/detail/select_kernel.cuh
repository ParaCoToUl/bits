// The bits (bitonic select) kernel: one thread block finds the top k of one row, or of one
// partition of a row. Adapted from include/bits/topk/singlepass/detail/bits_kernel.cuh of the
// replication package of the bits paper (https://github.com/jiriklepl/bits-knn-jpdc2024).
#ifndef BITS_DETAIL_SELECT_KERNEL_CUH_
#define BITS_DETAIL_SELECT_KERNEL_CUH_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include <cuda_runtime.h>

#include "detail/bitonic_sort.cuh"
#include "detail/select_variant.hpp"

namespace bits::detail
{

/** Prefetch the cache line containing @p ptr to L2.
 */
template <typename T>
__device__ __forceinline__ void prefetch_l2(const T* ptr)
{
    asm volatile("prefetch.global.L2 [%0];" ::"l"(ptr));
}

/** Ordering of the selected values: the k smallest (ascending) or the k largest (descending).
 */
template <bool LARGEST>
struct select_ordering
{
    // order of the top k list and of the buffer that is merged into it
    static constexpr order_t TOPK_ORDER = LARGEST ? order_t::descending : order_t::ascending;
    static constexpr order_t BUFFER_ORDER = LARGEST ? order_t::ascending : order_t::descending;

    /** Value that never enters the top k.
     */
    static constexpr __device__ __forceinline__ float sentinel() noexcept
    {
        return LARGEST ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
    }

    /** True if @p lhs is strictly better than @p rhs
     */
    static constexpr __device__ __forceinline__ bool better(float lhs, float rhs) noexcept
    {
        return LARGEST ? lhs > rhs : lhs < rhs;
    }
};

/** Broadcast the kth value of a sorted, block-wide register array @p topk
 */
template <std::size_t BLOCK_SIZE, std::size_t ITEMS_PER_THREAD>
__device__ __forceinline__ float select_broadcast_radius(float (&topk)[ITEMS_PER_THREAD], std::size_t k)
{
    __shared__ float radius;

#pragma unroll
    for (std::size_t i = 0; i < ITEMS_PER_THREAD; ++i)
    {
        const auto element_idx = threadIdx.x * ITEMS_PER_THREAD + i;
        if (element_idx == k - 1)
        {
            radius = topk[i];
        }
    }

    __syncthreads();

    return radius;
}

/** Buffer with value/label pairs in shared memory.
 *
 * Values are inserted in two steps: allocate a slot (`alloc()`), then write the value to it.
 *
 * @tparam LARGEST select the largest values instead of the smallest.
 * @tparam BUFFER_SIZE number of pairs that fit into the buffer.
 * @tparam BLOCK_SIZE number of threads in each thread block.
 */
template <bool LARGEST, std::size_t BUFFER_SIZE, std::size_t BLOCK_SIZE>
struct select_buffer
{
    using ordering = select_ordering<LARGEST>;

    float value[BUFFER_SIZE];
    std::int32_t label[BUFFER_SIZE];

    /** Number of allocated slots. It can exceed `BUFFER_SIZE`: the first `BUFFER_SIZE` values are
     * then merged with the top k list and the rest is inserted afterwards.
     */
    std::int32_t size;

    /** Allocate a slot for every value in @p batch that is better than @p radius
     */
    template <std::size_t ITEMS_PER_THREAD>
    __device__ __forceinline__ void alloc(std::int32_t (&buffer_pos)[ITEMS_PER_THREAD],
                                          float (&batch)[ITEMS_PER_THREAD], float radius)
    {
#pragma unroll
        for (std::size_t i = 0; i < ITEMS_PER_THREAD; ++i)
        {
            buffer_pos[i] = ordering::better(batch[i], radius) ? atomicAdd(&size, 1) : -1;
        }
    }

    /** Merge the buffer into the top k list (a sorted, block-wide register array).
     *
     * The buffer is sorted in the opposite order of the top k list, a Bitonic separator then
     * leaves the better half in the top k list, which is a Bitonic sequence and is sorted by a
     * logarithmic number of separator layers.
     *
     * @param limit number of valid values in the buffer (`BUFFER_SIZE` if it overflowed).
     */
    template <std::size_t ITEMS_PER_THREAD, typename Limit = std::integral_constant<std::size_t, BUFFER_SIZE>>
    __device__ __forceinline__ void merge(float (&topk_value)[ITEMS_PER_THREAD],
                                          std::int32_t (&topk_label)[ITEMS_PER_THREAD], Limit limit = {})
    {
        static_assert(BUFFER_SIZE == ITEMS_PER_THREAD * BLOCK_SIZE);

        float tmp_value[ITEMS_PER_THREAD];
        std::int32_t tmp_label[ITEMS_PER_THREAD];

        // load the buffer to registers
#pragma unroll
        for (std::size_t i = 0; i < ITEMS_PER_THREAD; ++i)
        {
            const auto idx = i * BLOCK_SIZE + threadIdx.x;

            tmp_value[i] = ordering::sentinel();
            tmp_label[i] = -1;
            __builtin_assume(idx < BUFFER_SIZE);
            if (idx < limit)
            {
                tmp_value[i] = value[idx];
                tmp_label[i] = label[idx];
            }
        }

        __syncthreads();

        block_sort<1, BLOCK_SIZE, BUFFER_SIZE, ITEMS_PER_THREAD, ordering::BUFFER_ORDER>(tmp_value, tmp_label, value,
                                                                                         label);

        // parallel split to the better and the worse halves (reversed Bitonic separator stage)
#pragma unroll
        for (std::size_t i = 0; i < ITEMS_PER_THREAD; ++i)
        {
            if (ordering::better(tmp_value[i], topk_value[i]))
            {
                topk_value[i] = tmp_value[i];
                topk_label[i] = tmp_label[i];
            }
        }

        block_sort_bitonic<BUFFER_SIZE / 2, BLOCK_SIZE, BUFFER_SIZE, ITEMS_PER_THREAD, ordering::TOPK_ORDER>(
            topk_value, topk_label, value, label);

        if (threadIdx.x == 0)
        {
            size -= static_cast<std::int32_t>(BUFFER_SIZE);
        }

        __syncthreads();
    }
};

/** Load the next batch of a row (and prefetch the batch after it).
 *
 * @param in the row (or its partition), @p count values.
 * @param in_label labels of the values or nullptr to use `label_offset + position`.
 * @param i position of the first value loaded by this thread.
 */
template <bool LARGEST, bool PREFETCH, std::size_t BLOCK_SIZE, std::size_t BATCH_SIZE>
__device__ __forceinline__ void select_load_batch(float (&batch)[BATCH_SIZE], std::int32_t (&batch_label)[BATCH_SIZE],
                                                  const float* in, const std::int32_t* in_label, std::size_t count,
                                                  std::size_t i, std::int32_t label_offset)
{
#pragma unroll
    for (std::size_t j = 0; j < BATCH_SIZE; ++j)
    {
        batch[j] = select_ordering<LARGEST>::sentinel();
        batch_label[j] = -1;

        const auto idx = i + j * BLOCK_SIZE;
        if (idx < count)
        {
            batch[j] = in[idx];
            batch_label[j] = !in_label ? idx + label_offset : in_label[idx];
        }
    }

    if constexpr (PREFETCH)
    {
#pragma unroll
        for (std::size_t j = 0; j < BATCH_SIZE; ++j)
        {
            const auto idx = i + BATCH_SIZE * BLOCK_SIZE + j * BLOCK_SIZE;
            if (idx < count)
            {
                prefetch_l2(in + idx);
            }
        }
    }
}

/** Write a batch to its allocated buffer slots.
 *
 * @return true if a slot was beyond the buffer, i.e., the buffer has to be merged and the
 * remaining values inserted again.
 */
template <bool LARGEST, std::size_t BLOCK_SIZE, std::size_t BATCH_SIZE, std::size_t BUFFER_SIZE>
__device__ __forceinline__ bool select_insert_batch(float (&batch)[BATCH_SIZE], std::int32_t (&batch_label)[BATCH_SIZE],
                                                    select_buffer<LARGEST, BUFFER_SIZE, BLOCK_SIZE>& buffer,
                                                    std::int32_t (&buffer_pos)[BATCH_SIZE])
{
    bool overflown = false;

#pragma unroll
    for (std::size_t j = 0; j < BATCH_SIZE; ++j)
    {
        // a negative position means that the value is not inserted
        if (0 <= buffer_pos[j] && buffer_pos[j] < static_cast<std::int32_t>(BUFFER_SIZE))
        {
            buffer.value[buffer_pos[j]] = batch[j];
            buffer.label[buffer_pos[j]] = batch_label[j];
        }

        overflown |= buffer_pos[j] >= static_cast<std::int32_t>(BUFFER_SIZE);
        buffer_pos[j] -= BUFFER_SIZE;
    }

    return __syncthreads_or(overflown);
}

/** Bitonic select: thread block `b` selects the top k of partition `b % partitions` of row
 * `b / partitions`.
 *
 * @tparam LARGEST select the largest values instead of the smallest.
 * @tparam PREFETCH prefetch the next batch to L2.
 * @tparam BLOCK_SIZE number of threads in a thread block.
 * @tparam BATCH_SIZE number of values each thread loads in an iteration.
 * @tparam ITEMS_PER_THREAD the top k list has `BLOCK_SIZE * ITEMS_PER_THREAD` values (>= k).
 */
template <bool LARGEST, bool PREFETCH, std::size_t BLOCK_SIZE, std::size_t BATCH_SIZE, std::size_t ITEMS_PER_THREAD>
__global__ void __launch_bounds__(BLOCK_SIZE) select_kernel(select_args args)
{
    using ordering = select_ordering<LARGEST>;

    constexpr std::size_t BUFFER_SIZE = BLOCK_SIZE * ITEMS_PER_THREAD;

    // this block's slice of its row
    const std::size_t row = blockIdx.x / args.partitions;
    std::size_t start = (blockIdx.x % args.partitions) * args.partition_size;
    // partitions are ceil-sized, so the last ones can be short or empty
    start = start < args.cols ? start : args.cols;
    std::size_t count = args.cols - start;
    count = count < args.partition_size ? count : args.partition_size;

    const float* const in = args.in + row * args.in_pitch + start;
    const std::int32_t* const in_label = args.in_label ? args.in_label + row * args.in_pitch + start : nullptr;
    const auto label_offset = static_cast<std::int32_t>(start);

    __shared__ select_buffer<LARGEST, BUFFER_SIZE, BLOCK_SIZE> buffer;

    buffer.size = 0;

    // the top k list
    float topk_value[ITEMS_PER_THREAD];
    std::int32_t topk_label[ITEMS_PER_THREAD];

// load the first block
#pragma unroll
    for (std::size_t i = 0; i < ITEMS_PER_THREAD; ++i)
    {
        const auto idx = threadIdx.x + i * BLOCK_SIZE;
        topk_label[i] = -1;
        topk_value[i] = ordering::sentinel();

        if (idx < count)
        {
            topk_value[i] = in[idx];
            topk_label[i] = !in_label ? idx + label_offset : in_label[idx];
        }
    }

    block_sort<1, BLOCK_SIZE, BUFFER_SIZE, ITEMS_PER_THREAD, ordering::TOPK_ORDER>(topk_value, topk_label, buffer.value,
                                                                                   buffer.label);

    // the kth value found so far
    auto radius = select_broadcast_radius<BLOCK_SIZE>(topk_value, args.k);

    // while at least one thread in the block reads a value in the next iteration
    for (auto i = BUFFER_SIZE + threadIdx.x; i < count + threadIdx.x; i += BATCH_SIZE * BLOCK_SIZE)
    {
        float batch[BATCH_SIZE];
        std::int32_t batch_label[BATCH_SIZE];

        select_load_batch<LARGEST, PREFETCH, BLOCK_SIZE, BATCH_SIZE>(batch, batch_label, in, in_label, count, i,
                                                                     label_offset);

        // allocate buffer slots for the loaded values that are better than the radius
        std::int32_t buffer_pos[BATCH_SIZE];
        buffer.alloc(buffer_pos, batch, radius);

        // fill the buffer; whenever it is full, merge it into the top k list
        while (
            select_insert_batch<LARGEST, BLOCK_SIZE, BATCH_SIZE, BUFFER_SIZE>(batch, batch_label, buffer, buffer_pos))
        {
            buffer.merge(topk_value, topk_label);
            radius = select_broadcast_radius<BLOCK_SIZE>(topk_value, args.k);
        }
    }

    buffer.merge(topk_value, topk_label, buffer.size);

    float* const out = args.out + blockIdx.x * args.k;
    std::int32_t* const out_label = args.out_label + blockIdx.x * args.k;

#pragma unroll
    for (std::size_t i = 0; i < ITEMS_PER_THREAD; ++i)
    {
        const std::size_t idx = threadIdx.x * ITEMS_PER_THREAD + i;

        if (idx < args.k)
        {
            out[idx] = topk_value[i];
            out_label[idx] = topk_label[i];
        }
    }
}

template <bool LARGEST, bool PREFETCH, std::size_t BLOCK_SIZE, std::size_t BATCH_SIZE, std::size_t ITEMS_PER_THREAD>
cudaError_t select_launch(const select_args& args, unsigned grid, cudaStream_t stream)
{
    select_kernel<LARGEST, PREFETCH, BLOCK_SIZE, BATCH_SIZE, ITEMS_PER_THREAD><<<grid, BLOCK_SIZE, 0, stream>>>(args);
    return cudaGetLastError();
}

template <bool LARGEST, bool PREFETCH, std::size_t BLOCK_SIZE, std::size_t BATCH_SIZE, std::size_t ITEMS_PER_THREAD>
cudaError_t select_occupancy(int* registers, int* stack_bytes, int* blocks_per_sm)
{
    const auto kernel = select_kernel<LARGEST, PREFETCH, BLOCK_SIZE, BATCH_SIZE, ITEMS_PER_THREAD>;

    cudaFuncAttributes attributes;
    if (const auto status = cudaFuncGetAttributes(&attributes, kernel); status != cudaSuccess)
    {
        return status;
    }
    *registers = attributes.numRegs;
    *stack_bytes = static_cast<int>(attributes.localSizeBytes);
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_sm, kernel, BLOCK_SIZE, 0);
}

template <bool LARGEST, bool PREFETCH, std::size_t BLOCK_SIZE, std::size_t BATCH_SIZE, std::size_t ITEMS_PER_THREAD>
constexpr select_kernel_variant make_select_variant()
{
    return {.largest = LARGEST,
            .prefetch = PREFETCH,
            .block_size = BLOCK_SIZE,
            .batch_size = BATCH_SIZE,
            .items_per_thread = ITEMS_PER_THREAD,
            .launch = select_launch<LARGEST, PREFETCH, BLOCK_SIZE, BATCH_SIZE, ITEMS_PER_THREAD>,
            .occupancy = select_occupancy<LARGEST, PREFETCH, BLOCK_SIZE, BATCH_SIZE, ITEMS_PER_THREAD>};
}

} // namespace bits::detail

#endif // BITS_DETAIL_SELECT_KERNEL_CUH_
