#ifndef BITS_DEVICE_HPP_
#define BITS_DEVICE_HPP_

#include <cstddef>

// the same declaration as in <cuda_runtime.h>, so that the headers of this library do not need CUDA
typedef struct CUstream_st* cudaStream_t;

namespace bits
{

/** GPU characteristics that the default parameters adapt to.
 *
 * `query_device()` fills them in from the CUDA runtime. They can also be written by hand to see
 * which parameters the library would choose on another GPU.
 */
struct device_info
{
    /** CUDA device ordinal (-1 if the structure does not describe an installed device).
     */
    int ordinal = -1;
    int compute_major = 0;
    int compute_minor = 0;
    /** Number of streaming multiprocessors (SMs).
     */
    int sm_count = 0;
    /** Limits of one SM: resident threads, resident thread blocks, registers and shared memory.
     */
    int max_threads_per_sm = 0;
    int max_blocks_per_sm = 0;
    int regs_per_sm = 0;
    std::size_t shared_mem_per_sm = 0;
    /** Shared memory a thread block gets without asking, in bytes.
     */
    std::size_t shared_mem_per_block = 0;
    /** Size of the L2 cache in bytes.
     */
    std::size_t l2_cache_bytes = 0;
};

/** Characteristics of a CUDA device.
 *
 * @param ordinal CUDA device ordinal; a negative value means the current device of the calling
 * thread.
 * @throws std::runtime_error if the CUDA runtime reports an error.
 */
device_info query_device(int ordinal = -1);

} // namespace bits

#endif // BITS_DEVICE_HPP_
