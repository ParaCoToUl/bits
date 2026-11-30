#ifndef BITS_DETAIL_COMMON_HPP_
#define BITS_DETAIL_COMMON_HPP_

#include <stdexcept>
#include <string>

#include <cuda_runtime.h>

namespace bits::detail
{

/** Throw std::runtime_error if @p status is an error.
 */
inline void check(cudaError_t status, const char* what)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error{std::string{"bits: "} + what + ": " + cudaGetErrorName(status) + " (" +
                                 cudaGetErrorString(status) + ")"};
    }
}

/** The CUDA device ordinal of the calling thread.
 */
inline int current_device()
{
    int ordinal = 0;
    check(cudaGetDevice(&ordinal), "cudaGetDevice");
    return ordinal;
}

} // namespace bits::detail

#endif // BITS_DETAIL_COMMON_HPP_
