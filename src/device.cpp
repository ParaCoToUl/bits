#include <map>
#include <mutex>

#include <cuda_runtime.h>

#include "bits/device.hpp"

#include "detail/common.hpp"

namespace bits
{

device_info query_device(int ordinal)
{
    static std::mutex mutex;
    static std::map<int, device_info> cache;

    if (ordinal < 0)
    {
        ordinal = detail::current_device();
    }

    const std::lock_guard lock{mutex};
    if (const auto it = cache.find(ordinal); it != cache.end())
    {
        return it->second;
    }

    cudaDeviceProp prop;
    detail::check(cudaGetDeviceProperties(&prop, ordinal), "cudaGetDeviceProperties");

    device_info info;
    info.ordinal = ordinal;
    info.compute_major = prop.major;
    info.compute_minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.max_threads_per_sm = prop.maxThreadsPerMultiProcessor;
    info.max_blocks_per_sm = prop.maxBlocksPerMultiProcessor;
    info.regs_per_sm = prop.regsPerMultiprocessor;
    info.shared_mem_per_sm = prop.sharedMemPerMultiprocessor;
    info.shared_mem_per_block = prop.sharedMemPerBlock;
    info.l2_cache_bytes = static_cast<std::size_t>(prop.l2CacheSize);

    cache.emplace(ordinal, info);
    return info;
}

} // namespace bits
