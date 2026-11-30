#ifndef BITS_FUSED_HPP_
#define BITS_FUSED_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "bits/device.hpp"

namespace bits
{

/** The largest k that `fused_knn()` supports.
 */
inline constexpr std::size_t max_fused_k = 256;

/** Parameters of the bits-fused kernel. Either all of them are zero ("choose for me") or they
 * name a compiled kernel instance (see `fused_variants()`).
 *
 * A thread block has 256 threads arranged as `query_threads` x `256 / query_threads`. Each thread
 * keeps `query_regs` x `point_regs` distances in registers, so a thread block handles
 * `query_threads * query_regs` queries at a time and scans the points in windows of
 * `256 / query_threads * point_regs`.
 */
struct fused_params
{
    int query_threads = 0;
    int query_regs = 0;
    int point_regs = 0;
    /** Dimensions are processed `dim_regs` at a time from tiles of `dim_regs * dim_mult`
     * dimensions in shared memory. The tile must not be larger than the dimension of the data.
     */
    int dim_regs = 0;
    int dim_mult = 0;
};

/** A kernel instance compiled into the library and how it fits the current GPU.
 */
struct fused_variant
{
    fused_params params;
    /** The largest k this instance can return (the size of its top k lists).
     */
    int max_k;
    /** Registers per thread, as compiled for the current GPU.
     */
    int registers;
    /** Thread blocks of this instance that fit on one SM at the same time.
     */
    int blocks_per_sm;
    /** Shared memory of a thread block in bytes.
     */
    std::size_t shared_bytes;
};

enum class fused_distance
{
    /** Squared Euclidean distances. */
    squared_l2,
    /** `|p|^2 - 2 <q, p>` for a query q and a point p: what the kernel computes. It orders the
     * points like the Euclidean distance; adding `|q|^2` gives the squared distance. */
    partial_l2
};

struct fused_options
{
    fused_distance distance = fused_distance::squared_l2;
    fused_params params{};
};

/** Kernel instances available on the current device.
 */
std::vector<fused_variant> fused_variants();

/** The parameters `fused_knn()` uses by default for a problem of the given shape.
 *
 * This overload is a pure function of its arguments. It needs no GPU, so it can answer what the
 * library would do on another device.
 *
 * @throws std::invalid_argument if no instance in @p variants handles @p k and @p dim.
 */
fused_params default_fused_params(std::size_t num_queries, std::size_t num_points, std::size_t dim, std::size_t k,
                                  const device_info& device, const std::vector<fused_variant>& variants);

/** The parameters `fused_knn()` uses by default on the current device.
 */
fused_params default_fused_params(std::size_t num_queries, std::size_t num_points, std::size_t dim, std::size_t k);

/** Find the k nearest points of every query (Euclidean distance) on the current CUDA device with
 * one kernel that computes the distances and selects the nearest ones (bits-fused).
 *
 * The kernel is meant for low dimensions (up to a few tens) and for many queries: a thread block
 * serves a fixed group of queries, so a call with few queries leaves most of the GPU idle.
 *
 * All pointers are device pointers. The kernels are enqueued on @p stream and the function returns
 * without waiting for them.
 *
 * Both inputs are stored one dimension after another (structure of arrays): coordinate `d` of
 * point `i` is `points[d * num_points + i]`. `transpose()` converts from the usual layout with
 * one vector after another.
 *
 * If there are fewer than @p k points, the missing distances are +infinity and their labels are
 * -1. The order of points at equal distances is unspecified.
 *
 * @param queries query vectors, `dim` x `num_queries`.
 * @param points points to search, `dim` x `num_points`.
 * @param dim dimension of the vectors.
 * @param num_queries number of queries, less than 2^29.
 * @param num_points number of points, less than 2^31.
 * @param k number of neighbors, `1 <= k <= max_fused_k`.
 * @param[out] out_dist distances, `num_queries` x `k`, row-major, ascending.
 * @param[out] out_label indices of the neighbors, `num_queries` x `k`.
 * @param stream CUDA stream for the kernels.
 * @param options kind of the returned distances and parameter overrides.
 * @throws std::invalid_argument for unsupported arguments or parameters.
 * @throws std::runtime_error if the CUDA runtime reports an error.
 */
void fused_knn(const float* queries, const float* points, std::size_t dim, std::size_t num_queries,
               std::size_t num_points, std::size_t k, float* out_dist, std::int32_t* out_label,
               cudaStream_t stream = nullptr, const fused_options& options = {});

/** Transpose a row-major `rows` x `cols` matrix on the current CUDA device:
 * `out[c * rows + r] = in[r * cols + c]`.
 *
 * It turns `rows` vectors of dimension `cols` stored one after another into the layout of
 * `fused_knn()`. @p in and @p out are device pointers and must not overlap.
 */
void transpose(const float* in, float* out, std::size_t rows, std::size_t cols, cudaStream_t stream = nullptr);

} // namespace bits

#endif // BITS_FUSED_HPP_
