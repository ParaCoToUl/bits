#ifndef BITS_SELECT_HPP_
#define BITS_SELECT_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "bits/device.hpp"

namespace bits
{

/** The largest k that `select()` supports.
 */
inline constexpr std::size_t max_select_k = 2048;

enum class select_order
{
    /** The k smallest values of each row, in ascending order. */
    smallest,
    /** The k largest values of each row, in descending order. */
    largest
};

/** Parameters of the bits kernel. A zero means "choose for me".
 */
struct select_params
{
    /** Threads in a thread block. Each thread block works on one row or on one partition of it.
     */
    int block_size = 0;
    /** Values that each thread loads in one iteration.
     */
    int batch_size = 0;
    /** Thread blocks per row. With more than one, every row is split into this many contiguous
     * partitions, each partition is reduced to its top k and a second pass merges the partial
     * results (bits (split) in the paper, `bits-sq` in its replication package; for inputs with
     * few rows). The second pass needs a workspace, see `select_workspace_bytes()`.
     */
    int partitions = 0;
};

/** A kernel instance compiled into the library and how it fits the current GPU.
 */
struct select_variant
{
    int block_size;
    int batch_size;
    /** The largest k this instance can select (the size of its top k list).
     */
    int max_k;
    /** Registers per thread, as compiled for the current GPU.
     */
    int registers;
    /** Thread blocks of this instance that fit on one SM at the same time.
     */
    int blocks_per_sm;
    /** Stack bytes per thread. Not zero if the compiler kept registers in memory to save
     * registers, which keeps more thread blocks on an SM but slows each of them down.
     */
    int stack_bytes;
};

struct select_options
{
    select_order order = select_order::smallest;
    /** Overrides of the default parameters; fields left at zero stay automatic.
     */
    select_params params{};
    /** Device memory for the partial results when rows are partitioned. If it is null, `select()`
     * allocates the memory itself and has to wait for its kernels before it returns.
     */
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
};

/** Kernel instances available on the current device for one ordering.
 */
std::vector<select_variant> select_variants(select_order order = select_order::smallest);

/** The parameters `select()` uses by default for a problem of the given shape.
 *
 * This overload is a pure function of its arguments. It needs no GPU, so it can answer what the
 * library would do on another device.
 *
 * @param rows number of rows (independent selection problems).
 * @param cols number of values in each row.
 * @param k number of values to select from each row.
 * @param device characteristics of the GPU.
 * @param variants compiled kernel instances and their occupancy on that GPU.
 * @param given parameters that are already decided; the fields left at zero are chosen to go
 * with them.
 * @throws std::invalid_argument if no instance in @p variants can select @p k values with the
 * given parameters.
 */
select_params default_select_params(std::size_t rows, std::size_t cols, std::size_t k, const device_info& device,
                                    const std::vector<select_variant>& variants, const select_params& given = {});

/** The parameters `select()` uses on the current device, by default or with some of them given.
 */
select_params default_select_params(std::size_t rows, std::size_t cols, std::size_t k,
                                    select_order order = select_order::smallest, const select_params& given = {});

/** Bytes of device memory `select()` needs as a workspace with the given (complete) parameters.
 * Zero unless `params.partitions > 1`.
 */
std::size_t select_workspace_bytes(std::size_t rows, std::size_t cols, std::size_t k, const select_params& params);

/** Select the top k values of every row of a matrix on the current CUDA device (bitonic select).
 *
 * All pointers are device pointers. The kernels are enqueued on @p stream and the function returns
 * without waiting for them, unless it had to allocate a workspace (see `select_options`).
 *
 * Rows shorter than @p k are padded: the missing values are +infinity (-infinity for
 * `select_order::largest`) and their labels are -1. The order of equal values is unspecified and
 * so is the result for rows that contain NaN.
 *
 * @param values input matrix, `rows` x `cols`, row-major.
 * @param labels labels of the input values (`rows` x `cols`) or nullptr to label every value with
 * its column index.
 * @param rows number of rows.
 * @param cols number of columns; less than 2^31 if @p labels is null.
 * @param k number of values to select, `1 <= k <= max_select_k`.
 * @param[out] out_values selected values, `rows` x `k`, row-major, sorted.
 * @param[out] out_labels labels of the selected values, `rows` x `k`.
 * @param stream CUDA stream for the kernels.
 * @param options ordering, parameter overrides and an optional workspace.
 * @throws std::invalid_argument for unsupported arguments or parameters.
 * @throws std::runtime_error if the CUDA runtime reports an error.
 */
void select(const float* values, const std::int32_t* labels, std::size_t rows, std::size_t cols, std::size_t k,
            float* out_values, std::int32_t* out_labels, cudaStream_t stream = nullptr,
            const select_options& options = {});

} // namespace bits

#endif // BITS_SELECT_HPP_
