#include <exception>
#include <stdexcept>
#include <string>

#include "bits/bits.hpp"
#include "bits/c_api.h"

namespace
{

thread_local std::string last_error;

/** Run @p body and translate its exceptions to an error code.
 */
template <class Body>
int guarded(Body&& body) noexcept
{
    try
    {
        body();
        return BITS_SUCCESS;
    }
    catch (const std::invalid_argument& error)
    {
        last_error = error.what();
        return BITS_INVALID_ARGUMENT;
    }
    catch (const std::exception& error)
    {
        last_error = error.what();
        return BITS_RUNTIME_ERROR;
    }
    catch (...)
    {
        last_error = "bits: unknown error";
        return BITS_RUNTIME_ERROR;
    }
}

bits::select_order order_of(int largest)
{
    return largest != 0 ? bits::select_order::largest : bits::select_order::smallest;
}

} // namespace

extern "C" {

const char* bits_last_error(void) { return last_error.c_str(); }

size_t bits_max_select_k(void) { return bits::max_select_k; }

size_t bits_max_fused_k(void) { return bits::max_fused_k; }

int bits_select(const float* values, const int32_t* labels, size_t rows, size_t cols, size_t k, int largest,
                float* out_values, int32_t* out_labels, void* stream, int block_size, int batch_size, int partitions)
{
    return guarded([&] {
        bits::select_options options;
        options.order = order_of(largest);
        options.params.block_size = block_size;
        options.params.batch_size = batch_size;
        options.params.partitions = partitions;
        bits::select(values, labels, rows, cols, k, out_values, out_labels, static_cast<cudaStream_t>(stream), options);
    });
}

int bits_select_default_params(size_t rows, size_t cols, size_t k, int largest, int* block_size, int* batch_size,
                               int* partitions)
{
    return guarded([&] {
        const auto params = bits::default_select_params(rows, cols, k, order_of(largest));
        *block_size = params.block_size;
        *batch_size = params.batch_size;
        *partitions = params.partitions;
    });
}

int bits_fused_knn(const float* queries, const float* points, size_t dim, size_t num_queries, size_t num_points,
                   size_t k, int partial, float* out_dist, int32_t* out_label, void* stream)
{
    return guarded([&] {
        bits::fused_options options;
        options.distance = partial != 0 ? bits::fused_distance::partial_l2 : bits::fused_distance::squared_l2;
        bits::fused_knn(queries, points, dim, num_queries, num_points, k, out_dist, out_label,
                        static_cast<cudaStream_t>(stream), options);
    });
}

int bits_fused_default_params(size_t num_queries, size_t num_points, size_t dim, size_t k, int* query_threads,
                              int* query_regs, int* point_regs, int* dim_regs, int* dim_mult)
{
    return guarded([&] {
        const auto params = bits::default_fused_params(num_queries, num_points, dim, k);
        *query_threads = params.query_threads;
        *query_regs = params.query_regs;
        *point_regs = params.point_regs;
        *dim_regs = params.dim_regs;
        *dim_mult = params.dim_mult;
    });
}

int bits_transpose(const float* in, float* out, size_t rows, size_t cols, void* stream)
{
    return guarded([&] { bits::transpose(in, out, rows, cols, static_cast<cudaStream_t>(stream)); });
}

} // extern "C"
