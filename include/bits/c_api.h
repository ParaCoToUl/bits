/* C interface of the bits library, for C and for bindings (e.g., Python's ctypes).
 *
 * All data pointers are CUDA device pointers on the current device of the calling thread and
 * `stream` is a `cudaStream_t` (NULL for the default stream). Functions return BITS_SUCCESS or an
 * error code; `bits_last_error()` then describes the error. See select.hpp and fused.hpp for the
 * details of each operation.
 */
#ifndef BITS_C_API_H_
#define BITS_C_API_H_

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(BITS_BUILDING_SHARED)
#define BITS_API __declspec(dllexport)
#else
#define BITS_API
#endif
#else
#define BITS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C"
{
#endif

enum
{
    BITS_SUCCESS = 0,
    /* an unsupported argument or parameter */
    BITS_INVALID_ARGUMENT = 1,
    /* the CUDA runtime reported an error */
    BITS_RUNTIME_ERROR = 2
};

/* Message of the last error in the calling thread (an empty string if there was none). */
BITS_API const char* bits_last_error(void);

/* Largest supported k of bits_select() and of bits_fused_knn(). */
BITS_API size_t bits_max_select_k(void);
BITS_API size_t bits_max_fused_k(void);

/* Top k of every row of a `rows` x `cols` matrix: the k smallest values in ascending order or,
 * with `largest != 0`, the k largest ones in descending order.
 *
 * `labels` is NULL (the labels are column indices) or a `rows` x `cols` matrix. `block_size`,
 * `batch_size` and `partitions` override the default parameters; pass 0 to keep a default.
 */
BITS_API int bits_select(const float* values, const int32_t* labels, size_t rows, size_t cols,
                         size_t k, int largest, float* out_values, int32_t* out_labels,
                         void* stream, int block_size, int batch_size, int partitions);

/* The parameters bits_select() uses by default on the current device. */
BITS_API int bits_select_default_params(size_t rows, size_t cols, size_t k, int largest,
                                        int* block_size, int* batch_size, int* partitions);

/* k nearest points of every query (Euclidean). `queries` is `dim` x `num_queries` and `points` is
 * `dim` x `num_points`, both stored one dimension after another. The distances are squared
 * Euclidean distances or, with `partial != 0`, |p|^2 - 2<q, p>.
 */
BITS_API int bits_fused_knn(const float* queries, const float* points, size_t dim,
                            size_t num_queries, size_t num_points, size_t k, int partial,
                            float* out_dist, int32_t* out_label, void* stream);

/* The parameters bits_fused_knn() uses by default on the current device. */
BITS_API int bits_fused_default_params(size_t num_queries, size_t num_points, size_t dim, size_t k,
                                       int* query_threads, int* query_regs, int* point_regs,
                                       int* dim_regs, int* dim_mult);

/* out[c * rows + r] = in[r * cols + c]: from one vector after another to the layout of
 * bits_fused_knn(). */
BITS_API int bits_transpose(const float* in, float* out, size_t rows, size_t cols, void* stream);

#ifdef __cplusplus
}
#endif

#endif /* BITS_C_API_H_ */
