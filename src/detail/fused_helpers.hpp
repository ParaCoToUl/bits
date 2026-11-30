#ifndef BITS_DETAIL_FUSED_HELPERS_HPP_
#define BITS_DETAIL_FUSED_HELPERS_HPP_

#include <cstddef>

#include <cuda_runtime.h>

namespace bits::detail
{

/** out_dist[q][j] = max(out_dist[q][j] + |query q|^2, 0) for `num_queries` x `k` distances.
 */
cudaError_t launch_add_query_norms(float* out_dist, const float* queries, std::size_t dim, std::size_t num_queries,
                                   std::size_t k, cudaStream_t stream);

/** out[c * rows + r] = in[r * cols + c]
 */
cudaError_t launch_transpose(const float* in, float* out, std::size_t rows, std::size_t cols, cudaStream_t stream);

} // namespace bits::detail

#endif // BITS_DETAIL_FUSED_HELPERS_HPP_
