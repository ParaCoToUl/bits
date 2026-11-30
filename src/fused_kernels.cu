// Instances of the bits-fused kernel for one top k list size. This file is compiled once per size
// (see BITS_FUSED_K_VALUES in CMakeLists.txt).
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "detail/fused_kernel.cuh"

#if !defined(BITS_FUSED_K)
#error "BITS_FUSED_K must be defined"
#endif

#define BITS_CONCAT_(a, b) a##b
#define BITS_CONCAT(a, b) BITS_CONCAT_(a, b)

namespace bits::detail
{

namespace
{

constexpr std::int32_t K = BITS_FUSED_K;
static_assert(K >= 4 && K <= 256 && (K & (K - 1)) == 0, "BITS_FUSED_K must be a power of two <= 256");

/** The query/point tiles compiled for one tile of dimensions.
 *
 * A thread holds `query registers * point registers = 32` distances; the instances differ in the
 * number of queries per thread block (4, 8 or 16). Top k lists of 256 values are only combined
 * with tiles of up to 8 queries, larger ones would need too many registers.
 */
template <std::int32_t DIM_REG, std::int32_t DIM_MULT>
constexpr auto make_tiles()
{
    if constexpr (K <= 128)
    {
        return std::array{make_fused_variant<4, 8, DIM_REG, 1, DIM_MULT, K>(),
                          make_fused_variant<8, 4, DIM_REG, 1, DIM_MULT, K>(),
                          make_fused_variant<8, 4, DIM_REG, 2, DIM_MULT, K>()};
    }
    else
    {
        return std::array{make_fused_variant<4, 8, DIM_REG, 1, DIM_MULT, K>(),
                          make_fused_variant<4, 8, DIM_REG, 2, DIM_MULT, K>()};
    }
}

template <std::size_t N>
constexpr std::array<fused_kernel_variant, 3 * N> concat(const std::array<fused_kernel_variant, N>& a,
                                                         const std::array<fused_kernel_variant, N>& b,
                                                         const std::array<fused_kernel_variant, N>& c)
{
    std::array<fused_kernel_variant, 3 * N> result{};
    for (std::size_t i = 0; i < N; ++i)
    {
        result[i] = a[i];
        result[N + i] = b[i];
        result[2 * N + i] = c[i];
    }
    return result;
}

// tiles of 1, 2 and 4 dimensions (data of dimension d needs a tile of at most d dimensions)
constexpr auto variants = concat(make_tiles<1, 1>(), make_tiles<1, 2>(), make_tiles<2, 2>());

} // namespace

// fused_kernel_set_<K>()
std::span<const fused_kernel_variant> BITS_CONCAT(fused_kernel_set_, BITS_FUSED_K)() { return variants; }

} // namespace bits::detail
