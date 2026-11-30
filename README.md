# bits

A small CUDA library with the two algorithms proposed in the paper [*Accelerating k-Nearest
Neighbors Search with GPU-Based Top-k Selection*](https://doi.org/10.1016/j.jpdc.2026.105384):

- **`bits::select`** (bitonic select, "bits"): the top k of every row of a matrix that is already
  on the GPU, for k up to 2048. Rows can be many and short, or few and very long; a single row is
  split among the whole GPU.
- **`bits::fused_knn`** ("bits-fused"): the k nearest neighbors (Euclidean) in low dimensions, for
  k up to 256, in one kernel that never materializes the distance matrix.

The kernels come from the [replication package](https://github.com/jiriklepl/bits-knn-jpdc2024) of
the paper, where they are part of a benchmark framework. This library makes them usable on their
own; it depends only on the CUDA toolkit.

The kernels have compile-time parameters that the paper tunes for every problem and GPU. This
library needs no tuning: it compiles a menu of kernel instances and picks one per call from the
shape of the problem and from what the CUDA runtime reports about the GPU. [How the defaults are
chosen](#how-the-defaults-are-chosen) describes the rules, [How good the defaults
are](#how-good-the-defaults-are) scores them against the measurements of the replication package.

## Build

Requirements: CMake 3.24 or newer, a CUDA toolkit and a C++20 host compiler. Developed with CUDA
13.5 and GCC 14.

```bash
git clone https://github.com/ParaCoToUl/bits
cd bits
cmake -S . -B build
cmake --build build -j
ctest --test-dir build        # needs a GPU, except test_defaults
```

The build takes about a minute on 12 cores, because it compiles 112 kernel instances. To use the
library from another CMake project, let CMake fetch it:

```cmake
include(FetchContent)
FetchContent_Declare(bits
  GIT_REPOSITORY https://github.com/ParaCoToUl/bits
  GIT_TAG        main)  # for a reproducible build, give a commit instead of the branch
FetchContent_MakeAvailable(bits)

target_link_libraries(my_target PRIVATE bits::bits)
```

or add your own copy of it (for example a git submodule) with `add_subdirectory(path/to/bits)`.
Either way, the tests, the tools and the example of the library are left out of your build.

[examples/integration](examples/integration) is a complete small project of this kind: a plain C++
program that calls both operations and compares their results with the CPU.

`CMAKE_CUDA_ARCHITECTURES` defaults to `native`; a build for several architectures works, since
the kernels are examined at run time on the GPU they run on. `BUILD_SHARED_LIBS=ON` gives a shared
library for bindings. Three cache variables set the menu of kernel instances
(`BITS_SELECT_BATCH_SIZES`, `BITS_SELECT_KERNEL_SETS`, `BITS_FUSED_K_VALUES`); a larger menu costs
build time and binary size only.

## Use

All data pointers are device pointers on the current CUDA device. Calls enqueue their kernels on
the given stream (the default stream if none is given) and return without waiting.

```cpp
#include <bits/bits.hpp>

// The 10 smallest values of every row of a rows x cols matrix, with their column indices.
bits::select(values, nullptr, rows, cols, 10, out_values, out_labels);

// The 100 largest, on a stream.
bits::select_options options;
options.order = bits::select_order::largest;
bits::select(values, nullptr, rows, cols, 100, out_values, out_labels, stream, options);

// 10 nearest neighbors of every query. fused_knn() wants one array per dimension, so vectors
// that are stored one after another are transposed first.
bits::transpose(points_rows, points, num_points, dim);
bits::transpose(queries_rows, queries, num_queries, dim);
bits::fused_knn(queries, points, dim, num_queries, num_points, 10, out_dist, out_index);
```

Details are in the headers, which are the reference:

| Header | Contents |
| --- | --- |
| [`bits/select.hpp`](include/bits/select.hpp) | `select()`, its parameters and their defaults |
| [`bits/fused.hpp`](include/bits/fused.hpp) | `fused_knn()`, `transpose()`, parameters and defaults |
| [`bits/device.hpp`](include/bits/device.hpp) | `device_info`: the GPU characteristics the defaults use |
| [`bits/c_api.h`](include/bits/c_api.h) | the same operations for C and for bindings such as ctypes |

Things to know:

- Values are `float`, labels are `std::int32_t`. Results are sorted, best first.
- Missing results (a row shorter than k, fewer points than k) are padded with infinity and the
  label -1. The order of equal values is unspecified, and so is the result for rows with NaN.
- When `select()` partitions rows (few long rows), it needs device memory for the partial
  results. Either pass a workspace of `select_workspace_bytes()` in the options, or let the
  function allocate one; it then waits for its kernels before it returns.
- `fused_knn()` returns squared Euclidean distances. It serves a fixed group of queries per thread
  block, so it is meant for many queries: with a handful, most of the GPU idles.
- Every default can be overridden through `select_options::params` and `fused_options::params`,
  and `default_select_params()` / `default_fused_params()` tell what a call would use.

## How the defaults are chosen

On first use on a device, the library asks the CUDA runtime for the SM count, the L2 cache size
and, for every compiled kernel instance, its registers per thread, its stack use and how many of
its thread blocks fit on an SM. The last three matter more than one would expect. The compiler
gives the kernels between 40 and 128 registers per thread, in no regular relation to the batch
size, and each step across a boundary costs a whole thread block per SM.

### `select()`

1. **Partitions.** If the rows would leave at least half of the SMs without a thread block, every
   row is split into `SMs / rows` partitions, so that each thread block has an SM for itself. The
   second pass merges `partitions * k` values with one thread block per row, so the partitions are
   limited to `sqrt(0.4 * cols / k)`, which balances the two passes.
2. **Thread block size.** 512 if every thread block has an SM for itself. Otherwise the largest of
   512, 256 and 128 with which all thread blocks fit on the GPU at once, as far as the registers
   of the kernels allow. If none does (a saturated GPU): 256, or 128 for rows shorter than 2^17
   values. A size is skipped if it has no top k list for k values.
3. **Batch size.** The largest of 4, 6, 8, 12 and 16 that passes these limits:
   - on a GPU where thread blocks share SMs, the kernel keeps at least 80% of the thread blocks
     per SM that the best batch size keeps;
   - the values that the resident threads load and prefetch fit the L2 cache:
     `L2 size / (16 B * resident threads)`. This matters on GPUs with a small cache (V100,
     consumer cards);
   - for rows shorter than 2^17 values and in the merging pass, a batch causes at most two merges
     while the kth value is still loose: `2 * list size^2 / (block size * k)`;
   - if all thread blocks fit on the GPU anyway, kernels that the compiler slowed down to save
     registers (those with a stack) are left out.

### `fused_knn()`

1. **Top k lists**: the smallest compiled size (16 to 256) that holds k. Unlike in the original
   kernel, k can be any number: the pruning radius is the kth distance.
2. **Dimensions per tile**: 4 if the data has at least 8 dimensions and the lists hold at most 128
   values, otherwise 2 (1 for one-dimensional data).
3. **Queries per thread block**: 16 if that leaves 1.5 thread blocks per SM, else 8 if that leaves
   0.85, else 4. The thresholds are 1.7 times higher when the lists take 8 registers per thread
   (16 queries with lists of 128, 8 queries with lists of 256). A larger group loads every point
   once for more queries, but there are fewer thread blocks to occupy the GPU.

The constants in these rules (0.4, 80%, 16 B, 2^17, 1.5, 0.85, 1.7) are relative to the GPU and
were fitted to the measurements of the replication package.

## How good the defaults are

`tools/evaluate_defaults.py` scores the defaults against the measurements published in the
replication package. For each of the five measured GPUs it compiles the kernels for that
architecture, asks the library which parameters it would use for every measured problem (this needs no GPU), and divides the time
measured with those parameters by the best time measured with any parameters. 1.0 means the
default is the best measured configuration.

| Slowdown against the best measured configuration | Problems | Geometric mean | Within 5% | Worst |
| --- | --- | --- | --- | --- |
| `select()`: 64 to 8192 rows of 2^19 values, k = 2 to 2048, five GPUs | 363 | 1.026 | 92% | 1.76 |
| `fused_knn()`: 2^30 distances, 256 to 8192 queries, 4 to 16 dimensions, five GPUs | 540 | 1.031 | 76% | 1.28 |
| `select()`, number of partitions: 1 or 8 rows of 50 thousand to 60 million values, three GPUs | 126 | 1.012 | 87% | 1.14 |

Per GPU, as geometric mean (worst case), next to the best fixed parameters of the replication
package (its `scripts/optima-fixed-max_slowdown.csv`: one configuration per GPU for few and one for
many rows or queries):

| GPU | `select()` defaults | `select()` fixed | `fused_knn()` defaults | `fused_knn()` fixed |
| --- | --- | --- | --- | --- |
| V100 | 1.032 (1.12) | 1.049 (1.22) | 1.041 (1.18) | 1.089 (1.34) |
| A100 | 1.056 (1.76) | 1.075 (1.27) | 1.028 (1.14) | 1.148 (1.42) |
| H100 | 1.020 (1.06) | 1.073 (1.32) | 1.029 (1.19) | 1.052 (1.27) |
| L40 | 1.009 (1.08) | 1.005 (1.02) | 1.016 (1.14) | 1.150 (1.46) |
| RTX PRO 6000 Blackwell | 1.007 (1.04) | 1.013 (1.07) | 1.042 (1.28) | 1.092 (1.33) |

The worst cases of the fixed parameters on the H100 and the A100 (1.32 and 1.27 for `select()`,
1.27 and 1.42 for `fused_knn()`) are the slowdowns of the best fixed parametrization that the paper
reports in its Sections 5.2.3 and 5.3.2.

With the default number of partitions, the few-row problems run 6.8 times faster than with the
best configuration without partitions (geometric mean; up to 48 times for one row of 60 million
values).

Read the numbers with these limits in mind:

- **They are not a prediction for a new GPU.** The constants of the rules were chosen with these
  measurements in view. The tables show that a few GPU-relative rules reproduce per-problem tuning
  on five GPUs of five generations.
- **The V100 is approximated.** Current CUDA toolkits no longer compile for its architecture
  (sm_70), so the registers come from sm_75.
- **The GPU characteristics are from public specifications.** Run `bits-bench describe` on the GPU
  itself to replace them.
- **Two passes are scored only by their partitions.** The application runs use one batch size for
  both passes, while the library chooses one per pass, so those runs cannot score the batch sizes.
  With the nearest measured batch size, the defaults are at 1.10 to 1.18.

## Tools

`bits-bench` (built with the library):

```bash
bits-bench info                 # GPU characteristics, compiled kernels and their occupancy
bits-bench select --rows 1 --cols 100000000 --k 100 --sweep --sweep-partitions
bits-bench fused --queries 10000 --points 1000000 --dim 3 --k 10 --sweep
bits-bench describe > gpu.txt   # the GPU as a text file ...
echo "select 1024 524288 64" | bits-bench plan gpu.txt   # ... and the defaults on it, without it
```

`--sweep` measures every compiled kernel instance next to the default and reports
`default / best`, which is the way to check the defaults on a GPU.

`tools/evaluate_defaults.py --build-dir build --replication-package PATH` produces the tables
above. It needs `nvcc`, pandas and a checkout of the replication package, from which it reads
`scripts/mean-time-with-slowdown.csv`, `scripts/optima-fixed-max_slowdown.csv` and
`data/application-scaling`. The first run takes a few minutes.

## Differences from the kernels of the paper

The kernels come from `include/bits/topk` of the replication package, where bits-fused is called
`fused-cache`. The changes that affect behavior:

- **bits**: one kernel serves whole rows and partitions (the split kernel of `bits-sq`, which the
  paper calls bits (split)). Its parameter is the number of top k values per thread instead of K, which removes instances that
  were identical. The order (smallest or largest) is a compile-time parameter. Prefetching is
  always on.
- **bits with partitions**: the merging pass has its own thread block and batch size instead of
  those of the first pass.
- **bits-fused**: k is a run-time argument up to the compiled list size, the pruning radius is the
  kth instead of the Kth distance, and the output has k columns. The kernel runs on a given stream
  and a second small kernel adds the query norms to return squared distances.

## Citation

If you use the library, please cite the paper:

```bibtex
@article{hanak2027accelerating,
  title   = {Accelerating k-Nearest Neighbors Search with {GPU}-Based Top-k Selection},
  author  = {Han{\'a}k, Drahom{\'i}r and Klepl, Ji{\v{r}}{\'i} and {\v{S}}melko, Adam and Kruli{\v{s}}, Martin},
  journal = {Journal of Parallel and Distributed Computing},
  volume  = {220},
  pages   = {105384},
  year    = {2027},
  issn    = {0743-7315},
  doi     = {10.1016/j.jpdc.2026.105384}
}
```

This library is developed at <https://github.com/ParaCoToUl/bits>. The replication package of the
paper is at <https://github.com/jiriklepl/bits-knn-jpdc2024> and archived at
<https://doi.org/10.5281/zenodo.14212691>.

## License

MIT, see [LICENSE](LICENSE).

## Layout

```txt
include/bits/     public headers
src/              dispatch and default parameters (select.cpp, fused.cpp), kernel instantiation
src/detail/       the kernels
tests/            test_defaults (no GPU), test_select, test_fused, test_c_api
examples/         integration: a separate CMake project that uses the library
tools/            bits-bench, evaluate_defaults.py
```
