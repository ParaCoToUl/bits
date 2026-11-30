cmake_minimum_required(VERSION 3.24)
project(bits VERSION 0.1.0 LANGUAGES CXX CUDA
        DESCRIPTION "Bitonic select (bits) and bits-fused kNN for GPUs"
        HOMEPAGE_URL "https://github.com/ParaCoToUl/bits")

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(BITS_IS_TOP_LEVEL ON)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
  endif()
else()
  set(BITS_IS_TOP_LEVEL OFF)
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

option(BITS_BUILD_TESTS "Build the tests of the bits library" ${BITS_IS_TOP_LEVEL})
option(BITS_BUILD_TOOLS "Build bits-bench" ${BITS_IS_TOP_LEVEL})
option(BITS_BUILD_EXAMPLES "Build the example of using the library" ${BITS_IS_TOP_LEVEL})

# The kernels have compile-time parameters, so the library carries a menu of instances and picks
# from it at run time. A larger menu costs build time and binary size, nothing else.
set(BITS_SELECT_BATCH_SIZES "4;6;8;12;16" CACHE STRING
    "Batch sizes (values a thread loads per iteration) of the compiled bits kernels")
set(BITS_SELECT_KERNEL_SETS "128,1;128,2;256,1;256,2;512,1;512,2;512,4" CACHE STRING
    "Compiled bits kernels as 'thread block size,items per thread' (their product is the largest k)")
set(BITS_FUSED_K_VALUES "16;32;64;128;256" CACHE STRING
    "Top k list sizes of the compiled bits-fused kernels (powers of two up to 256)")

find_package(CUDAToolkit REQUIRED)

set(BITS_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(BITS_KERNEL_OPTIONS
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -Xcompiler=-Wall,-Wno-unknown-pragmas>)

add_library(bits
  src/device.cpp
  src/select.cpp
  src/fused.cpp
  src/fused_helpers.cu
  src/c_api.cpp)
add_library(bits::bits ALIAS bits)
target_include_directories(bits
  PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  PRIVATE src ${BITS_GENERATED_DIR})
target_compile_features(bits PRIVATE cxx_std_20 cuda_std_20 PUBLIC cxx_std_17)
target_compile_options(bits PRIVATE ${BITS_KERNEL_OPTIONS})
target_link_libraries(bits PRIVATE CUDA::cudart)
set_target_properties(bits PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- kernel instances: one object library per set, so that they build in parallel -----------------
function(bits_add_kernels name source)
  add_library(${name} OBJECT ${source})
  target_include_directories(${name} PRIVATE src ${BITS_GENERATED_DIR})
  target_compile_features(${name} PRIVATE cuda_std_20)
  target_compile_options(${name} PRIVATE ${BITS_KERNEL_OPTIONS})
  target_compile_definitions(${name} PRIVATE ${ARGN})
  target_link_libraries(${name} PRIVATE CUDA::cudart)
  set_target_properties(${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_sources(bits PRIVATE $<TARGET_OBJECTS:${name}>)
endfunction()

# nvcc splits -D values at commas, so the list of batch sizes goes to a header
list(JOIN BITS_SELECT_BATCH_SIZES ", " select_batch_sizes)
file(CONFIGURE OUTPUT ${BITS_GENERATED_DIR}/select_batch_sizes.hpp
     CONTENT "#define BITS_SELECT_BATCH_SIZES ${select_batch_sizes}\n" @ONLY)
set(select_sets "")
foreach(set IN LISTS BITS_SELECT_KERNEL_SETS)
  if(NOT set MATCHES "^([0-9]+),([0-9]+)$")
    message(FATAL_ERROR "BITS_SELECT_KERNEL_SETS: '${set}' is not 'block size,items per thread'")
  endif()
  set(block_size ${CMAKE_MATCH_1})
  set(items_per_thread ${CMAKE_MATCH_2})
  bits_add_kernels(bits_select_${block_size}_${items_per_thread} src/select_kernels.cu
    BITS_SELECT_BLOCK_SIZE=${block_size}
    BITS_SELECT_ITEMS_PER_THREAD=${items_per_thread})
  string(APPEND select_sets "BITS_SELECT_KERNEL_SET(${block_size}, ${items_per_thread})\n")
endforeach()
file(CONFIGURE OUTPUT ${BITS_GENERATED_DIR}/select_kernel_sets.def CONTENT "${select_sets}" @ONLY)

set(fused_sets "")
foreach(k IN LISTS BITS_FUSED_K_VALUES)
  bits_add_kernels(bits_fused_${k} src/fused_kernels.cu BITS_FUSED_K=${k})
  string(APPEND fused_sets "BITS_FUSED_KERNEL_SET(${k})\n")
endforeach()
file(CONFIGURE OUTPUT ${BITS_GENERATED_DIR}/fused_kernel_sets.def CONTENT "${fused_sets}" @ONLY)

if(BITS_BUILD_TOOLS)
  add_executable(bits-bench tools/bits_bench.cpp)
  target_link_libraries(bits-bench PRIVATE bits::bits CUDA::cudart)
  target_compile_features(bits-bench PRIVATE cxx_std_20)
endif()

if(BITS_BUILD_TESTS)
  enable_testing()
  foreach(test defaults select fused c_api)
    add_executable(test_${test} tests/test_${test}.cpp)
    target_link_libraries(test_${test} PRIVATE bits::bits CUDA::cudart)
    target_compile_features(test_${test} PRIVATE cxx_std_20)
    add_test(NAME ${test} COMMAND test_${test})
  endforeach()
endif()

if(BITS_BUILD_EXAMPLES)
  add_subdirectory(examples/integration)
  if(BITS_BUILD_TESTS)
    add_test(NAME example COMMAND bits_example)
  endif()
endif()
