# A separate project that uses the bits library. Build and run it on its own with
#   cmake -S examples/integration -B build-example && cmake --build build-example -j
#   build-example/bits_example
cmake_minimum_required(VERSION 3.24)
project(bits_example LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The library. It enables the CUDA language itself and builds its kernels as part of your build.
# This example uses the copy it is part of. In your project, give the path of your copy instead
# of `../..` (for example a git submodule), or let CMake fetch the library:
#
#   include(FetchContent)
#   FetchContent_Declare(bits
#     GIT_REPOSITORY https://github.com/ParaCoToUl/bits
#     GIT_TAG        main)  # for a reproducible build, give a commit instead of the branch
#   FetchContent_MakeAvailable(bits)
if(NOT TARGET bits::bits)
  add_subdirectory(../.. bits)
endif()

# The example is plain C++: only the library contains CUDA code. The CUDA runtime is needed here
# just to allocate device memory and to copy data to and from it.
find_package(CUDAToolkit REQUIRED)

add_executable(bits_example main.cpp)
target_link_libraries(bits_example PRIVATE bits::bits CUDA::cudart)
target_compile_features(bits_example PRIVATE cxx_std_17)
