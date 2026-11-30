// Helpers shared by the tests and by bits-bench.
#ifndef BITS_TESTS_GPU_TEST_HPP_
#define BITS_TESTS_GPU_TEST_HPP_

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

namespace gpu_test
{

inline void check_cuda(cudaError_t status, const char* what)
{
    if (status != cudaSuccess)
    {
        throw std::runtime_error{std::string{what} + ": " + cudaGetErrorString(status)};
    }
}

/** Device memory for `size` values of type T.
 */
template <class T>
class device_array
{
public:
    explicit device_array(std::size_t size) : size_(size)
    {
        if (size != 0)
        {
            check_cuda(cudaMalloc(&data_, size * sizeof(T)), "cudaMalloc");
        }
    }

    explicit device_array(const std::vector<T>& values) : device_array(values.size())
    {
        if (!values.empty())
        {
            check_cuda(cudaMemcpy(data_, values.data(), size_ * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy");
        }
    }

    device_array(const device_array&) = delete;
    device_array& operator=(const device_array&) = delete;

    ~device_array() { cudaFree(data_); }

    T* get() const { return static_cast<T*>(data_); }

    std::size_t size() const { return size_; }

    std::vector<T> download() const
    {
        std::vector<T> values(size_);
        if (size_ != 0)
        {
            check_cuda(cudaMemcpy(values.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy");
        }
        return values;
    }

private:
    void* data_ = nullptr;
    std::size_t size_ = 0;
};

/** Small and fast random number generator (xorshift32).
 */
class random
{
public:
    explicit random(std::uint32_t seed) : state_(seed * 2654435761u + 1u) {}

    std::uint32_t next()
    {
        state_ ^= state_ << 13;
        state_ ^= state_ >> 17;
        state_ ^= state_ << 5;
        return state_;
    }

    /** Uniform in [0, 1).
     */
    float uniform() { return static_cast<float>(next() >> 8) * (1.0f / 16777216.0f); }

private:
    std::uint32_t state_;
};

inline std::vector<float> uniform_values(std::size_t count, std::uint32_t seed)
{
    random generator{seed};
    std::vector<float> values(count);
    for (auto& value : values)
    {
        value = generator.uniform();
    }
    return values;
}

/** Counts checks and reports the failed ones.
 */
class checker
{
public:
    void expect(bool condition, const std::string& message)
    {
        ++total_;
        if (!condition)
        {
            ++failed_;
            if (failed_ <= 20)
            {
                std::printf("FAILED: %s\n", message.c_str());
            }
        }
    }

    /** Print a summary and return the exit code of the test.
     */
    int finish(const char* name) const
    {
        std::printf("%s: %zu of %zu checks passed\n", name, total_ - failed_, total_);
        return failed_ == 0 ? 0 : 1;
    }

private:
    std::size_t total_ = 0;
    std::size_t failed_ = 0;
};

} // namespace gpu_test

#endif // BITS_TESTS_GPU_TEST_HPP_
