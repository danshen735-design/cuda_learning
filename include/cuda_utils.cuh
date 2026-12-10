#pragma once
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cassert>

#define CUDA_CHECK(call)                                                \
    do                                                                  \
    {                                                                   \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess)                                         \
        {                                                               \
            std::fprintf(stderr, "CUDA Error at %s:%d: %s\n", __FILE__, \
                         __LINE__, cudaGetErrorString(err));            \
            std::exit(EXIT_FAILURE);                                    \
        }                                                               \
    } while (0)

#define CUDA_CHECK_LAST() CUDA_CHECK(cudaGetLastError())

class CudaTimer // 计时类
{
private:
    cudaEvent_t start_;
    cudaEvent_t stop_;

public:
    CudaTimer(const CudaTimer &) = delete;
    CudaTimer &operator=(const CudaTimer &) = delete;
    CudaTimer()
    {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }
    void start()
    {
        CUDA_CHECK(cudaEventRecord(start_));
    }
    void stop()
    {
        CUDA_CHECK(cudaEventRecord(stop_));
    }

    float elapsed_ms()
    {
        cudaEventSynchronize(stop_);
        float ms = 0;
        cudaEventElapsedTime(&ms, start_, stop_);
        return ms;
    }
    ~CudaTimer()
    {
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }
};

template <typename T>
class DeviceBuffer
{
private:
    T *ptr_ = nullptr;
    size_t size_ = 0;

public:
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    explicit DeviceBuffer(size_t n = 0)
    {
        if (n > 0)
            CUDA_CHECK(cudaMalloc((void **)&ptr_, sizeof(T) * n));
        size_ = n;
    }
    void copyFromHost(const std::vector<T> &host_data)
    {
        assert(host_data.size() == size_);
        if (size_ > 0)
        {
            CUDA_CHECK(cudaMemcpy(ptr_, host_data.data(), sizeof(T) * size_, cudaMemcpyHostToDevice));
        }
    }
    void copyToHost(std::vector<T> &host_data) const
    {
        host_data.resize(size_);
        if (size_ > 0)
        {
            CUDA_CHECK(cudaMemcpy(host_data.data(), ptr_, sizeof(T) * size_, cudaMemcpyDeviceToHost));
        }
    }
    DeviceBuffer(DeviceBuffer &&other) noexcept
    {
        ptr_ = other.ptr_;
        size_ = other.size_;
        other.ptr_ = nullptr;
        other.size_ = 0;
    }
    DeviceBuffer &operator=(DeviceBuffer &&other) noexcept
    {
        if (this != &other)
        {
            if (ptr_)
                cudaFree(ptr_);
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }
    T *data() { return ptr_; }
    const T *data() const { return ptr_; }
    size_t size() const { return size_; }
    ~DeviceBuffer()
    {
        if (ptr_)
            cudaFree(ptr_);
        ptr_ = nullptr;
        size_ = 0;
    }
};

template <typename Func>
float benchmarkKernel(Func &&launch_kernel, int warmup_iters = 5, int test_iters = 50)
{

    for (int i = 0; i < warmup_iters; ++i)
    {
        launch_kernel();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CudaTimer timer;
    timer.start();
    for (int i = 0; i < test_iters; ++i)
    {
        launch_kernel();
    }
    timer.stop();
    CUDA_CHECK(cudaGetLastError());

    return timer.elapsed_ms() / static_cast<float>(test_iters);
}