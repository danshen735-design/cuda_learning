#include <iostream>
#include <vector>
#include <cmath>
#include "cuda_utils.cuh"


__global__ void scan01(float *a, const float *b, size_t n) 
{
    extern __shared__ float data[];
    float *src = data;     // data的前半部分
    float *dst = data + n; // data的后半部分
    size_t idx = threadIdx.x;
    for (size_t i = idx; i < n; i += blockDim.x)
    {
        src[i] = b[i];
    } // 把b读入src
    __syncthreads(); // 此时src保存了b

    for (int offset = 1; offset < n; offset *= 2)
    {
        for (int i = idx; i < n; i += blockDim.x)
        {
            if (i >= offset)
            {
                dst[i] = src[i] + src[i - offset];
            }
            else
            {
                dst[i] = src[i];
            }
        }
        __syncthreads();
        float *temp = src;
        src = dst;
        dst = temp;
    }
    for (size_t i = idx; i < n; i += blockDim.x)
    {
        a[i] = src[i];
    }
}

int main()
{

    size_t N = 1000;
    size_t BLOCK_SIZE = 256;

    std::vector<float> h_in(N);
    for (size_t i = 0; i < N; ++i)
    {
        h_in[i] = static_cast<float>(i);
    }

    
    std::vector<double> cpu_out(N, 0.0);
    cpu_out[0] = h_in[0];
    for (size_t i = 1; i < N; ++i)
    {
        cpu_out[i] = cpu_out[i - 1] + static_cast<double>(h_in[i]);
    }

    DeviceBuffer<float> d_in(N);
    DeviceBuffer<float> d_out(N);
    d_in.copyFromHost(h_in);


    const size_t shared_bytes = 2 * N * sizeof(float);

    auto launch_scan = [&]()
    {
        scan01<<<1, BLOCK_SIZE, shared_bytes>>>(d_out.data(), d_in.data(), N);
    };

    float avg_ms = benchmarkKernel(launch_scan, 5, 50);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

  
    std::vector<float> gpu_out;
    d_out.copyToHost(gpu_out);

    bool is_correct = true;
    for (size_t i = 0; i < N; ++i)
    {
        double diff = std::abs(static_cast<double>(gpu_out[i]) - cpu_out[i]);
        if (diff > 1e-3)
        {
            std::cout << "校验失败！下标 i = " << i
                      << ", GPU = " << gpu_out[i]
                      << ", CPU = " << cpu_out[i] << '\n';
            is_correct = false;
            break;
        }
    }

    const double total_bytes = static_cast<double>(N) * sizeof(float) * 2.0;
    const double bandwidth_gb_s = (total_bytes / 1e9) / (static_cast<double>(avg_ms) / 1000.0);

    if (is_correct)
    {
        std::cout << "计算正确！末尾总和: " << gpu_out[N - 1] << '\n';
    }
    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return 0;
}