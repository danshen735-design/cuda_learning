#include <iostream>
#include <vector>
#include <cmath>
#include "cuda_utils.cuh"
__device__ __forceinline__ float warpReduceSum(float val)
{
    for (int offset = 16; offset > 0; offset /= 2)
    {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void dot02(float *result, const float *a, const float *b, size_t n) // 计算a.b 向量点乘
{
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + threadIdx.x;

    __shared__ float warp_sums[32];

    float locallocalresult = 0.0f;

    size_t vec_n = n / 4;
    const float4 *vec_a = reinterpret_cast<const float4 *>(a);
    const float4 *vec_b = reinterpret_cast<const float4 *>(b);

    for (size_t i = tid; i < vec_n; i += gridDim.x * blockDim.x)
    {
        float4 v1 = vec_a[i];
        float4 v2 = vec_b[i];

        locallocalresult += (v1.x * v2.x + v1.y * v2.y + v1.z * v2.z + v1.w * v2.w);
    }

    // 2. 处理末尾零头（当 n 不能被 4 整除时，补齐最后最多 3 个元素）
    size_t tail_idx = vec_n * 4 + tid;
    if (tail_idx < n)
    {

        locallocalresult += a[tail_idx] * b[tail_idx];
    }

  
    locallocalresult = warpReduceSum(locallocalresult);

    int lane = idx % 32;
    int warp_id = idx / 32;
    if (lane == 0)
    {
        warp_sums[warp_id] = locallocalresult;
    }
    __syncthreads();

    if (idx < 32)
    {
        int num_warps = blockDim.x / 32;
        locallocalresult = (idx < num_warps) ? warp_sums[idx] : 0.0f;
        locallocalresult = warpReduceSum(locallocalresult);

        if (idx == 0)
        {
            atomicAdd(result, locallocalresult);
        }
    }
}
int main()
{
    constexpr size_t N = 10000000;
    constexpr int BLOCK_SIZE = 256;
    constexpr int GRID_SIZE = 256;

    std::vector<float> h_a(N, 1.0f);
    std::vector<float> h_b(N, 1.0f);

    DeviceBuffer<float> d_a(N);
    DeviceBuffer<float> d_b(N);
    DeviceBuffer<float> d_res(1);

    d_a.copyFromHost(h_a);
    d_b.copyFromHost(h_b);

    auto launch_dot = [&]() {
        CUDA_CHECK(cudaMemset(d_res.data(), 0, sizeof(float)));
        dot02<<<GRID_SIZE, BLOCK_SIZE>>>(d_res.data(), d_a.data(), d_b.data(), N);
    };

    float avg_ms = benchmarkKernel(launch_dot, 5, 50);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_res(1, 0.0f);
    d_res.copyToHost(h_res);
    float gpu_sum = h_res[0];

    const double expected = static_cast<double>(N);
    const double abs_err = std::abs(static_cast<double>(gpu_sum) - expected);
    const bool is_correct = (abs_err <= expected * 1e-3);

    const double total_bytes = static_cast<double>(N) * sizeof(float) * 2.0 + sizeof(float);
    const double bandwidth_gb_s = (total_bytes / 1e9) / (static_cast<double>(avg_ms) / 1000.0);

    if (is_correct)
    {
        std::cout << "计算正确！总和: " << gpu_sum << '\n';
    }
    else
    {
        std::cout << "计算结果异常！当前总和: " << gpu_sum
                  << "，期望约: " << expected << '\n';
    }
    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return 0;
}