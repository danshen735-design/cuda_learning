#include <iostream>
#include <vector>
#include <cmath>
#include "cuda_utils.cuh"

__global__ void vector_sum01(float *result, const float *a, size_t n)
{
    size_t idx = threadIdx.x;
    extern __shared__ float data[];

    float localsum = 0.0f;
    for (size_t i = idx; i < n; i += blockDim.x)
    {
        localsum += a[i];
    }
    data[idx] = localsum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (idx < stride)
            data[idx] += data[idx + stride];
        __syncthreads();
    }
    if (idx == 0)
        result[0] = data[idx];
}

int main()
{
    const size_t N = 10'000'000;

    // 1. 准备最简单的测试数据：1000 万个 1.0f（总和应该等于 10,000,000）
    std::vector<float> h_a(N, 1.0f);
    const float expected_sum = static_cast<float>(N);

    // 2. 申请显存并拷贝数据
    DeviceBuffer<float> d_a(N);
    d_a.copyFromHost(h_a);

    // ==========================================
    size_t thread = 256;
    size_t block = 1;
    DeviceBuffer<float> d_sum(1);

    float avg_ms = benchmarkKernel([&]()
                                   { vector_sum01<<<block, thread, thread * sizeof(float)>>>(d_sum.data(), d_a.data(), N); });

    
    std::vector<float> h_sum(1);
    d_sum.copyToHost(h_sum);
    float gpu_sum = h_sum[0];

    // ==========================================

    // 3. 校验结果（允许 1.0 的浮点累计误差）
    if (std::fabs(gpu_sum - expected_sum) > 1.0f)
    {
        std::cout << "计算错误！期望: " << expected_sum << ", 实际: " << gpu_sum << '\n';
        return -1;
    }

    // 4. 计算有效带宽（归约等价于全量读取 N 个 float）
    double total_bytes = 1.0 * N * sizeof(float);
    double bandwidth_gb_s = (total_bytes / 1e9) / (avg_ms / 1000.0);

    std::cout << "计算正确！总和: " << gpu_sum << '\n';
    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return 0;
}