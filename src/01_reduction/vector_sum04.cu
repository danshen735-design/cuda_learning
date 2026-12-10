#include <iostream>
#include <vector>
#include <cmath>
#include "cuda_utils.cuh"

__global__ void vector_sum04(float *result, const float *a, size_t n)
{
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    extern __shared__ float data[];

    float locallocalsum = 0.0f;

    // 1. 按 float4（128-bit 向量化）进行 Grid-Stride 跨步读取
    size_t vec_n = n / 4;
    const float4 *vec_a = reinterpret_cast<const float4 *>(a);

    for (size_t i = tid; i < vec_n; i += gridDim.x * blockDim.x)
    {
        float4 v = vec_a[i];
        locallocalsum += (v.x + v.y + v.z + v.w);
    }

    // 2. 处理末尾零头（当 n 不能被 4 整除时，补齐最后最多 3 个元素）
    size_t tail_idx = vec_n * 4 + tid;
    if (tail_idx < n)
    {
        locallocalsum += a[tail_idx];
    }

    // 3. 写入共享内存并同步
    data[idx] = locallocalsum;
    __syncthreads();

    // 4. Block 内部共享内存树状归约
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (idx < stride)
        {
            data[idx] += data[idx + stride];
        }
        __syncthreads();
    }

    // 5. 每个 Block 的 0 号线程原子累加到全局最终结果
    if (idx == 0)
    {
        atomicAdd(result, data[0]);
    }
}

int main()
{
    const size_t N = 10'000'000;

    // 1. 准备测试数据：1000 万个 1.0f（总和应该等于 10,000,000）
    std::vector<float> h_a(N, 1.0f);
    const float expected_sum = static_cast<float>(N);

    // 2. 申请显存并拷贝数据
    DeviceBuffer<float> d_a(N);
    d_a.copyFromHost(h_a);

    size_t thread = 256;
    size_t block = 256;
    DeviceBuffer<float> d_sum(1);

    // 3. 测速（每次运行前必须用 cudaMemset 清零 d_sum，避免 atomicAdd 跨次累加）
    float avg_ms = benchmarkKernel([&]()
    {
        cudaMemset(d_sum.data(), 0, sizeof(float));
        vector_sum04<<<block, thread, thread * sizeof(float)>>>(d_sum.data(), d_a.data(), N);
    });

    std::vector<float> h_sum(1);
    d_sum.copyToHost(h_sum);
    float gpu_sum = h_sum[0];

    // 4. 校验结果
    if (std::fabs(gpu_sum - expected_sum) > 1.0f)
    {
        std::cout << "计算错误！期望: " << expected_sum << ", 实际: " << gpu_sum << '\n';
        return -1;
    }

    // 5. 计算有效带宽
    double total_bytes = 1.0 * N * sizeof(float);
    double bandwidth_gb_s = (total_bytes / 1e9) / (avg_ms / 1000.0);

    std::cout << "计算正确！总和: " << gpu_sum << '\n';
    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return 0;
}