#include <iostream>
#include <vector>
#include <cmath>
#include "cuda_utils.cuh"

// 封装通用的 Warp 内寄存器归约函数（32 个线程折半洗牌求和）
__device__ __forceinline__ float warpReduceSum(float val)
{
    for (int offset = 16; offset > 0; offset /= 2)
    {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void vector_sum05(float *result, const float *a, size_t n)
{
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + threadIdx.x;

    // 静态共享内存：一个 Block 最多 1024 线程（即最多 32 个 Warp），开 32 个格子永远够用
    __shared__ float warp_sums[32];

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

    // 3. 第一级归约：每个 Warp（32 线程）内部直接通过寄存器洗牌求和，无需共享内存和同步
    locallocalsum = warpReduceSum(locallocalsum);

    // 4. 每个 Warp 的 0 号组长（lane == 0）把本组总和写入共享内存小黑板
    int lane = idx % 32;
    int warp_id = idx / 32;
    if (lane == 0)
    {
        warp_sums[warp_id] = locallocalsum;
    }

    // 全 Kernel 唯一一次块内同步，确保所有 Warp 组长都写完
    __syncthreads();

    // 5. 第二级归约：只让第 0 号 Warp（idx < 32）把各组总和读进寄存器，再洗牌一次
    if (idx < 32)
    {
        int num_warps = blockDim.x / 32;
        locallocalsum = (idx < num_warps) ? warp_sums[idx] : 0.0f;
        locallocalsum = warpReduceSum(locallocalsum);

        // 6. 全 Block 的最终总和落在 idx == 0 手里，原子累加到全局结果
        if (idx == 0)
        {
            atomicAdd(result, locallocalsum);
        }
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

    // 3. 测速（使用静态共享内存后，启动 Kernel 只需传 <<<block, thread>>> 两个参数）
    float avg_ms = benchmarkKernel([&]()
    {
        cudaMemset(d_sum.data(), 0, sizeof(float));
        vector_sum05<<<block, thread>>>(d_sum.data(), d_a.data(), N);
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