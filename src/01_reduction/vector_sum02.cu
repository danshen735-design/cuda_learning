#include <iostream>
#include <vector>
#include <cmath>
#include "cuda_utils.cuh"

__global__ void vector_sum02(float *result, const float *a, size_t n)
{
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    extern __shared__ float data[];
    float locallocalsum = 0;
    // thread0负责把a[0],a[gridDim.x*blockDim.x],a[2*gridDim.x*blockDim.x],......加到一起
    // thread1负责把a[1],a[gridDim.x*blockDim.x+1],a[2*gridDim.x*blockDim.x+1],......加到一起
    // thread2负责把a[2],a[gridDim.x*blockDim.x+2],a[2*gridDim.x*blockDim.x+2],......加到一起
    // 以此类推,得到了gridDim.x*blockDim.x个locallocalsum
    for (size_t i = tid; i < n; i += gridDim.x * blockDim.x)
    {
        locallocalsum += a[i];
    }
    data[idx] = locallocalsum;
    __syncthreads();
    // 把属于同一个block的locallocalsum加到一起,得到girdDim个localsum(data[0]) 用树状规约
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (idx < stride)
            data[idx] += data[idx + stride];
        __syncthreads();
    }
    // 把localsum(data[0])加到一起得到sum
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

    // ==========================================
    size_t thread = 256;
    size_t block = 256; // 启动 256 个 Block，把全显卡 SM 塞满
    DeviceBuffer<float> d_sum(1);

    float avg_ms = benchmarkKernel([&]()
    {
        // atomicAdd 是累加操作，每次启动前必须先把结果显存清零
        cudaMemset(d_sum.data(), 0, sizeof(float));
        vector_sum02<<<block, thread, thread * sizeof(float)>>>(d_sum.data(), d_a.data(), N);
    });

    std::vector<float> h_sum(1);
    d_sum.copyToHost(h_sum);
    float gpu_sum = h_sum[0];
    // ==========================================

    // 3. 校验结果
    if (std::fabs(gpu_sum - expected_sum) > 1.0f)
    {
        std::cout << "计算错误！期望: " << expected_sum << ", 实际: " << gpu_sum << '\n';
        return -1;
    }

    // 4. 计算有效带宽
    double total_bytes = 1.0 * N * sizeof(float);
    double bandwidth_gb_s = (total_bytes / 1e9) / (avg_ms / 1000.0);

    std::cout << "计算正确！总和: " << gpu_sum << '\n';
    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return 0;
}