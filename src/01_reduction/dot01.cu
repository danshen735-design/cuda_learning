#include <iostream>
#include <vector>
#include <cmath>
#include "cuda_utils.cuh"

__global__ void dot01(float *result, const float *a, const float *b, size_t n) // 计算a.b 向量点乘
{
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    extern __shared__ float data[];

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

    // 3. 写入共享内存并同步
    data[idx] = locallocalresult;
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
    constexpr size_t N = 10000000;
    constexpr int BLOCK_SIZE = 256;
    constexpr int GRID_SIZE = 256;

    // 1. 准备主机端输入数据（全 1.0f）
    std::vector<float> h_a(N, 1.0f);
    std::vector<float> h_b(N, 1.0f);

    // 2. 分配设备端显存并拷贝输入数据
    DeviceBuffer<float> d_a(N);
    DeviceBuffer<float> d_b(N);
    DeviceBuffer<float> d_res(1);

    d_a.copyFromHost(h_a);
    d_b.copyFromHost(h_b);

    // 动态共享内存大小：按 blockDim.x 分配 float 数组
    const size_t shared_bytes = BLOCK_SIZE * sizeof(float);

    // 3. 封装单次启动逻辑（每次调用前将 d_res 置 0，避免多轮累加）
    auto launch_dot = [&]() {
        CUDA_CHECK(cudaMemset(d_res.data(), 0, sizeof(float)));
        dot01<<<GRID_SIZE, BLOCK_SIZE, shared_bytes>>>(
            d_res.data(), d_a.data(), d_b.data(), N);
    };

    // 4. 预热 + 多次迭代计时
    float avg_ms = benchmarkKernel(launch_dot, 5, 50);
    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. 拷回最终结果
    std::vector<float> h_res(1, 0.0f);
    d_res.copyToHost(h_res);
    float gpu_sum = h_res[0];

    const double expected = static_cast<double>(N);
    const double abs_err = std::abs(static_cast<double>(gpu_sum) - expected);
    // 千万级 float 累加允许相对/绝对误差在合理范围内（例如相对误差 < 1e-3）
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