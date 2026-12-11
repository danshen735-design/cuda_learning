#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__global__ void scan04(float *a, const float *b, size_t n) // 单block,256thread
{

    // Blelloch Scan不像hill算法 必须得假设n是2的幂次
    // 步骤:
    // step1.向上归约
    // step2.向下传播
    // step3.加上原数组

    extern __shared__ float data[];
    float *data_0 = data;     // 前半部分用于去做Blelloch scan 得到Exclusive Scan
    float *data_1 = data + n; // 后半部分用于保存原数组
    size_t idx = threadIdx.x;

    // global->shared
    for (size_t i = idx; i < n; i += blockDim.x)
    {
        data_0[i] = b[i];
        data_1[i] = b[i];
    }
    __syncthreads();
    // 向上归约
    for (size_t i = 2; i <= n; i *= 2)
    {
        for (size_t j = idx; j < n; j += blockDim.x)
        {
            if ((j+1) % i == 0)
            {
                data_0[j] = data_0[j] + data_0[j - (i / 2)];
            }
        }
        __syncthreads();
    }

    if (idx == 0)
        data_0[n - 1] = 0;
    __syncthreads();
    // 向下扫描
    for (size_t i = n; i > 1; i /= 2)
    {
        for (size_t j = idx; j < n; j += blockDim.x)
        {
            if ((j+1)% i == 0)
            {
                float temp;
                temp = data_0[j];
                data_0[j] = data_0[j - (i / 2)] + data_0[j];
                data_0[j - (i / 2)] = temp;
            }
        }
        __syncthreads();
    }

    // 加原数组
    for (size_t i = idx; i < n; i += blockDim.x)
    {
        a[i] = data_1[i] + data_0[i];
    }
}

int main()
{
    constexpr size_t N = 4096;
    constexpr int BLOCK_SIZE = 256;

    // 1. 准备输入数据
    std::vector<float> h_in(N);

    for (size_t i = 0; i < N; ++i)
    {
        h_in[i] = static_cast<float>(i + 1);
    }

    // 2. CPU Reference：Inclusive Scan
    std::vector<double> cpu_out(N);

    double sum = 0.0;

    for (size_t i = 0; i < N; ++i)
    {
        sum += h_in[i];
        cpu_out[i] = sum;
    }

    // 3. 分配 GPU 显存
    DeviceBuffer<float> d_in(N);
    DeviceBuffer<float> d_out(N);

    d_in.copyFromHost(h_in);

    // 4. 动态共享内存大小
    // data_0：N 个 float
    // data_1：N 个 float
    const size_t shared_bytes =
        2 * N * sizeof(float);

    // 5. 封装 Kernel 启动
    auto launch_scan = [&]()
    {
        scan04<<<1, BLOCK_SIZE, shared_bytes>>>(
            d_out.data(),
            d_in.data(),
            N
        );
    };

    // 6. 预热 + 多次迭代计时
    float avg_ms = benchmarkKernel(launch_scan, 5, 50);

    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    // 7. 拷回 GPU 结果
    std::vector<float> gpu_out;
    d_out.copyToHost(gpu_out);

    // 8. 正确性验证
    bool is_correct = true;

    for (size_t i = 0; i < N; ++i)
    {
        double expected = cpu_out[i];
        double actual = static_cast<double>(gpu_out[i]);

        double tolerance =
            std::max(1e-3, std::abs(expected) * 1e-5);

        if (std::abs(actual - expected) > tolerance)
        {
            std::cout << "校验失败！\n";
            std::cout << "下标: " << i << '\n';
            std::cout << "CPU: " << expected << '\n';
            std::cout << "GPU: " << actual << '\n';

            is_correct = false;
            break;
        }
    }

    // 9. 计算有效带宽
    // 逻辑上读取 N 个输入元素，写入 N 个输出元素
    const double total_bytes =
        static_cast<double>(N) * sizeof(float) * 2.0;

    const double bandwidth_gb_s =
        (total_bytes / 1e9) /
        (static_cast<double>(avg_ms) / 1000.0);

    // 10. 输出结果
    if (is_correct)
    {
        std::cout << "计算正确！\n";
        std::cout << "最终前缀和: " << gpu_out[N - 1] << '\n';
    }
    else
    {
        std::cout << "计算错误！\n";
    }

    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return is_correct ? 0 : 1;
}
