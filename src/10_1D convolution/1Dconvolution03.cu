#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__constant__ float c_filter[31];
//常量内存+共享内存
__global__ void convolution03(
    float *out,
    size_t m,
    const float *input,
    size_t n,
    size_t k)

{
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + threadIdx.x;

    // 1. 加载输入数据到共享内存
    extern __shared__ float data[];

    if (tid < n)
    {
        data[idx] = input[tid];
    }

    // 2. 加载 Halo 区域
    if (idx < k - 1 && tid + blockDim.x < n)
    {
        data[idx + blockDim.x] = input[tid + blockDim.x];
    }

    __syncthreads();

    // 3. 计算卷积
    if (tid < m)
    {
        float sum = 0.0f;

        for (size_t i = 0; i < k; i++)
        {
            sum += data[idx + i] * c_filter[i];
        }

        out[tid] = sum;
    }
}

int main()
{
    constexpr size_t N = 10'000'000;
    constexpr size_t K = 31;
    constexpr size_t M = N - K + 1;

    constexpr int BLOCK_SIZE = 256;
    constexpr int GRID_SIZE =
        (M + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // 动态共享内存大小
    constexpr size_t shared_bytes =
        (BLOCK_SIZE + K - 1) * sizeof(float);

    // 1. 初始化输入数据
    std::vector<float> h_input(N, 1.0f);
    std::vector<float> h_filter(K, 1.0f);
    std::vector<float> h_out(M, 0.0f);

    // 2. 分配GPU显存
    DeviceBuffer<float> d_input(N);
    DeviceBuffer<float> d_out(M);

    // 3. 拷贝输入数据
    d_input.copyFromHost(h_input);

    // 将卷积核复制到常量内存
    CUDA_CHECK(cudaMemcpyToSymbol(
        c_filter,
        h_filter.data(),
        K * sizeof(float)
    ));//Constant Memory 可以将一次缓存读取的结果广播给整个 Warp。

    // 4. Benchmark
    auto launch_convolution = [&]()
    {
        convolution03<<<GRID_SIZE, BLOCK_SIZE, shared_bytes>>>(
            d_out.data(),
            M,
            d_input.data(),
            N,
            K
        );
    };

    float avg_ms = benchmarkKernel(launch_convolution);

    // 5. 计算有效带宽
    double total_bytes = (N + K + M) * sizeof(float);

    double bandwidth_gb_s =
        total_bytes / (avg_ms * 1e6);

    // 6. 计算浮点运算性能
    double total_flops = 2.0 * M * K;

    double gflops =
        total_flops / (avg_ms * 1e6);

    // 7. 获取计算结果
    d_out.copyToHost(h_out);

    // 8. 正确性检查
    bool correct = true;

    for (size_t i = 0; i < M; ++i)
    {
        if (!(std::abs(h_out[i] - static_cast<float>(K)) <= 1e-5f))
        {
            correct = false;
            break;
        }
    }

    // 9. 输出测试结果
    std::cout << "========== convolution03 ==========\n";

    std::cout << "Input Size: " << N << '\n';
    std::cout << "Filter Size: " << K << '\n';
    std::cout << "Output Size: " << M << '\n';

    std::cout << "Grid Size: " << GRID_SIZE << '\n';
    std::cout << "Block Size: " << BLOCK_SIZE << '\n';

    std::cout << "Shared Memory: "
              << shared_bytes << " Bytes\n";

    std::cout << "Average Time: "
              << avg_ms << " ms\n";

    std::cout << "Effective Bandwidth: "
              << bandwidth_gb_s << " GB/s\n";

    std::cout << "Performance: "
              << gflops << " GFLOPS\n";

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL") << '\n';

    return correct ? 0 : 1;
}