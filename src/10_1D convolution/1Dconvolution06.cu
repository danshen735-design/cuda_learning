
#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__constant__ float c_filter[31];

__global__ void convolution05B(
    float* out,
    size_t m,
    const float* input,
    size_t n,
    size_t k)
{
    size_t idx = threadIdx.x;
    size_t tid = blockIdx.x * blockDim.x + idx;

    size_t lane = idx % 32;

    // Shared Memory
    extern __shared__ float data[];

    // 1. 加载普通区域
    if (tid < n)
        data[idx] = input[tid];
    else
        data[idx] = 0.0f;

    // 2. 加载 Halo
    if (idx < k - 1)
    {
        if (tid + blockDim.x < n)
            data[idx + blockDim.x] = input[tid + blockDim.x];
        else
            data[idx + blockDim.x] = 0.0f;
    }

    __syncthreads();

    // 3. 当前线程的数据保存在寄存器
    float value = data[idx];

    float sum = 0.0f;

    // 4. 计算卷积
    for (size_t i = 0; i < k; ++i)
    {
        // 所有 Lane 都执行 Shuffle
        int src = static_cast<int>(lane + i);

        if (src >= 32)
            src = 31;

        float shuffled = __shfl_sync(
            0xffffffff,
            value,
            src
        );

        float x;

        if (lane + i < 32)
        {
            // Warp 内：使用 Shuffle
            x = shuffled;
        }
        else
        {
            // 超出当前 Warp：使用 Shared Memory
            x = data[idx + i];
        }

        sum += x * c_filter[i];
    }

    if (tid < m)
        out[tid] = sum;
}
/*
先搬到共享内存 再搬到寄存器
*/
int main()
{
    constexpr size_t N = 10'000'000;
    constexpr size_t K = 31;
    constexpr size_t M = N - K + 1;

    constexpr int BLOCK_SIZE = 256;

    constexpr int GRID_SIZE =
        (M + BLOCK_SIZE - 1) / BLOCK_SIZE;

    constexpr size_t SHARED_BYTES =
        (BLOCK_SIZE + K - 1) * sizeof(float);

    // 1. 初始化数据
    std::vector<float> h_input(N, 1.0f);
    std::vector<float> h_filter(K, 1.0f);
    std::vector<float> h_out(M, 0.0f);

    // 2. 分配GPU显存
    DeviceBuffer<float> d_input(N);
    DeviceBuffer<float> d_out(M);

    // 3. 拷贝数据
    d_input.copyFromHost(h_input);

    CUDA_CHECK(cudaMemcpyToSymbol(
        c_filter,
        h_filter.data(),
        K * sizeof(float)
    ));

    // 4. Benchmark
    auto launch_convolution = [&]()
    {
        convolution05B<<<GRID_SIZE, BLOCK_SIZE, SHARED_BYTES>>>(
            d_out.data(),
            M,
            d_input.data(),
            N,
            K
        );
    };

    float avg_ms = benchmarkKernel(launch_convolution);

    // 5. 有效带宽
    double total_bytes = (N + K + M) * sizeof(float);

    double bandwidth =
        total_bytes / (avg_ms * 1e6);

    // 6. GFLOPS
    double total_flops = 2.0 * M * K;

    double gflops =
        total_flops / (avg_ms * 1e6);

    // 7. 获取结果
    d_out.copyToHost(h_out);

    // 8. 正确性检查
    bool correct = true;

    for (size_t i = 0; i < M; ++i)
    {
        if (std::abs(h_out[i] - static_cast<float>(K)) > 1e-5f)
        {
            correct = false;
            break;
        }
    }

    // 9. 输出结果
    std::cout << "========== convolution05B ==========\n";

    std::cout << "Input Size: " << N << '\n';
    std::cout << "Filter Size: " << K << '\n';
    std::cout << "Output Size: " << M << '\n';

    std::cout << "Grid Size: " << GRID_SIZE << '\n';
    std::cout << "Block Size: " << BLOCK_SIZE << '\n';

    std::cout << "Shared Memory: "
              << SHARED_BYTES << " Bytes\n";

    std::cout << "Average Time: "
              << avg_ms << " ms\n";

    std::cout << "Effective Bandwidth: "
              << bandwidth << " GB/s\n";

    std::cout << "Performance: "
              << gflops << " GFLOPS\n";

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL") << '\n';

    return correct ? 0 : 1;
}
