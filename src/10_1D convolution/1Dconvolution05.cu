
#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__constant__ float c_filter[31];
//常量内存+warp shuffle
__global__ void convolution05A(
    float* out,
    size_t m,
    const float* input,
    size_t n,
    size_t k)
{
    size_t lane = threadIdx.x % 32;

    size_t warp_id =
        blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;

    size_t base = warp_id * 32;
    size_t tid = base + lane;

    // 每个 Lane 加载两个元素
    float value0 = 0.0f;
    float value1 = 0.0f;

    if (base + lane < n)
        value0 = input[base + lane];

    if (base + lane + 32 < n)
        value1 = input[base + lane + 32];

    float sum = 0.0f;

    // 每个 Lane 计算一个输出
    for (size_t i = 0; i < k; ++i)
    {
        int src0 = (lane + i < 32) ? lane + i : 31;
        int src1 = (lane + i >= 32) ? lane + i - 32 : 0;

        float x0 = __shfl_sync(
            0xffffffff, value0, src0);

        float x1 = __shfl_sync(
            0xffffffff, value1, src1);

        float x = (lane + i < 32) ? x0 : x1;

        sum += x * c_filter[i];
    }

    if (tid < m)
        out[tid] = sum;
}
/*
前提:一个thread处理一个元素
一个warp 有32个线程 总共需要62个元素 首先前32个元素存入每个线程的寄存器里,还剩30个元素
有以下两个解决方案:1.05的解决方案: 让每个线程多存一个 (有几个线程可以不用存 但是为了统一还是存上)
                  2.06的解决方案: 把剩下的30个元素存到共享内存里 需要的时候去读取

*/






int main()
{
    constexpr size_t N = 10'000'000;
    constexpr size_t K = 31;
    constexpr size_t M = N - K + 1;

    constexpr int BLOCK_SIZE = 256;
    constexpr int GRID_SIZE =
        (M + BLOCK_SIZE - 1) / BLOCK_SIZE;

    std::vector<float> h_input(N, 1.0f);
    std::vector<float> h_filter(K, 1.0f);
    std::vector<float> h_out(M, 0.0f);

    DeviceBuffer<float> d_input(N);
    DeviceBuffer<float> d_out(M);

    d_input.copyFromHost(h_input);

    CUDA_CHECK(cudaMemcpyToSymbol(
        c_filter,
        h_filter.data(),
        K * sizeof(float)
    ));

    auto launch_convolution = [&]()
    {
        convolution05A<<<GRID_SIZE, BLOCK_SIZE>>>(
            d_out.data(),
            M,
            d_input.data(),
            N,
            K
        );
    };

    float avg_ms = benchmarkKernel(launch_convolution);

    double total_bytes = (N + K + M) * sizeof(float);
    double bandwidth = total_bytes / (avg_ms * 1e6);

    double total_flops = 2.0 * M * K;
    double gflops = total_flops / (avg_ms * 1e6);

    d_out.copyToHost(h_out);

    bool correct = true;

    for (size_t i = 0; i < M; ++i)
    {
        if (std::abs(h_out[i] - static_cast<float>(K)) > 1e-5f)
        {
            correct = false;
            break;
        }
    }

    std::cout << "========== convolution05A ==========\n";
    std::cout << "Input Size: " << N << '\n';
    std::cout << "Filter Size: " << K << '\n';
    std::cout << "Output Size: " << M << '\n';
    std::cout << "Grid Size: " << GRID_SIZE << '\n';
    std::cout << "Block Size: " << BLOCK_SIZE << '\n';
    std::cout << "Average Time: " << avg_ms << " ms\n";
    std::cout << "Effective Bandwidth: " << bandwidth << " GB/s\n";
    std::cout << "Performance: " << gflops << " GFLOPS\n";
    std::cout << "Correctness: " << (correct ? "PASS" : "FAIL") << '\n';

    return correct ? 0 : 1;
}
