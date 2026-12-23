
#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__constant__ float c_filter[31];
//04+float2
__global__ void convolution07(
    float* out,
    size_t m,
    const float* input,
    size_t k)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    // 每个线程负责两个输出
    size_t out0 = tid * 2;
    size_t out1 = out0 + 1;

    if (out0 < m)
    {
        float sum0 = 0.0f;
        float sum1 = 0.0f;

        if (out1 < m)
        {
            // 初始加载两个连续元素
            float2 current =
                *reinterpret_cast<const float2*>(&input[out0]);

            // 每次加载两个连续元素
            for (size_t j = 0; j < 15; ++j)
            {
                float2 next =
                    *reinterpret_cast<const float2*>(
                        &input[out0 + 2 * j + 2]
                    );

                // 计算两个输出
                sum0 += current.x * c_filter[2 * j];
                sum0 += current.y * c_filter[2 * j + 1];

                sum1 += current.y * c_filter[2 * j];
                sum1 += next.x * c_filter[2 * j + 1];

                // 滑动窗口
                current = next;
            }

            // 最后一个卷积核元素 i = 30
            sum0 += current.x * c_filter[30];
            sum1 += current.y * c_filter[30];

            out[out0] = sum0;
            out[out1] = sum1;
        }
        else
        {
           
            for (size_t i = 0; i < k; ++i)
            {
                sum0 += input[out0 + i] * c_filter[i];
            }

            out[out0] = sum0;
        }
    }
}




int main()
{
    constexpr size_t N = 10'000'000;
    constexpr size_t K = 31;
    constexpr size_t M = N - K + 1;

    constexpr int BLOCK_SIZE = 256;

    // 每个线程计算两个输出
    constexpr size_t OUTPUTS_PER_THREAD = 2;

    constexpr size_t THREAD_COUNT =
        (M + OUTPUTS_PER_THREAD - 1) / OUTPUTS_PER_THREAD;

    constexpr int GRID_SIZE =
        (THREAD_COUNT + BLOCK_SIZE - 1) / BLOCK_SIZE;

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
        convolution07<<<GRID_SIZE, BLOCK_SIZE>>>(
            d_out.data(),
            M,
            d_input.data(),
            K
        );
    };

    float avg_ms = benchmarkKernel(launch_convolution);

    // 5. 计算有效带宽
    double total_bytes = (N + K + M) * sizeof(float);

    double bandwidth =
        total_bytes / (avg_ms * 1e6);

    // 6. 计算GFLOPS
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
    std::cout << "========== convolution07 ==========\n";

    std::cout << "Input Size: " << N << '\n';
    std::cout << "Filter Size: " << K << '\n';
    std::cout << "Output Size: " << M << '\n';

    std::cout << "Grid Size: " << GRID_SIZE << '\n';
    std::cout << "Block Size: " << BLOCK_SIZE << '\n';

    std::cout << "Outputs Per Thread: "
              << OUTPUTS_PER_THREAD << '\n';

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
