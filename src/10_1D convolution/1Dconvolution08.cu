
#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__constant__ float c_filter[31];
//float4+常量内存+一个线程处理4个元素
__global__ void convolution08(
    float* out,
    size_t m,
    const float* input,
    size_t k)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    // 每个线程负责4个输出
    size_t out0 = tid * 4;

    if (out0 >= m)
        return;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    // 判断4个输出是否全部有效
    if (out0 + 3 < m)
    {
        // 初始加载4个连续元素
        float4 current =
            *reinterpret_cast<const float4*>(
                &input[out0]
            );

        // 每轮处理4个卷积核元素
        for (size_t j = 0; j < 7; ++j)
        {
            float4 next =
                *reinterpret_cast<const float4*>(
                    &input[out0 + 4 * j + 4]
                );

            size_t f = 4 * j;

            // 第一个输出
            sum0 += current.x * c_filter[f];
            sum0 += current.y * c_filter[f + 1];
            sum0 += current.z * c_filter[f + 2];
            sum0 += current.w * c_filter[f + 3];

            // 第二个输出
            sum1 += current.y * c_filter[f];
            sum1 += current.z * c_filter[f + 1];
            sum1 += current.w * c_filter[f + 2];
            sum1 += next.x   * c_filter[f + 3];

            // 第三个输出
            sum2 += current.z * c_filter[f];
            sum2 += current.w * c_filter[f + 1];
            sum2 += next.x   * c_filter[f + 2];
            sum2 += next.y   * c_filter[f + 3];

            // 第四个输出
            sum3 += current.w * c_filter[f];
            sum3 += next.x   * c_filter[f + 1];
            sum3 += next.y   * c_filter[f + 2];
            sum3 += next.z   * c_filter[f + 3];

            // 滑动窗口
            current = next;
        }

        // 最后还剩卷积核的3个元素：28、29、30
        float2 tail =
            *reinterpret_cast<const float2*>(
                &input[out0 + 32]
            );

        // 第一个输出
        sum0 += current.x * c_filter[28];
        sum0 += current.y * c_filter[29];
        sum0 += current.z * c_filter[30];

        // 第二个输出
        sum1 += current.y * c_filter[28];
        sum1 += current.z * c_filter[29];
        sum1 += current.w * c_filter[30];

        // 第三个输出
        sum2 += current.z * c_filter[28];
        sum2 += current.w * c_filter[29];
        sum2 += tail.x   * c_filter[30];

        // 第四个输出
        sum3 += current.w * c_filter[28];
        sum3 += tail.x   * c_filter[29];
        sum3 += tail.y   * c_filter[30];

        out[out0]     = sum0;
        out[out0 + 1] = sum1;
        out[out0 + 2] = sum2;
        out[out0 + 3] = sum3;
    }
    else
    {
        // 尾部不足4个输出，使用标量计算
        for (size_t r = 0; r < 4 && out0 + r < m; ++r)
        {
            float sum = 0.0f;

            for (size_t i = 0; i < k; ++i)
            {
                sum += input[out0 + r + i] * c_filter[i];
            }

            out[out0 + r] = sum;
        }
    }
}





int main()
{
    constexpr size_t N = 10'000'000;
    constexpr size_t K = 31;
    constexpr size_t M = N - K + 1;

    constexpr int BLOCK_SIZE = 256;

    // 每个线程负责4个输出
    constexpr size_t OUTPUTS_PER_THREAD = 4;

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
        convolution08<<<GRID_SIZE, BLOCK_SIZE>>>(
            d_out.data(),
            M,
            d_input.data(),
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
    std::cout << "========== convolution08 ==========\n";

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
