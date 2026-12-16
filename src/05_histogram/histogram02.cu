#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>
// 输入长度为n的数组,假设数组元素范围[0,255] 我们去统计数组中每个元素出现了多少次
__global__ void histogram02(unsigned int *out, const int *in, size_t n) //<<<256,256>>>
{
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + idx;

    // 计算每个线程负责哪些元素
    size_t totalthread = blockDim.x * gridDim.x;
    size_t q = n / totalthread; // 先给每个thread分q个元素
    size_t r = n % totalthread; // 还剩r个元素 r<totalthread
    int thread_length;
    if (tid < r)
        thread_length = q + 1;
    else
        thread_length = q; // 给前r个线程 每人多分一个

    size_t thread_start;
    if (tid < r)
        thread_start = (q + 1) * tid;
    else
        thread_start = (q + 1) * r + (tid - r) * q;

    size_t thread_end = thread_start + thread_length; // 这里是左闭右开 start可以取到 end取不到

    // 让每个block分别对自己负责的元素做直方图 然后再加起来
    extern __shared__ unsigned  int local_histogram[]; 
    local_histogram[idx] = 0;
    __syncthreads();
    for (size_t i =thread_start; i < thread_end; i++)
    {
        int value = in[i];
        atomicAdd(&local_histogram[value], 1u);
    }
    __syncthreads();
    atomicAdd(&out[idx], local_histogram[idx]);
}
void testHistogram(
    const char* name,
    const std::vector<int>& h_input,
    bool uniform)
{
    constexpr size_t N = 10'000'000;
    constexpr int GRID_SIZE = 256;
    constexpr int BLOCK_SIZE = 256;
    constexpr int BIN_COUNT = 256;
    constexpr int TEST_ITERS = 50;

    DeviceBuffer<int> d_input(N);
    DeviceBuffer<unsigned int> d_histogram(BIN_COUNT);

    d_input.copyFromHost(h_input);

    // Kernel 启动
    auto launch = [&]()
    {
        histogram02<<<
            GRID_SIZE,
            BLOCK_SIZE,
            BIN_COUNT * sizeof(unsigned int)
        >>>(
            d_histogram.data(),
            d_input.data(),
            N
        );
    };

    // 初始化
    CUDA_CHECK(cudaMemset(
        d_histogram.data(),
        0,
        BIN_COUNT * sizeof(unsigned int)
    ));

    // Warmup
    for (int i = 0; i < 5; ++i)
    {
        launch();
    }

    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    // 正式测试前清零
    CUDA_CHECK(cudaMemset(
        d_histogram.data(),
        0,
        BIN_COUNT * sizeof(unsigned int)
    ));

    // Benchmark
    float avg_time = benchmarkKernel(
        launch,
        0,
        TEST_ITERS
    );

    // 获取结果
    std::vector<unsigned int> h_histogram;
    d_histogram.copyToHost(h_histogram);

    // 正确性验证
    bool correct = true;
    unsigned long long total_count = 0;

    for (int i = 0; i < BIN_COUNT; ++i)
    {
        unsigned long long expected;

        if (uniform)
        {
            expected =
                (N / BIN_COUNT +
                (i < N % BIN_COUNT ? 1 : 0))
                * TEST_ITERS;
        }
        else
        {
            expected = (i == 7) ? N * TEST_ITERS : 0;
        }

        if (h_histogram[i] != expected)
        {
            correct = false;
        }

        total_count += h_histogram[i];
    }

    // 输入读取逻辑带宽
    double bandwidth =
        static_cast<double>(N * sizeof(int))
        / (avg_time * 1e6);

    // 输出
    std::cout << "\n========== " << name << " ==========\n";

    std::cout << "N: " << N << '\n';
    std::cout << "Grid Size: " << GRID_SIZE << '\n';
    std::cout << "Block Size: " << BLOCK_SIZE << '\n';
    std::cout << "Tile Size: " << BIN_COUNT << '\n';

    std::cout << "Total Count: "
              << total_count << '\n';

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL") << '\n';

    std::cout << "Average Time: "
              << avg_time << " ms\n";

    std::cout << "Input Read Bandwidth: "
              << bandwidth << " GB/s\n";

    std::cout << "First 8 Bins: ";

    for (int i = 0; i < 8; ++i)
    {
        std::cout << h_histogram[i] << " ";
    }

    std::cout << '\n';
}
int main()
{
    constexpr size_t N = 10'000'000;

    std::vector<int> h_input(N);

    // =================================
    // Test 1：均匀分布
    // =================================

    for (size_t i = 0; i < N; ++i)
    {
        h_input[i] = i % 256;
    }

    testHistogram(
        "Uniform Distribution",
        h_input,
        true
    );

    // =================================
    // Test 2：高度集中分布
    // =================================

    for (size_t i = 0; i < N; ++i)
    {
        h_input[i] = 7;
    }

    testHistogram(
        "Concentrated Distribution",
        h_input,
        false
    );

    return 0;
}