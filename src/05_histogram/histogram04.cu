#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__global__ void histogram04(unsigned int *out, const int *in, size_t n)
{
    size_t idx = threadIdx.x;
    size_t tid = blockIdx.x * blockDim.x + idx;
    size_t total_threads = gridDim.x * blockDim.x;
    extern __shared__ unsigned int local_histogram[];
    local_histogram[idx] = 0;
    __syncthreads();
    size_t max_elements = n / total_threads + (n % total_threads != 0);

    for (size_t k = 0; k < max_elements; ++k)
    {
        // 当前线程本轮负责的全局位置
        size_t pos = tid + k * total_threads;

        // 判断当前线程是否还有有效数据
        bool valid = pos < n;

        // Warp 级同步投票
        unsigned int valid_mask =
            __ballot_sync(0xffffffff, valid);

        if (valid)
        {
            // 读取数据
            int value = in[pos];

            // 找到数值相同的 Lane
            unsigned int peers =
                __match_any_sync(valid_mask, value);

            // 统计相同线程数量
            unsigned int count = __popc(peers);

            // 选出 Leader
            int leader = __ffs(peers) - 1;

            // 获取当前 Lane 编号
            int lane_id = idx % 32;

            // 只有 Leader 执行 Atomic
            if (lane_id == leader)
            {
                atomicAdd(
                    &local_histogram[value],
                    count);
            }
        }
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

    // 初始化 Histogram
    CUDA_CHECK(cudaMemset(
        d_histogram.data(),
        0,
        BIN_COUNT * sizeof(unsigned int)
    ));

    // Kernel 启动
    auto launch = [&]()
    {
        histogram04<<<
            GRID_SIZE,
            BLOCK_SIZE,
            BIN_COUNT * sizeof(unsigned int)
        >>>(
            d_histogram.data(),
            d_input.data(),
            N
        );
    };

    // Warmup
    for (int i = 0; i < 5; ++i)
        launch();

    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    // 清零，正式测试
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
            correct = false;

        total_count += h_histogram[i];
    }

    // 计算逻辑读取带宽
    double bandwidth =
        static_cast<double>(N * sizeof(int))
        / (avg_time * 1e6);

    std::cout << "\n========== " << name << " ==========\n";

    std::cout << "N: " << N << '\n';
    std::cout << "Grid Size: " << GRID_SIZE << '\n';
    std::cout << "Block Size: " << BLOCK_SIZE << '\n';

    std::cout << "Total Count: " << total_count << '\n';

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL") << '\n';

    std::cout << "Average Time: "
              << avg_time << " ms\n";

    std::cout << "Input Read Bandwidth: "
              << bandwidth << " GB/s\n";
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