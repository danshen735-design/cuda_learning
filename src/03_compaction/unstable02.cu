#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

// Warp Aggregated Atomics
__global__ void compact02(
    int *out,
    int *count,
    const int *in,
    size_t n)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    bool predicate = (tid < n) && (in[tid] > 0);

    unsigned int mask = __ballot_sync(0xffffffffu, predicate);
    // 在一个warp里 满足条件(tid<n且元素大于0)的thread的predicate为1,否则为0;把0,1
    // 把0,1存在32位整数,一个thread的predicate存在一位上 thread0存在第一位(最左边是第一位)
    // thread1存在第二位,以此类推
    int selected_count = __popc(mask);
    //_popc()求出32位整数有几个1
    int lane_id = threadIdx.x % 32;
    unsigned int lower_mask = (1u << lane_id) - 1;
    int rank = __popc(mask & lower_mask);
    // 计算出一个warp里第lane_id个线程前面有几个线程满足条件
    int base = 0;
    if (selected_count > 0)
    {
     
        if (lane_id == 0)
        {
            base = atomicAdd(count, selected_count); // 原子加返回的是旧值,不是加后的值
        }

        
        base = __shfl_sync(0xffffffffu, base, 0); // 让同一个warp里所有的thread获得lane0获得的值
    }

    if (predicate)
    {
        int pos = base + rank;
        out[pos] = in[tid];
    }
}

int main()
{
    constexpr size_t N = 10'000'000;
    constexpr int BLOCK_SIZE = 256;
    constexpr int GRID_SIZE = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // 1. 准备输入数据（50% 正数，50% 负数）
    std::vector<int> h_in(N);

    for (size_t i = 0; i < N; ++i)
    {
        if (i % 2 == 0)
            h_in[i] = static_cast<int>(i + 1);
        else
            h_in[i] = -static_cast<int>(i + 1);
    }

    // 2. 分配 GPU 显存
    DeviceBuffer<int> d_in(N);
    DeviceBuffer<int> d_out(N);
    DeviceBuffer<int> d_count(1);

    d_in.copyFromHost(h_in);

    // 3. 封装 Kernel 启动
    auto launch_compact = [&]()
    {
        // 每次运行前清零计数器
        CUDA_CHECK(cudaMemset(d_count.data(), 0, sizeof(int)));

        compact02<<<GRID_SIZE, BLOCK_SIZE>>>(
            d_out.data(),
            d_count.data(),
            d_in.data(),
            N);
    };

    // 4. 预热 + 多次迭代计时
    float avg_ms = benchmarkKernel(launch_compact, 5, 50);

    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. 拷回压缩后的元素数量
    std::vector<int> h_count(1);

    d_count.copyToHost(h_count);

    int compacted_size = h_count[0];

    // 6. 计算有效带宽
    // 输入读取 N 个 int
    // 输出写入 compacted_size 个 int

    const double total_bytes =
        (static_cast<double>(N) + compacted_size) * sizeof(int);

    const double bandwidth_gb_s =
        (total_bytes / 1e9) /
        (static_cast<double>(avg_ms) / 1000.0);

    // 7. 输出性能数据
    std::cout << "压缩前元素数量: " << N << '\n';

    std::cout << "压缩后元素数量: "
              << compacted_size << '\n';

    std::cout << "保留比例: "
              << static_cast<double>(compacted_size) / N * 100.0
              << "%\n";

    std::cout << "平均用时: " << avg_ms << " ms\n";

    std::cout << "有效带宽: "
              << bandwidth_gb_s << " GB/s\n";

    return 0;
}