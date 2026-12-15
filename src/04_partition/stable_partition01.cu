#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__global__ void computeBlockLocalPrefix(int *block_sum, int *local_prefix, const int *in, size_t n)
{
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + idx;
    // 计算每个线程负责元素的范围
    size_t total_threads = gridDim.x * blockDim.x;
    size_t q = n / total_threads;
    size_t r = n % total_threads;
    size_t elements_for_thread = q + (tid < r ? 1 : 0);
    size_t extra_before = (tid < r ? tid : r);
    size_t thread_start = tid * q + extra_before;
    size_t thread_end = thread_start + elements_for_thread;

    // 计算每个线程负责的元素有几个是大于0的,用thread_count去记录
    size_t thread_count = 0;
    for (size_t i = thread_start; i <thread_end; i++)
    {
        if (in[i] > 0)
            thread_count++;
    }

    // 把thread_count写入共享内存
    extern __shared__ int scan[]; // 这个动态数组的大小与blockDim相同,在启动kernel的时候确定
    scan[idx] = thread_count;
    __syncthreads();
    // 对scan做向上归约
    for (int offset = 2; offset <= blockDim.x; offset *= 2)
    {
        if ((idx + 1) % offset == 0)
            scan[idx] = scan[idx] + scan[idx - offset / 2];
        __syncthreads();
    }
    // 先把scan的最后一个元素赋给block_sum然后再取0
    if (idx == 0)
    {
        block_sum[blockIdx.x] = scan[blockDim.x - 1];
        scan[blockDim.x - 1] = 0;
    }
    __syncthreads();
    // 向下sweep得到exclusive前缀和,即在一个block中,每个线程前面有多少个大于0的元素
    for (int offset = blockDim.x; offset >= 2; offset /= 2)
    {
        if ((idx + 1) % offset == 0)
        {
            int temp = scan[idx];
            scan[idx] = scan[idx] + scan[idx - offset / 2];
            scan[idx - offset / 2] = temp;
        }
        __syncthreads();
    }
    // 计算个block中符合要求的元素填入最终压缩数组的相当位置
    int thread_offset = scan[idx];
    int local_count = 0;
    for (size_t i = thread_start; i < thread_end; ++i)
    {
        local_prefix[i] = thread_offset + local_count;
        if (in[i] > 0)
        {
            local_count++;
        }
    }
}

__global__ void computeBlockOffsets(int *block_offset, int *count, const int *block_sum, size_t n)

{

    size_t idx = threadIdx.x;
    extern __shared__ int data[]; // 动态数组 长度等于第一个核函数启动时block的数量
    data[idx] = block_sum[idx];
    __syncthreads();
    for (int offset = 2; offset <= blockDim.x; offset *= 2)
    {
        if ((idx + 1) % offset == 0)
            data[idx] = data[idx] + data[idx - offset / 2];
        __syncthreads();
    }

    if (idx == 0)
    {
        count[0] = data[blockDim.x - 1];
        data[blockDim.x - 1] = 0;
    }
    __syncthreads();
    for (int offset = blockDim.x; offset >= 2; offset /= 2)
    {
        if ((idx + 1) % offset == 0)
        {
            int temp = data[idx];
            data[idx] = data[idx] + data[idx - offset / 2];
            data[idx - offset / 2] = temp;
        }
        __syncthreads();
    }
    block_offset[idx] = data[idx];
}

__global__ void scatterStablePartition(int *out, const int *in, const int *local_prefix, const int *block_offset, const int *count, size_t n)
{
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + idx;

    // 每个线程负责的元素范围
    size_t total_threads = gridDim.x * blockDim.x;
    size_t q = n / total_threads;
    size_t r = n % total_threads;
    size_t elements_for_thread = q + (tid < r ? 1 : 0);
    size_t extra_before = (tid < r ? tid : r);
    size_t thread_start =tid * q + extra_before;
    size_t thread_end =thread_start + elements_for_thread;

    // 当前 Block 之前的正数总数
    size_t block_prefix = block_offset[blockIdx.x];

    // 遍历当前线程负责的元素
    for (size_t i = thread_start; i < thread_end; ++i)
    {
        // 当前元素之前，整个数组中有多少个正数
        size_t global_prefix =
            block_prefix + local_prefix[i];

        size_t pos;

        if (in[i] > 0)
        {
            // 正数放在前半部分
            pos = global_prefix;
        }
        else
        {
            // 非正数放在后半部分
            pos = count[0] + i - global_prefix;
        }

        out[pos] = in[i];
    }
}

int main()
{
    // ============================
    // 1. 参数设置
    // ============================

    constexpr size_t N = 10'000'000;

    constexpr int GRID_SIZE = 256;
    constexpr int BLOCK_SIZE = 256;

    constexpr int WARMUP = 5;
    constexpr int TEST_ITERS = 50;

    // ============================
    // 2. 创建输入数组
    // ============================

    std::vector<int> h_in(N);

    for (size_t i = 0; i < N; ++i)
    {
        if (i % 4 == 0)
            h_in[i] = 0;
        else if (i % 2 == 0)
            h_in[i] = static_cast<int>(i);
        else
            h_in[i] = -static_cast<int>(i);
    }

    // ============================
    // 3. CPU Reference
    // ============================

    std::vector<int> h_ref;
    h_ref.reserve(N);

    // 先放正数
    for (size_t i = 0; i < N; ++i)
    {
        if (h_in[i] > 0)
            h_ref.push_back(h_in[i]);
    }

    size_t positive_count = h_ref.size();

    // 再放非正数
    for (size_t i = 0; i < N; ++i)
    {
        if (h_in[i] <= 0)
            h_ref.push_back(h_in[i]);
    }

    // ============================
    // 4. GPU 内存分配
    // ============================

    DeviceBuffer<int> d_in(N);
    DeviceBuffer<int> d_out(N);

    DeviceBuffer<int> d_local_prefix(N);

    DeviceBuffer<int> d_block_sum(GRID_SIZE);
    DeviceBuffer<int> d_block_offset(GRID_SIZE);

    DeviceBuffer<int> d_count(1);

    d_in.copyFromHost(h_in);

    // ============================
    // 5. 定义三个 Kernel 的启动流程
    // ============================

    auto launch_kernels = [&]()
    {
        // Kernel 1：计算 Block 内部前缀和
        computeBlockLocalPrefix<<<
            GRID_SIZE,
            BLOCK_SIZE,
            BLOCK_SIZE * sizeof(int)
        >>>(
            d_block_sum.data(),
            d_local_prefix.data(),
            d_in.data(),
            N
        );

        // Kernel 2：计算 Block 偏移量和正数总数
        computeBlockOffsets<<<
            1,
            GRID_SIZE,
            GRID_SIZE * sizeof(int)
        >>>(
            d_block_offset.data(),
            d_count.data(),
            d_block_sum.data(),
            GRID_SIZE
        );

        // Kernel 3：Stable Partition
        scatterStablePartition<<<
            GRID_SIZE,
            BLOCK_SIZE
        >>>(
            d_out.data(),
            d_in.data(),
            d_local_prefix.data(),
            d_block_offset.data(),
            d_count.data(),
            N
        );
    };

    // ============================
    // 6. Benchmark
    // ============================

    float avg_time = benchmarkKernel(
        launch_kernels,
        WARMUP,
        TEST_ITERS
    );

    // ============================
    // 7. 拷贝结果回 CPU
    // ============================

    std::vector<int> h_out;
    std::vector<int> h_count;

    d_out.copyToHost(h_out);
    d_count.copyToHost(h_count);

    // ============================
    // 8. 正确性验证
    // ============================

    bool correct = true;

    if (h_out.size() != h_ref.size())
    {
        correct = false;
    }
    else
    {
        for (size_t i = 0; i < N; ++i)
        {
            if (h_out[i] != h_ref[i])
            {
                std::cout << "Mismatch at index: " << i << '\n';
                std::cout << "GPU: " << h_out[i] << '\n';
                std::cout << "CPU: " << h_ref[i] << '\n';

                correct = false;
                break;
            }
        }
    }

    if (static_cast<size_t>(h_count[0]) != positive_count)
        correct = false;

    // ============================
    // 9. 计算逻辑带宽
    // ============================

    /*
       Kernel 1:
           读取 in 两次
           写入 local_prefix 一次

       Kernel 3:
           读取 in 一次
           读取 local_prefix 一次
           写入 out 一次

       合计：
           6 * N * sizeof(int)

       不包含 block_sum、block_offset 等小型辅助数组。
    */

    double logical_bytes =
        6.0 * N * sizeof(int);

    double bandwidth =
        logical_bytes / (avg_time * 1e6);

    // ============================
    // 10. 输出结果
    // ============================

    std::cout << "\n========== Stable Partition ==========\n";

    std::cout << "N: " << N << '\n';

    std::cout << "Grid Size: " << GRID_SIZE << '\n';

    std::cout << "Block Size: " << BLOCK_SIZE << '\n';

    std::cout << "Total Threads: "
              << GRID_SIZE * BLOCK_SIZE << '\n';

    std::cout << "Positive Count: "
              << h_count[0] << '\n';

    std::cout << "Non-positive Count: "
              << N - positive_count << '\n';

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL") << '\n';

    std::cout << "Average Time: "
              << avg_time << " ms\n";

    std::cout << "Logical Bandwidth: "
              << bandwidth << " GB/s\n";

    std::cout << "\nFirst 20 Elements:\n";

    for (size_t i = 0; i < 20 && i < N; ++i)
    {
        std::cout << h_out[i] << " ";
    }

    std::cout << '\n';

    std::cout << "======================================\n";

    return correct ? 0 : 1;
}