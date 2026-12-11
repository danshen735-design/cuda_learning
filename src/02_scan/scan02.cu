
#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

// ============================================================
// Kernel 1：每个 Block 对自己的连续区间执行 Hillis-Steele
// ============================================================

__global__ void local_scan_and_sum(
    float *out,
    float *block_sums,
    const float *in,
    size_t n)
{
    extern __shared__ float data[];

    const size_t idx = threadIdx.x;

    // 每个 Block 负责的最大元素数量
    const size_t chunk =
        (n + gridDim.x - 1) / gridDim.x;

    float *src = data;
    float *dst = data + chunk;

    // 1. 计算当前 Block 的数据范围
    const size_t block_start = blockIdx.x * chunk;

    const size_t remaining = n - block_start;

    const size_t block_len =
        (remaining < chunk) ? remaining : chunk;

    // 2. 将当前 Block 的数据加载到 Shared Memory
    // 一个线程可以处理多个元素
    for (size_t i = idx; i < block_len; i += blockDim.x)
    {
        src[i] = in[block_start + i];
    }

    __syncthreads();

    // 3. Hillis-Steele Inclusive Scan
    for (size_t offset = 1; offset < block_len; offset *= 2)
    {
        for (size_t i = idx; i < block_len; i += blockDim.x)
        {
            if (i >= offset)
            {
                dst[i] = src[i] + src[i - offset];
            }
            else
            {
                dst[i] = src[i];
            }
        }

        __syncthreads();

        // 交换 src 和 dst
        float *temp = src;
        src = dst;
        dst = temp;
    }

    // 4. 将局部前缀和写入 Global Memory
    for (size_t i = idx; i < block_len; i += blockDim.x)
    {
        out[block_start + i] = src[i];
    }

    // 5. 保存当前 Block 的最终前缀和
    if (idx == 0)
    {
        block_sums[blockIdx.x] = src[block_len - 1];
    }
}

// ============================================================
// Kernel 2：计算前面所有 Block 的总和并修正局部前缀和
// ============================================================

__global__ void add_block_offsets(
    float *out,
    const float *block_sums,
    size_t n)
{
    __shared__ float block_offset;

    // 1. 每个 Block 的 0 号线程计算前面所有 Block 的总和
    if (threadIdx.x == 0)
    {
        float sum = 0.0f;

        for (size_t i = 0; i < blockIdx.x; ++i)
        {
            sum += block_sums[i];
        }

        block_offset = sum;
    }

    __syncthreads();

    // 2. 计算当前 Block 的数据范围
    const size_t chunk =
        (n + gridDim.x - 1) / gridDim.x;

    const size_t block_start = blockIdx.x * chunk;

    const size_t remaining = n - block_start;

    const size_t block_len =
        (remaining < chunk) ? remaining : chunk;

    // 3. 每个线程处理自己负责的元素
    for (size_t i = threadIdx.x; i < block_len; i += blockDim.x)
    {
        out[block_start + i] += block_offset;
    }
}

// ============================================================
// Main
// ============================================================

int main()
{
    size_t N = 10'000'000;
    int BLOCK_SIZE = 256;
    int GRID_SIZE = 2048;
    
    // 1. 准备输入数据
    std::vector<float> h_in(N);

    for (size_t i = 0; i < N; ++i)
    {
        h_in[i] = static_cast<float>(i);
    }

    // 2. CPU Reference：Inclusive Scan
    std::vector<double> cpu_out(N);

    double cpu_sum = 0.0;

    for (size_t i = 0; i < N; ++i)
    {
        cpu_sum += h_in[i];
        cpu_out[i] = cpu_sum;
    }

    // 3. 申请 GPU 显存
    DeviceBuffer<float> d_in(N);
    DeviceBuffer<float> d_out(N);
    DeviceBuffer<float> d_block_sums(GRID_SIZE);

    d_in.copyFromHost(h_in);

    // 4. 计算动态共享内存大小
    const size_t chunk =
        (N + GRID_SIZE - 1) / GRID_SIZE;

    const size_t shared_bytes =
        2 * chunk * sizeof(float);

    // 5. 启动两个 Kernel
    auto launch_scan = [&]()
    {
        local_scan_and_sum<<<GRID_SIZE, BLOCK_SIZE, shared_bytes>>>(
            d_out.data(),
            d_block_sums.data(),
            d_in.data(),
            N);

        CUDA_CHECK_LAST();

        add_block_offsets<<<GRID_SIZE, BLOCK_SIZE>>>(
            d_out.data(),
            d_block_sums.data(),
            N);

        CUDA_CHECK_LAST();
    };

    // 6. Benchmark：预热 5 次，正式测试 50 次
    float avg_ms = benchmarkKernel(launch_scan, 5, 50);

    CUDA_CHECK(cudaDeviceSynchronize());

    // 7. 拷回结果
    std::vector<float> gpu_out;
    d_out.copyToHost(gpu_out);

    // 8. 正确性验证
    bool is_correct = true;

    for (size_t i = 0; i < N; ++i)
    {
        const double expected = cpu_out[i];
        const double actual = gpu_out[i];

        const double tolerance =
            std::max(1e-3, std::abs(expected) * 1e-4);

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

    // 9. 有效带宽估算
    // Kernel 1：读取输入、写入局部前缀和
    // Kernel 2：读取局部前缀和、写回全局前缀和
    const double total_bytes =
        static_cast<double>(N) * sizeof(float) * 4.0;

    const double bandwidth_gb_s =
        (total_bytes / 1e9) / (avg_ms / 1000.0);

    if (is_correct)
    {
        std::cout << "计算正确！\n";
        std::cout << "最终前缀和: " << gpu_out[N - 1] << '\n';
    }

    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return is_correct ? 0 : 1;
}
/*
瓶颈:
1.每个block的共享内存太大了,这里每个 Block 需要：39064 Bytes  这样会导致每个SM上可以驻留的block很少 影响占用率 
2.大量 Shared Memory 读写和同步.  在Hillis-Steele算法中,每一轮都需要block级别的同步,都需要大量的共享内存的读写
3.Global Memory 访问量 我们在第一个kernel中从全局内存读取一次 写入一次 第二个也是  但最好的算法应该总共只读一次,写一次






*/