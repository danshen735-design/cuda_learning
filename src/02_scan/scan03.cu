
#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

// ============================================================
// Kernel 1：线程局部前缀和 + Hillis-Steele
// ============================================================

__global__ void local_scan_and_sum(
    float *out,
    float *block_sums,
    const float *in,
    size_t n)
{
    extern __shared__ float data[];

    // 1. 计算当前 Block 负责的数据范围
    const size_t chunk =
        (n + gridDim.x - 1) / gridDim.x;

    const size_t block_start = blockIdx.x * chunk;

    if (block_start >= n)
    {
        if (threadIdx.x == 0)
        {
            block_sums[blockIdx.x] = 0.0f;
        }
        return;
    }

    const size_t remaining = n - block_start;

    const size_t block_len =
        (remaining < chunk) ? remaining : chunk;

    // 2. Shared Memory 分成三个区域
    float *values = data;
    float *src = data + chunk;
    float *dst = src + blockDim.x;

    const size_t idx = threadIdx.x;

    // 3. 将当前 Block 的输入数据加载到 Shared Memory
    for (size_t i = idx; i < block_len; i += blockDim.x)
    {
        values[i] = in[block_start + i];
    }

    __syncthreads();

    // 4. 每个线程负责一段连续的数据
    const size_t thread_chunk =
        (block_len + blockDim.x - 1) / blockDim.x;

    const size_t thread_start = idx * thread_chunk;

    const size_t thread_len =
        (thread_start < block_len)
            ? ((block_len - thread_start < thread_chunk)
                   ? block_len - thread_start
                   : thread_chunk)
            : 0;

    // 5. 每个线程计算自己负责的数据总和
    float local_sum = 0.0f;

    for (size_t i = 0; i < thread_len; ++i)
    {
        local_sum += values[thread_start + i];
    }

    src[idx] = local_sum;

    __syncthreads();

    // 6. 对 256 个线程的局部总和执行 Hillis-Steele
    for (size_t offset = 1; offset < blockDim.x; offset *= 2)
    {
        if (idx >= offset)
        {
            dst[idx] = src[idx] + src[idx - offset];
        }
        else
        {
            dst[idx] = src[idx];
        }

        __syncthreads();

        float *temp = src;
        src = dst;
        dst = temp;
    }

    // 7. 每个线程计算自己负责的数据的局部前缀和
    float running = 0.0f;

    for (size_t i = 0; i < thread_len; ++i)
    {
        running += values[thread_start + i];
        values[thread_start + i] = running;
    }
    __syncthreads();
    // 8. 写出当前 Block 的局部前缀和
    for (size_t i = idx; i < block_len; i += blockDim.x)
    {
        const size_t owner = i / thread_chunk;

        const float thread_offset =
            (owner == 0) ? 0.0f : src[owner - 1];

        out[block_start + i] =
            values[i] + thread_offset;
    }

    // 9. 保存当前 Block 的总和
    if (idx == 0)
    {
        block_sums[blockIdx.x] = src[blockDim.x - 1];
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

    // 1. 计算当前 Block 前面所有 Block 的总和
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

    // 2. 计算当前 Block 负责的数据范围
    const size_t chunk =
        (n + gridDim.x - 1) / gridDim.x;

    const size_t block_start = blockIdx.x * chunk;

    if (block_start >= n)
    {
        return;
    }

    const size_t remaining = n - block_start;

    const size_t block_len =
        (remaining < chunk) ? remaining : chunk;

    // 3. 将前面 Block 的总和加到当前 Block 的局部前缀和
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
        (chunk + 2 * BLOCK_SIZE) * sizeof(float);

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

    // 9. 计算有效带宽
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
