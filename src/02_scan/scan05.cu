#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
__global__ void scan05_1(float *a, float *block_sums, const float *b, size_t n)
{
    size_t elementsPerBlock = n / gridDim.x;
    extern __shared__ float data[]; // kernel启动的时候配置 大小为sizeof(float)*elementsPerBlock*2
    float *data_0 = data;
    float *data_1 = data + elementsPerBlock;

    size_t idx = threadIdx.x;

    // 需要表示一下每个blcok负责元素的范围.   block0:0-------elementsPerBlock-1  block1:elementsPerBlock-------2*elementsPerBlock-1
    size_t block_start = blockIdx.x * elementsPerBlock;
    if (block_start >= n)
    {
        return;
    }

    size_t block_end = block_start + elementsPerBlock;
    // global->shared
    for (size_t i = block_start + idx; i < block_end; i += blockDim.x)
    {
        size_t shared_idx = i - block_start;

        data_0[shared_idx] = b[i];
        data_1[shared_idx] = b[i];
    }
    __syncthreads();
    // 向上归约
    for (size_t i = 2; i <= elementsPerBlock; i *= 2)
    {
        for (size_t j = block_start + idx; j < block_end; j += blockDim.x)
        {
            if ((j + 1 - block_start) % i == 0)
            {
                data_0[j - block_start] = data_0[j - block_start] + data_0[j - block_start - (i / 2)];
            }
        }
        __syncthreads();
    }

    if (idx == 0)
    {
        block_sums[blockIdx.x] = data_0[elementsPerBlock - 1];
        data_0[elementsPerBlock - 1] = 0;
    }
    __syncthreads();
    // 向下扫描
    for (size_t i = elementsPerBlock; i > 1; i /= 2)
    {
        for (size_t j = block_start + idx; j < block_end; j += blockDim.x)
        {
            if ((j + 1 - block_start) % i == 0)
            {
                float temp;
                temp = data_0[j - block_start];
                data_0[j - block_start] = data_0[j - block_start - (i / 2)] + data_0[j - block_start];
                data_0[j - block_start - (i / 2)] = temp;
            }
        }
        __syncthreads();
    }

    // 加原数组
    for (size_t i = idx; i < elementsPerBlock; i += blockDim.x)
    {
        a[block_start + i] = data_0[i] + data_1[i];
    }
}

__global__ void scan05_2(float *a, const float *b, size_t n)
{
    extern __shared__ float data[];
    float *src = data;     // data的前半部分
    float *dst = data + n; // data的后半部分
    size_t idx = threadIdx.x;
    for (size_t i = idx; i < n; i += blockDim.x)
    {
        src[i] = b[i];
    } // 把b读入src
    __syncthreads(); // 此时src保存了b

    for (int offset = 1; offset < n; offset *= 2)
    {
        for (int i = idx; i < n; i += blockDim.x)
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
        float *temp = src;
        src = dst;
        dst = temp;
    }
    for (size_t i = idx; i < n; i += blockDim.x)
    {
        a[i] = src[i];
    }
}

__global__ void scan05_3(float *a, const float *block_prefix, size_t n)
{
    size_t elementsPerBlock = n / gridDim.x;

    size_t idx = threadIdx.x;
    size_t block_start = blockIdx.x * elementsPerBlock;

    __shared__ float block_offset;

    if (idx == 0)
    {
        if (blockIdx.x == 0)
        {
            block_offset = 0.0f;
        }
        else
        {
            block_offset = block_prefix[blockIdx.x - 1];
        }
    }

    __syncthreads();

    // 将 Block Offset 加到当前 Block 的局部前缀和
    for (size_t i = idx; i < elementsPerBlock; i += blockDim.x)
    {
        a[block_start + i] += block_offset;
    }
}

int main()
{
    constexpr size_t N = 65536;
    constexpr int GRID_SIZE = 256;
    constexpr int BLOCK_SIZE = 256;

    // 1. 准备输入数据
    std::vector<float> h_in(N);

    for (size_t i = 0; i < N; ++i)
    {
        h_in[i] = static_cast<float>((i % 7) + 1);
    }

    // 2. CPU Reference：Inclusive Scan
    std::vector<double> cpu_out(N);

    double sum = 0.0;

    for (size_t i = 0; i < N; ++i)
    {
        sum += h_in[i];
        cpu_out[i] = sum;
    }

    // 3. 分配 GPU 显存
    DeviceBuffer<float> d_in(N);
    DeviceBuffer<float> d_out(N);
    DeviceBuffer<float> d_block_sums(GRID_SIZE);
    DeviceBuffer<float> d_block_prefix(GRID_SIZE);

    d_in.copyFromHost(h_in);

    // 4. 计算 Shared Memory 大小
    const size_t elementsPerBlock = N / GRID_SIZE;

    const size_t shared_bytes_1 =
        2 * elementsPerBlock * sizeof(float);

    const size_t shared_bytes_2 =
        2 * GRID_SIZE * sizeof(float);

    // 5. 三个 Kernel 的启动
    auto launch_scan = [&]()
    {
        // Kernel 1：每个 Block 独立执行 Blelloch Scan
        scan05_1<<<GRID_SIZE, BLOCK_SIZE, shared_bytes_1>>>(
            d_out.data(),
            d_block_sums.data(),
            d_in.data(),
            N);

        // Kernel 2：对 Block 总和执行 Hillis-Steele Inclusive Scan
        scan05_2<<<1, GRID_SIZE, shared_bytes_2>>>(
            d_block_prefix.data(),
            d_block_sums.data(),
            GRID_SIZE);

        // Kernel 3：添加 Block Offset
        scan05_3<<<GRID_SIZE, BLOCK_SIZE>>>(
            d_out.data(),
            d_block_prefix.data(),
            N);
    };

    // 6. 预热 + 多次迭代计时
    float avg_ms = benchmarkKernel(launch_scan, 5, 50);

    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    // 7. 拷回结果
    std::vector<float> gpu_out;
    d_out.copyToHost(gpu_out);

    // 8. 正确性验证
    bool is_correct = true;

    for (size_t i = 0; i < N; ++i)
    {
        double expected = cpu_out[i];
        double actual = static_cast<double>(gpu_out[i]);

        double tolerance =
            std::max(1e-3, std::abs(expected) * 1e-5);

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
    // Kernel 1：读取输入、写入局部结果、写入 Block 总和
    // Kernel 2：读取 Block 总和、写入 Block 前缀和
    // Kernel 3：读取局部结果、读取 Block Offset、写回最终结果

    const double total_bytes =
        (4.0 * N + 4.0 * GRID_SIZE ) * sizeof(float);

    const double bandwidth_gb_s =
        (total_bytes / 1e9) /
        (static_cast<double>(avg_ms) / 1000.0);

    // 10. 输出结果
    if (is_correct)
    {
        std::cout << "计算正确！\n";
        std::cout << "最终前缀和: " << gpu_out[N - 1] << '\n';
    }
    else
    {
        std::cout << "计算错误！\n";
    }

    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return is_correct ? 0 : 1;
}