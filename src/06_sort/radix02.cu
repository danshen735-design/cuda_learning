#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__global__ void radix_histogram(unsigned int *hist, const unsigned int *input, size_t n, unsigned int shift)
//<<<256,256>>> 每个线程处理一个元素
{
    size_t idx = threadIdx.x;
    size_t tid = idx + blockDim.x * blockIdx.x;

    __shared__ unsigned int local_hist[16]; // 给每个block分16个桶去统计
    if (idx < 16)
        local_hist[idx] = 0;
    __syncthreads(); // 清洗桶的数据 初始化

    if (tid < n)
    {
        unsigned int digit = (input[tid] >> shift) & 0xF; // 0xF等价于00000000 00000000 00000000 00001111

        atomicAdd(&local_hist[digit], 1);
    }
    __syncthreads();

    if (idx < 16)
    {
        hist[blockIdx.x * 16 + idx] = local_hist[idx];
    } // 把数据存到全局内存里
}

__global__ void radix_block_scan(unsigned int *block_offset, unsigned int *bucket_total, const unsigned int *hist)
//<<<16,256>>>
{
    __shared__ unsigned int data[256];
    size_t idx = threadIdx.x;
    size_t bucket = blockIdx.x;

    data[idx] = hist[idx * 16 + bucket];
    __syncthreads(); // 把hist读入data里面

    // 向上归约
    for (size_t i = 2; i <= 256; i *= 2)
    {
        size_t j = idx;
        if ((j + 1) % i == 0)
        {
            data[j] = data[j] + data[j - (i / 2)];
        }

        __syncthreads();
    }

    if (idx == 0)
    {
        bucket_total[blockIdx.x] = data[255];
        data[255] = 0;
    }

    __syncthreads();
    // 向下扫描
    for (size_t i = 256; i > 1; i /= 2)
    {
        size_t j = idx;
        if ((j + 1) % i == 0)
        {
            unsigned int temp;
            temp = data[j];
            data[j] = data[j - (i / 2)] + data[j];
            data[j - (i / 2)] = temp;
        }
        __syncthreads();
    }

    block_offset[idx * 16 + bucket] = data[idx];
}

__global__ void radix_bucket_scan(unsigned int *bucket_base, const unsigned int *bucket_total)
{
    __shared__ unsigned int data[16];
    size_t idx = threadIdx.x;
    data[idx] = bucket_total[idx];
    __syncthreads();

    for (size_t i = 2; i <= 16; i *= 2)
    {
        size_t j = idx;

        if ((j + 1) % i == 0)
        {
            data[j] += data[j - i / 2];
        }

        __syncthreads();
    }

    // 保存总数量，并将根节点置零
    if (idx == 0)
    {
        data[15] = 0;
    }

    __syncthreads();

    for (size_t i = 16; i > 1; i /= 2)
    {
        size_t j = idx;

        if ((j + 1) % i == 0)
        {
            unsigned int temp = data[j];

            data[j] = data[j - i / 2] + data[j];

            data[j - i / 2] = temp;
        }

        __syncthreads();
    }

    bucket_base[idx] = data[idx];
}

__global__ void radix_scatter(
    unsigned int *output,
    const unsigned int *input,
    const unsigned int *bucket_base,
    const unsigned int *block_offset,
    size_t n,
    unsigned int shift)
/*
ouput:输出数组
input:输入数组
bucket_base:每个桶在输出数组的位置
block_offset:某个 Block 在某个桶内部，应该从哪个相对位置开始写入
n:输入数组的长度
shift:当前是对哪个4bit位置做稳定排序
*/
{
    extern __shared__ unsigned int shared[];

    unsigned int *sdata = shared;
    unsigned int *digit = shared + blockDim.x;

    size_t idx = threadIdx.x;
    size_t tid = blockIdx.x * blockDim.x + idx;

    // 1. 加载数据和对应的桶编号
    if (tid < n)
    {
        sdata[idx] = input[tid];

        digit[idx] = (input[tid] >> shift) & 0xF;
    }

    __syncthreads();

    // 2. 计算Local Rank
    if (tid < n)
    {
        unsigned int local_rank = 0;

        for (size_t i = 0; i < idx; ++i)
        {
            if (digit[i] == digit[idx])
            {
                ++local_rank;
            }
        }

        // 3. 计算最终写入位置
        unsigned int d = digit[idx];

        size_t dst =
            bucket_base[d] +
            block_offset[blockIdx.x * 16 + d] +
            local_rank;

        // 4. 写入输出数组
        output[dst] = sdata[idx];
    }
}

int main()
{
    constexpr size_t BLOCK_SIZE = 256;
    constexpr size_t GRID_SIZE = 256;
    constexpr size_t RADIX = 16;
    constexpr size_t N = GRID_SIZE * BLOCK_SIZE;

    // 1. 生成测试数组
    std::vector<unsigned int> h_input(N);

    for (size_t i = 0; i < N; ++i)
    {
        h_input[i] = N - i;
    }
    // 2. 分配GPU显存
    DeviceBuffer<unsigned int> d_original(N);
    DeviceBuffer<unsigned int> d_input(N);
    DeviceBuffer<unsigned int> d_output(N);

    DeviceBuffer<unsigned int> d_hist(GRID_SIZE * RADIX);
    DeviceBuffer<unsigned int> d_block_offset(GRID_SIZE * RADIX);

    DeviceBuffer<unsigned int> d_bucket_total(RADIX);
    DeviceBuffer<unsigned int> d_bucket_base(RADIX);

    d_original.copyFromHost(h_input);

    // 3. 封装一次完整的Radix Sort
    auto launch_sort = [&]()
    {
        const unsigned int *input = d_original.data();
        unsigned int *output = d_output.data();

        for (unsigned int shift = 0; shift < 32; shift += 4)
        {
            // Kernel 1：Histogram
            radix_histogram<<<GRID_SIZE, BLOCK_SIZE>>>(
                d_hist.data(),
                input,
                N,
                shift);

            // Kernel 2：Block Scan
            radix_block_scan<<<RADIX, BLOCK_SIZE>>>(
                d_block_offset.data(),
                d_bucket_total.data(),
                d_hist.data());

            // Kernel 3：Bucket Scan
            radix_bucket_scan<<<1, RADIX>>>(
                d_bucket_base.data(),
                d_bucket_total.data());

            // Kernel 4：Scatter
            radix_scatter<<<GRID_SIZE, BLOCK_SIZE,
                            2 * BLOCK_SIZE * sizeof(unsigned int)>>>(
                output,
                input,
                d_bucket_base.data(),
                d_block_offset.data(),
                N,
                shift);

            // 当前轮的输出作为下一轮的输入
            input = output;

            if (output == d_output.data())
            {
                output = d_input.data();
            }
            else
            {
                output = d_output.data();
            }
        }
    };

    // 4. 性能测试
    float avg_ms = benchmarkKernel(launch_sort, 5, 50);

    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    // 5. 输出性能数据
    std::cout << "数组长度: " << N << '\n';
    std::cout << "Block数量: " << GRID_SIZE << '\n';
    std::cout << "每个Block线程数: " << BLOCK_SIZE << '\n';
    std::cout << "排序轮数: " << 8 << '\n';
    std::cout << "平均用时: " << avg_ms << " ms\n";

    return 0;
}