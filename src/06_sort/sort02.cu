#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__global__ void sort02_local_sort(int *data, size_t n) //<<<256,256,256*sizeof(int)>>> 处理256*256个元素
{
    int idx = threadIdx.x;
    size_t tid = blockIdx.x * blockDim.x + idx;

    extern __shared__ int sdata[];

    sdata[idx] = data[tid];
    __syncthreads();

    // Block 内完成长度 BLOCK_SIZE 的排序
    for (int k = 2; k <= blockDim.x; k *= 2)
    {
        for (int j = k / 2; j > 0; j /= 2)
        {
            int partner = idx ^ j;

            if (partner > idx)
            {
                bool ascending;

                if (blockIdx.x % 2 == 0)
                {
                    // 偶数 Block：正常规则
                    ascending = ((idx & k) == 0);
                }
                else
                {
                    // 奇数 Block：反转规则
                    ascending = ((idx & k) != 0);
                }

                int a = sdata[idx];
                int b = sdata[partner];

                if (ascending)
                {
                    if (a > b)
                    {
                        sdata[idx] = b;
                        sdata[partner] = a;
                    }
                }
                else
                {
                    if (a < b)
                    {
                        sdata[idx] = b;
                        sdata[partner] = a;
                    }
                }
            }

            __syncthreads();
        }
    }

    // 写回 Global Memory
    data[tid] = sdata[idx];
}
__global__ void sort02_global_merge(int *data, size_t n, size_t k, size_t j)
{

    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t partner = tid ^ j;
    if (partner > tid)
    {
        // 判断升序还是降序
        bool ascending = ((tid & k) == 0);

        int a = data[tid];
        int b = data[partner];

        if (ascending)
        {
            if (a > b)
            {
                data[tid] = b;
                data[partner] = a;
            }
        }
        else
        {
            if (a < b)
            {
                data[tid] = b;
                data[partner] = a;
            }
        }
    }
}
__global__ void sort02_local_merge(int *data, size_t n, size_t k)
{
    size_t idx = threadIdx.x;
    size_t tid = blockIdx.x * blockDim.x + idx;
    extern __shared__ int sdata[];
    sdata[idx] = data[tid];
    __syncthreads();

    // 完成 Block 内剩余的比较
    for (size_t j = blockDim.x / 2; j > 0; j /= 2)
    {
        size_t partner = idx ^ j;

        if (partner > idx)
        {
            bool ascending = ((tid & k) == 0);

            int a = sdata[idx];
            int b = sdata[partner];

            if (ascending)
            {
                if (a > b)
                {
                    sdata[idx] = b;
                    sdata[partner] = a;
                }
            }
            else
            {
                if (a < b)
                {
                    sdata[idx] = b;
                    sdata[partner] = a;
                }
            }
        }

        __syncthreads();
    }

    // 写回 Global Memory
    data[tid] = sdata[idx];
}
int main()
{
    constexpr size_t N = 256 * 256;
    constexpr size_t BLOCK_SIZE = 256;
    constexpr size_t GRID_SIZE = N / BLOCK_SIZE;

    // 构造测试数据
    std::vector<int> h_input(N);

    for (size_t i = 0; i < N; ++i)
    {
        h_input[i] = static_cast<int>(
            (i * 7919ULL + 12345ULL) % 10007ULL
        );
    }

    DeviceBuffer<int> d_data(N);

    // 将数据复制到 GPU
    d_data.copyFromHost(h_input);

    CudaTimer timer;
    timer.start();

    // Kernel 1：局部排序
    sort02_local_sort<<<GRID_SIZE, BLOCK_SIZE,
        BLOCK_SIZE * sizeof(int)>>>(d_data.data(), N);

    // Kernel 2 + Kernel 3：多层归并
    for (size_t k = BLOCK_SIZE * 2; k <= N; k *= 2)
    {
        // Kernel 2：跨 Block 比较
        for (size_t j = k / 2; j >= BLOCK_SIZE; j /= 2)
        {
            sort02_global_merge<<<GRID_SIZE, BLOCK_SIZE>>>(
                d_data.data(), N, k, j
            );
        }

        // Kernel 3：Block 内归并
        sort02_local_merge<<<GRID_SIZE, BLOCK_SIZE,
            BLOCK_SIZE * sizeof(int)>>>(
                d_data.data(), N, k
            );
    }

    timer.stop();

    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::cout << "N: " << N << '\n';
    std::cout << "Grid: " << GRID_SIZE << '\n';
    std::cout << "Block: " << BLOCK_SIZE << '\n';

    std::cout << "Execution Time: "
              << timer.elapsed_ms() << " ms\n";

    return 0;
}