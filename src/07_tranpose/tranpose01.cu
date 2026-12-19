#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>


//测试规模 4096*4096
//启动配置 dim3 grid(128, 128);  dim3 block(32, 32); 共128*128个block 每个block32*32个thread
//我们让每个block负责矩阵的32*32  然后每个线程负责一个元素

__global__ void transpose01(float *out, const float *in,size_t rows, size_t cols)
{
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols)
    {
        out[col * rows + row] = in[row * cols + col];//由于矩阵是按行优先的方式存储的,(同一个warp)读取矩阵的时候是顺着读取的,但写入矩阵的时候是跳着写的
    }
}

int main()
{
    constexpr size_t ROWS = 4096;
    constexpr size_t COLS = 4096;
    constexpr size_t N = ROWS * COLS;

    // 1. 初始化输入矩阵
    std::vector<float> h_in(N);

    for (size_t i = 0; i < N; ++i)
    {
        h_in[i] = static_cast<float>(i);
    }

    // 2. 分配显存并复制数据
    DeviceBuffer<float> d_in(N);
    DeviceBuffer<float> d_out(N);

    d_in.copyFromHost(h_in);

    // 3. 二维启动配置
    dim3 block(32, 32);
    dim3 grid(128, 128);

    // 4. 性能测试
    auto launch_transpose = [&]()
    {
        transpose01<<<grid, block>>>(
            d_out.data(),
            d_in.data(),
            ROWS,
            COLS);
    };

    float avg_ms = benchmarkKernel(launch_transpose);

    // 5. 计算有效带宽
    double total_bytes = 2.0 * N * sizeof(float);

    double bandwidth_gb_s =
        (total_bytes / 1e9) / (avg_ms / 1000.0);

    // 6. 输出结果
    std::cout << "矩阵大小: " << ROWS << " x " << COLS << '\n';
    std::cout << "Grid Size: " << grid.x << " x " << grid.y << '\n';
    std::cout << "Block Size: " << block.x << " x " << block.y << '\n';
    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return 0;
}