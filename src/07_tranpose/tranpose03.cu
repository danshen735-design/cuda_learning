#include "cuda_utils.cuh"
#include <iostream>
#include <vector>

__global__ void transpose03(float *out, const float *in, size_t rows, size_t cols)
{
    __shared__ float tile[32][33];
    size_t tx = threadIdx.x;
    size_t ty = threadIdx.y;
    size_t col = blockIdx.x * 32 + tx;
    size_t row = blockIdx.y * 32 + ty;

    if (row < rows && col < cols)
    {
        tile[ty][tx] = in[row * cols + col];//顺着读,顺着写
    }
    __syncthreads();//把矩阵读入共享内存

    // 3. 计算输出矩阵坐标
    size_t out_row = blockIdx.x * 32 + ty;
    size_t out_col = blockIdx.y * 32 + tx;

    // 4. 转置后连续写入Global Memory
    if (out_row < cols && out_col < rows)
    {
        out[out_row * rows + out_col] = tile[tx][ty];//跳着读,顺着写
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
        transpose03<<<grid, block>>>(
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