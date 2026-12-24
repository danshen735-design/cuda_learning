
#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>
__constant__ float c_filter[9];
__global__ void convolution2D02(
    float *out,
    const float *input,
    size_t H,
    size_t W,
    size_t KH,
    size_t KW)
// 启动配置: dim3 block(16,16)  dim3 grid((4094+15)/16,(4094+15)/16)
// 一个block去计算最终矩阵的16*16的部分
{

    size_t OUT_H = H - KH + 1;
    size_t OUT_W = W - KW + 1;
    size_t tx = threadIdx.x;
    size_t ty = threadIdx.y;
    size_t idx = ty * blockDim.x + tx; // idx表示线程的他所在的block的编号 0---255
    size_t row = blockIdx.y * blockDim.y + ty;
    size_t col = blockIdx.x * blockDim.x + tx;
    size_t tid = row * OUT_W + col;
    // 把一个block需要用到的原矩阵的元素 存入共享内存 data
    __shared__ float data[18][18];
    // 计算每个block需要用到原矩阵的哪些元素:例如 block0 -----行:0--18,列:0---18  block1 -----行:0--18,列:16---34
    // block 16*x+y -----行:16*x---16*x+18 ,列:16*y---16*y+18
    size_t local_row = idx / 18;
    size_t local_col = idx % 18;

    size_t global_row = blockIdx.y * 16 + local_row;
    size_t global_col = blockIdx.x * 16 + local_col;

    if (global_row < H && global_col < W)
    {
        data[local_row][local_col] =
            input[global_row * W + global_col];
    }
    else
    {
        data[local_row][local_col] = 0.0f;
    }
    if (idx < 68)
    {
        size_t i = idx + 256;

        local_row = i / 18;
        local_col = i % 18;

        global_row = blockIdx.y * 16 + local_row;
        global_col = blockIdx.x * 16 + local_col;

        if (global_row < H && global_col < W)
        {
            data[local_row][local_col] =
                input[global_row * W + global_col];
        }
        else
        {
            data[local_row][local_col] = 0.0f;
        }
    }
    __syncthreads();
    // 计算卷积
    if (row < OUT_H && col < OUT_W)
    {
        float sum = 0.0f;

        for (size_t i = 0; i < KH; ++i)
        {
            for (size_t j = 0; j < KW; ++j)
            {
                size_t filter_idx = i * KW + j;

                sum += data[ty + i][tx + j] * c_filter[filter_idx];
            }
        }

        // 写入输出矩阵
        out[tid] = sum;
    }
}

int main()
{
    // 1. 测试参数
    constexpr size_t H = 4096;
    constexpr size_t W = 4096;

    constexpr size_t KH = 3;
    constexpr size_t KW = 3;

    constexpr size_t OUT_H = H - KH + 1;
    constexpr size_t OUT_W = W - KW + 1;

    constexpr size_t INPUT_SIZE = H * W;
    constexpr size_t FILTER_SIZE = 9;
    constexpr size_t OUTPUT_SIZE = OUT_H * OUT_W;

    // 2. 启动配置
    constexpr int BLOCK_X = 16;
    constexpr int BLOCK_Y = 16;

    dim3 block(BLOCK_X, BLOCK_Y);

    dim3 grid(
        (OUT_W + BLOCK_X - 1) / BLOCK_X,
        (OUT_H + BLOCK_Y - 1) / BLOCK_Y);

    // 3. 初始化 CPU 数据
    std::vector<float> h_input(INPUT_SIZE, 1.0f);
    std::vector<float> h_filter(FILTER_SIZE, 1.0f);
    std::vector<float> h_out(OUTPUT_SIZE, 0.0f);

    // 4. 分配 GPU 显存
    DeviceBuffer<float> d_input(INPUT_SIZE);
    DeviceBuffer<float> d_out(OUTPUT_SIZE);

    // 5. 拷贝输入矩阵到 GPU
    d_input.copyFromHost(h_input);

    // 6. 将9个卷积核元素复制到 Constant Memory
    CUDA_CHECK(cudaMemcpyToSymbol(
        c_filter,
        h_filter.data(),
        FILTER_SIZE * sizeof(float)));

    // 7. Benchmark
    auto launch_convolution = [&]()
    {
        convolution2D02<<<grid, block>>>(
            d_out.data(),
            d_input.data(),
            H,
            W,
            KH,
            KW);
    };

    float avg_ms = benchmarkKernel(
        launch_convolution,
        5,
        50);

    // 8. 计算性能指标
    double total_flops =
        2.0 * OUTPUT_SIZE * KH * KW;

    double gflops =
        total_flops / (avg_ms * 1e6);

    double total_bytes =
        (INPUT_SIZE + FILTER_SIZE + OUTPUT_SIZE) * sizeof(float);

    double bandwidth =
        total_bytes / (avg_ms * 1e6);

    // 9. 拷贝结果回 CPU
    d_out.copyToHost(h_out);

    // 10. 正确性检查
    bool correct = true;

    for (size_t i = 0; i < OUTPUT_SIZE; ++i)
    {
        if (std::abs(h_out[i] - 9.0f) > 1e-5f)
        {
            correct = false;
            break;
        }
    }

    // 11. 输出测试结果
    std::cout << "\n========== convolution2D02 ==========\n";

    std::cout << "Input Size: "
              << H << " x " << W << '\n';

    std::cout << "Filter Size: "
              << KH << " x " << KW << '\n';

    std::cout << "Output Size: "
              << OUT_H << " x " << OUT_W << '\n';

    std::cout << "Grid Size: "
              << grid.x << " x " << grid.y << '\n';

    std::cout << "Block Size: "
              << block.x << " x " << block.y << '\n';

    std::cout << "Shared Memory: "
              << 18 * 18 * sizeof(float) << " Bytes\n";

    std::cout << "Constant Memory: "
              << FILTER_SIZE * sizeof(float) << " Bytes\n";

    std::cout << "Average Time: "
              << avg_ms << " ms\n";

    std::cout << "Effective Bandwidth: "
              << bandwidth << " GB/s\n";

    std::cout << "Performance: "
              << gflops << " GFLOPS\n";

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL") << '\n';

    return correct ? 0 : 1;
}
