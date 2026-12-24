
#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

// Constant Memory：一维卷积核
__constant__ float c_filter[3];


// 第一个 Kernel：横向卷积
// Input: 4096 x 4096
// Temp:  4096 x 4094
__global__ void convolutionHorizontal(
    float* temp,
    const float* input,
    size_t H,
    size_t W)
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    size_t MID_W = W - 2;
    size_t TOTAL = H * MID_W;

    if (tid >= TOTAL)
        return;

    // 当前输出位置
    size_t row = tid / MID_W;
    size_t col = tid % MID_W;

    // 横向1x3卷积
    float sum = 0.0f;

    for (size_t i = 0; i < 3; ++i)
    {
        sum += input[row * W + col + i] * c_filter[i];
    }

    temp[tid] = sum;
}


// 第二个 Kernel：纵向卷积
// Temp:  4096 x 4094
// Output: 4094 x 4094
__global__ void convolutionVertical(
    float* out,
    const float* temp,
    size_t H,
    size_t W)
{
    size_t MID_W = W - 2;
    size_t OUT_H = H - 2;
    size_t OUT_W = MID_W;

    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    size_t TOTAL = OUT_H * OUT_W;

    if (tid >= TOTAL)
        return;

    // 当前输出位置
    size_t row = tid / OUT_W;
    size_t col = tid % OUT_W;

    // 纵向1x3（实际为3x1）卷积
    float sum = 0.0f;

    for (size_t i = 0; i < 3; ++i)
    {
        sum += temp[(row + i) * MID_W + col] * c_filter[i];
    }

    out[tid] = sum;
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

    constexpr size_t MID_H = H;
    constexpr size_t MID_W = W - KW + 1;

    constexpr size_t INPUT_SIZE = H * W;
    constexpr size_t MID_SIZE = MID_H * MID_W;
    constexpr size_t OUTPUT_SIZE = OUT_H * OUT_W;

    constexpr size_t FILTER_SIZE = 3;

    // 2. 启动配置
    constexpr int BLOCK_SIZE = 256;

    dim3 block(BLOCK_SIZE);

    dim3 grid_horizontal(
        (MID_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE
    );

    dim3 grid_vertical(
        (OUTPUT_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE
    );

    // 3. 初始化 CPU 数据
    std::vector<float> h_input(INPUT_SIZE, 1.0f);
    std::vector<float> h_filter(FILTER_SIZE, 1.0f);
    std::vector<float> h_out(OUTPUT_SIZE, 0.0f);

    // 4. 分配 GPU 显存
    DeviceBuffer<float> d_input(INPUT_SIZE);
    DeviceBuffer<float> d_temp(MID_SIZE);
    DeviceBuffer<float> d_out(OUTPUT_SIZE);

    // 5. 输入矩阵复制到 GPU
    d_input.copyFromHost(h_input);

    // 6. 卷积核复制到 Constant Memory
    CUDA_CHECK(cudaMemcpyToSymbol(
        c_filter,
        h_filter.data(),
        FILTER_SIZE * sizeof(float)
    ));

    // 7. Benchmark：两个 Kernel 作为一个完整任务计时
    auto launch_convolution = [&]()
    {
        convolutionHorizontal<<<grid_horizontal, block>>>(
            d_temp.data(),
            d_input.data(),
            H,
            W
        );

        convolutionVertical<<<grid_vertical, block>>>(
            d_out.data(),
            d_temp.data(),
            H,
            W
        );
    };

    float avg_ms = benchmarkKernel(
        launch_convolution,
        5,
        50
    );

    // 8. 计算性能指标
    double total_flops =
        2.0 * (
            MID_SIZE * 3 +
            OUTPUT_SIZE * 3
        );

    double gflops =
        total_flops / (avg_ms * 1e6);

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
    std::cout << "\n========== convolution2D03 ==========\n";

    std::cout << "Input Size: "
              << H << " x " << W << '\n';

    std::cout << "Horizontal Output: "
              << MID_H << " x " << MID_W << '\n';

    std::cout << "Final Output: "
              << OUT_H << " x " << OUT_W << '\n';

    std::cout << "Block Size: "
              << BLOCK_SIZE << '\n';

    std::cout << "Horizontal Grid: "
              << grid_horizontal.x << '\n';

    std::cout << "Vertical Grid: "
              << grid_vertical.x << '\n';

    std::cout << "Intermediate Memory: "
              << MID_SIZE * sizeof(float) / (1024.0 * 1024.0)
              << " MB\n";

    std::cout << "Constant Memory: "
              << FILTER_SIZE * sizeof(float) << " Bytes\n";

    std::cout << "Average Time: "
              << avg_ms << " ms\n";

    std::cout << "Performance: "
              << gflops << " GFLOPS\n";

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL") << '\n';

    return correct ? 0 : 1;
}
