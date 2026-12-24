#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__global__ void convolution2D01(
    float *out,
    const float *input,
    const float *filter,
    size_t H,
    size_t W,
    size_t KH,
    size_t KW)
// input是原矩阵 filter是卷积核 H,W是原矩阵的行列数 KH,KW是卷积核的行列数 out是卷积后的矩阵 行=H-Kh+1 列=W-KW+1
/*
测试规模:
size_t H = 4096;
size_t W = 4096;
size_t KH = 3;
size_t KW = 3;

size_t OUT_H = H - KH + 1=4094
size_t OUT_W = W - KW + 1=4094
*/
/*
启动配置:
int BLOCK_SIZE = 256;
size_t TOTAL = 4094*4094
size_t GRID_SIZE =(4094*4094+255)/256=65473
让一个线程计算一个输出元素
*/
{
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    size_t OUT_H = H - KH + 1;
    size_t OUT_W = W - KW + 1;
    size_t TOTAL = OUT_H * OUT_W;
    if (tid >= TOTAL)
        return;

    // tid负责哪个位置元素
    size_t row = tid / OUT_W;
    size_t col = tid % OUT_W;

    // 计算当前输出元素
    float sum = 0.0f;

    for (size_t i = 0; i < KH; ++i)
    {
        for (size_t j = 0; j < KW; ++j)
        {
            // 输入矩阵对应位置
            size_t input_idx = (row + i) * W + (col + j);
            // 卷积核对应位置
            size_t filter_idx = i * KW + j;
            
            sum += input[input_idx] * filter[filter_idx];
        }
    }

    //  写入输出矩阵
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

    constexpr size_t INPUT_SIZE = H * W;
    constexpr size_t FILTER_SIZE = KH * KW;
    constexpr size_t OUTPUT_SIZE = OUT_H * OUT_W;

    // 2. 启动配置
    constexpr int BLOCK_SIZE = 256;

    constexpr size_t GRID_SIZE =
        (OUTPUT_SIZE + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // 3. 初始化 CPU 数据
    std::vector<float> h_input(INPUT_SIZE, 1.0f);
    std::vector<float> h_filter(FILTER_SIZE, 1.0f);
    std::vector<float> h_out(OUTPUT_SIZE, 0.0f);

    // 4. 分配 GPU 显存
    DeviceBuffer<float> d_input(INPUT_SIZE);
    DeviceBuffer<float> d_filter(FILTER_SIZE);
    DeviceBuffer<float> d_out(OUTPUT_SIZE);

    // 5. 拷贝数据到 GPU
    d_input.copyFromHost(h_input);
    d_filter.copyFromHost(h_filter);

    // 6. Benchmark
    auto launch_convolution = [&]()
    {
        convolution2D01<<<GRID_SIZE, BLOCK_SIZE>>>(
            d_out.data(),
            d_input.data(),
            d_filter.data(),
            H,
            W,
            KH,
            KW
        );
    };

    float avg_ms = benchmarkKernel(
        launch_convolution,
        5,
        50
    );

    // 7. 计算性能指标
    double total_flops =
        2.0 * OUTPUT_SIZE * KH * KW;

    double gflops =
        total_flops / (avg_ms * 1e6);

    double total_bytes =
        (INPUT_SIZE + FILTER_SIZE + OUTPUT_SIZE)
        * sizeof(float);

    double bandwidth =
        total_bytes / (avg_ms * 1e6);

    // 8. 拷贝结果回 CPU
    d_out.copyToHost(h_out);

    // 9. 正确性检查
    bool correct = true;

    for (size_t i = 0; i < OUTPUT_SIZE; ++i)
    {
        if (std::abs(h_out[i] - 9.0f) > 1e-5f)
        {
            correct = false;
            break;
        }
    }

    // 10. 输出结果
    std::cout << "\n========== convolution2D01 ==========\n";

    std::cout << "Input Size: "
              << H << " x " << W << '\n';

    std::cout << "Filter Size: "
              << KH << " x " << KW << '\n';

    std::cout << "Output Size: "
              << OUT_H << " x " << OUT_W << '\n';

    std::cout << "Grid Size: "
              << GRID_SIZE << '\n';

    std::cout << "Block Size: "
              << BLOCK_SIZE << '\n';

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
