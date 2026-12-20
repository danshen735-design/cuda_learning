#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

#define TILE_SIZE 16
#define THREAD_TILE 4

__global__ void GEMM07(float *C, const float *A, const float *B,
                       size_t M, size_t N, size_t K)
// <<<dim3(64,64), dim3(16,16)>>>
{
    // 优化1：Shared Memory Padding
    __shared__ float tileA[TILE_SIZE * THREAD_TILE][TILE_SIZE + 4];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE * THREAD_TILE + 16];

    size_t tx = threadIdx.x;
    size_t ty = threadIdx.y;

    // 当前线程负责的4行
    size_t row0 = blockIdx.y * TILE_SIZE * THREAD_TILE + ty * THREAD_TILE;
    size_t row1 = row0 + 1;
    size_t row2 = row0 + 2;
    size_t row3 = row0 + 3;

    // 当前线程负责的4列
    size_t col0 = blockIdx.x * TILE_SIZE * THREAD_TILE + tx * THREAD_TILE;
    size_t col1 = col0 + 1;
    size_t col2 = col0 + 2;
    size_t col3 = col0 + 3;

    // 16个累加器
    float sum00 = 0.0f;
    float sum01 = 0.0f;
    float sum02 = 0.0f;
    float sum03 = 0.0f;

    float sum10 = 0.0f;
    float sum11 = 0.0f;
    float sum12 = 0.0f;
    float sum13 = 0.0f;

    float sum20 = 0.0f;
    float sum21 = 0.0f;
    float sum22 = 0.0f;
    float sum23 = 0.0f;

    float sum30 = 0.0f;
    float sum31 = 0.0f;
    float sum32 = 0.0f;
    float sum33 = 0.0f;

    for (size_t t = 0; t < K; t += TILE_SIZE)
    {
        // 1. 加载A的4个元素
        size_t a_col = t + tx;

        if (row0 < M && a_col < K)
            tileA[ty * THREAD_TILE][tx] = A[row0 * K + a_col];
        else
            tileA[ty * THREAD_TILE][tx] = 0.0f;

        if (row1 < M && a_col < K)
            tileA[ty * THREAD_TILE + 1][tx] = A[row1 * K + a_col];
        else
            tileA[ty * THREAD_TILE + 1][tx] = 0.0f;

        if (row2 < M && a_col < K)
            tileA[ty * THREAD_TILE + 2][tx] = A[row2 * K + a_col];
        else
            tileA[ty * THREAD_TILE + 2][tx] = 0.0f;

        if (row3 < M && a_col < K)
            tileA[ty * THREAD_TILE + 3][tx] = A[row3 * K + a_col];
        else
            tileA[ty * THREAD_TILE + 3][tx] = 0.0f;

        // 2. 加载B的4个元素
        // 优化2：改变B在Shared Memory中的布局
        size_t b_row = t + ty;

        if (b_row < K && col0 < N)
            tileB[ty][tx] = B[b_row * N + col0];
        else
            tileB[ty][tx] = 0.0f;

        if (b_row < K && col1 < N)
            tileB[ty][tx + TILE_SIZE] = B[b_row * N + col1];
        else
            tileB[ty][tx + TILE_SIZE] = 0.0f;

        if (b_row < K && col2 < N)
            tileB[ty][tx + 2 * TILE_SIZE] = B[b_row * N + col2];
        else
            tileB[ty][tx + 2 * TILE_SIZE] = 0.0f;

        if (b_row < K && col3 < N)
            tileB[ty][tx + 3 * TILE_SIZE] = B[b_row * N + col3];
        else
            tileB[ty][tx + 3 * TILE_SIZE] = 0.0f;

        __syncthreads();

        // 3. 从Shared Memory读取8个元素
        // 执行16次乘加
        for (size_t k = 0; k < TILE_SIZE; ++k)
        {
            float a0 = tileA[ty * THREAD_TILE][k];
            float a1 = tileA[ty * THREAD_TILE + 1][k];
            float a2 = tileA[ty * THREAD_TILE + 2][k];
            float a3 = tileA[ty * THREAD_TILE + 3][k];

            // 优化3：按照新的Shared Memory布局读取B
            float b0 = tileB[k][tx];
            float b1 = tileB[k][tx + TILE_SIZE];
            float b2 = tileB[k][tx + 2 * TILE_SIZE];
            float b3 = tileB[k][tx + 3 * TILE_SIZE];

            // 第一行
            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum02 += a0 * b2;
            sum03 += a0 * b3;

            // 第二行
            sum10 += a1 * b0;
            sum11 += a1 * b1;
            sum12 += a1 * b2;
            sum13 += a1 * b3;

            // 第三行
            sum20 += a2 * b0;
            sum21 += a2 * b1;
            sum22 += a2 * b2;
            sum23 += a2 * b3;

            // 第四行
            sum30 += a3 * b0;
            sum31 += a3 * b1;
            sum32 += a3 * b2;
            sum33 += a3 * b3;
        }

        __syncthreads();
    }

    // 4. 写回第一行
    if (row0 < M && col0 < N)
        C[row0 * N + col0] = sum00;

    if (row0 < M && col1 < N)
        C[row0 * N + col1] = sum01;

    if (row0 < M && col2 < N)
        C[row0 * N + col2] = sum02;

    if (row0 < M && col3 < N)
        C[row0 * N + col3] = sum03;

    // 写回第二行
    if (row1 < M && col0 < N)
        C[row1 * N + col0] = sum10;

    if (row1 < M && col1 < N)
        C[row1 * N + col1] = sum11;

    if (row1 < M && col2 < N)
        C[row1 * N + col2] = sum12;

    if (row1 < M && col3 < N)
        C[row1 * N + col3] = sum13;

    // 写回第三行
    if (row2 < M && col0 < N)
        C[row2 * N + col0] = sum20;

    if (row2 < M && col1 < N)
        C[row2 * N + col1] = sum21;

    if (row2 < M && col2 < N)
        C[row2 * N + col2] = sum22;

    if (row2 < M && col3 < N)
        C[row2 * N + col3] = sum23;

    // 写回第四行
    if (row3 < M && col0 < N)
        C[row3 * N + col0] = sum30;

    if (row3 < M && col1 < N)
        C[row3 * N + col1] = sum31;

    if (row3 < M && col2 < N)
        C[row3 * N + col2] = sum32;

    if (row3 < M && col3 < N)
        C[row3 * N + col3] = sum33;
}

int main()
{
    constexpr size_t M = 4096;
    constexpr size_t K = 4096;
    constexpr size_t N = 4096;

    // 1. 配置Grid和Block
    dim3 block(TILE_SIZE, TILE_SIZE);

    dim3 grid(
        N / (TILE_SIZE * THREAD_TILE),
        M / (TILE_SIZE * THREAD_TILE)
    );

    // 2. 初始化矩阵
    std::vector<float> h_A(M * K, 1.0f);
    std::vector<float> h_B(K * N, 1.0f);
    std::vector<float> h_C(M * N, 0.0f);

    // 3. 分配GPU显存
    DeviceBuffer<float> d_A(M * K);
    DeviceBuffer<float> d_B(K * N);
    DeviceBuffer<float> d_C(M * N);

    d_A.copyFromHost(h_A);
    d_B.copyFromHost(h_B);

    // 4. Benchmark
    auto launch_gemm = [&]()
    {
        GEMM07<<<grid, block>>>(
            d_C.data(),
            d_A.data(),
            d_B.data(),
            M,
            N,
            K
        );
    };

    float avg_ms = benchmarkKernel(launch_gemm);

    // 5. 计算浮点运算性能
    double total_flops = 2.0 * M * N * K;
    double gflops = total_flops / (avg_ms * 1e6);
    double tflops = gflops / 1000.0;

    // 6. 获取计算结果
    d_C.copyToHost(h_C);

    // 7. 正确性验证
    bool correct = true;

    for (size_t i = 0; i < M * N; ++i)
    {
        if (!std::isfinite(h_C[i]) ||
            std::abs(h_C[i] - static_cast<float>(K)) > 1e-2f)
        {
            correct = false;
            break;
        }
    }

    // 8. 输出测试结果
    std::cout << "========== GEMM07 ==========\n";
    std::cout << "Matrix Size: " << M << " x " << N << '\n';
    std::cout << "Grid Size: " << grid.x << " x " << grid.y << '\n';
    std::cout << "Block Size: " << block.x << " x " << block.y << '\n';
    std::cout << "Thread Tile: " << THREAD_TILE << " x " << THREAD_TILE << '\n';
    std::cout << "Average Time: " << avg_ms << " ms\n";
    std::cout << "Performance: " << gflops << " GFLOPS\n";
    std::cout << "Performance: " << tflops << " TFLOPS\n";
    std::cout << "Correctness: " << (correct ? "PASS" : "FAIL") << '\n';

    return correct ? 0 : 1;
}