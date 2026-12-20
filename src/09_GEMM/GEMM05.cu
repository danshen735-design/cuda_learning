#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

#define TILE_SIZE 16
#define THREAD_TILE 2

__global__ void GEMM03(float *C, const float *A, const float *B, size_t M, size_t N, size_t K)
{

    __shared__ float tileA[TILE_SIZE * THREAD_TILE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE * THREAD_TILE];
    size_t tx = threadIdx.x;
    size_t ty = threadIdx.y;

    size_t row0 = blockIdx.y * (TILE_SIZE * THREAD_TILE) + ty * THREAD_TILE;
    size_t row1 = row0 + 1;

    size_t col0 = blockIdx.x * (TILE_SIZE * THREAD_TILE) + tx * THREAD_TILE;
    size_t col1 = col0 + 1;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    float sum2 = 0.0f;
    float sum3 = 0.0f;

    for (size_t t = 0; t < K; t += TILE_SIZE)
    {

        size_t a_col = t + tx;
        size_t a_row0 = row0;
        size_t a_row1 = row1;
        if (a_col < K && a_row0 < M)
            tileA[ty * THREAD_TILE][tx] = A[a_row0 * K + a_col];
        else
            tileA[ty * THREAD_TILE][tx] = 0.0f;

        if (a_col < K && a_row1 < M)
            tileA[ty * THREAD_TILE + 1][tx] = A[a_row1 * K + a_col];
        else
            tileA[ty * THREAD_TILE + 1][tx] = 0.0f;

        size_t b_row = t + ty;
        size_t b_col0 = col0;
        size_t b_col1 = col1;
        if (b_row < K && b_col0 < N)
            tileB[ty][tx * THREAD_TILE] = B[b_row * N + b_col0];
        else
            tileB[ty][tx * THREAD_TILE] = 0.0f;

        if (b_row < K && b_col1 < N)
            tileB[ty][tx * THREAD_TILE + 1] = B[b_row * N + b_col1];
        else
            tileB[ty][tx * THREAD_TILE + 1] = 0.0f;

        __syncthreads();
        for (size_t k = 0; k < TILE_SIZE; ++k)
        {
            float a0 = tileA[ty * THREAD_TILE][k];
            float a1 = tileA[ty * THREAD_TILE + 1][k];

            float b0 = tileB[k][tx * THREAD_TILE];
            float b1 = tileB[k][tx * THREAD_TILE + 1];

            sum0 += a0 * b0;
            sum1 += a0 * b1;

            sum2 += a1 * b0;
            sum3 += a1 * b1;
        }

        __syncthreads();
    }

    if (row0 < M && col0 < N)
        C[row0 * N + col0] = sum0;

    if (row0 < M && col1 < N)
        C[row0 * N + col1] = sum1;

    if (row1 < M && col0 < N)
        C[row1 * N + col0] = sum2;

    if (row1 < M && col1 < N)
        C[row1 * N + col1] = sum3;
}
/*
改进在于:我们一次向共享内存读取四个元素,做了四次乘加  其他的性能瓶颈完全没有解决
*/

int main()
{
    constexpr size_t M = 4096;
    constexpr size_t K = 4096;
    constexpr size_t N = 4096;

    // 1. 配置 Grid 和 Block
    dim3 block(TILE_SIZE, TILE_SIZE);

    dim3 grid(
        N / (TILE_SIZE * THREAD_TILE),
        M / (TILE_SIZE * THREAD_TILE)
    );

    // 2. 初始化矩阵
    std::vector<float> h_A(M * K, 1.0f);
    std::vector<float> h_B(K * N, 1.0f);
    std::vector<float> h_C(M * N, 0.0f);

    // 3. 分配 GPU 显存
    DeviceBuffer<float> d_A(M * K);
    DeviceBuffer<float> d_B(K * N);
    DeviceBuffer<float> d_C(M * N);

    d_A.copyFromHost(h_A);
    d_B.copyFromHost(h_B);

    // 4. Benchmark
    auto launch_gemm = [&]()
    {
        GEMM03<<<grid, block>>>(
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