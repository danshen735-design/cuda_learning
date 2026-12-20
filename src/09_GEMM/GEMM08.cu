#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

#define TILE_SIZE 16
#define THREAD_TILE 4

__global__ void GEMM08(float *C, const float *A, const float *B,
                       size_t M, size_t N, size_t K)
{
    __shared__ float tileA[64][20];
    __shared__ float tileB[16][80];

    size_t tx = threadIdx.x;
    size_t ty = threadIdx.y;

    // 每个线程负责的4行
    size_t row0 = blockIdx.y * 64 + ty * 4;
    size_t row1 = row0 + 1;
    size_t row2 = row0 + 2;
    size_t row3 = row0 + 3;

    // 每个线程负责的4列
    size_t col0 = blockIdx.x * 64 + tx * 4;

    // 16个寄存器累加变量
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
        // 1. 加载A：保持GEMM07的方式
        size_t a_col = t + tx;

        if (row0 < M && a_col < K)
            tileA[ty * 4][tx] = A[row0 * K + a_col];
        else
            tileA[ty * 4][tx] = 0.0f;

        if (row1 < M && a_col < K)
            tileA[ty * 4 + 1][tx] = A[row1 * K + a_col];
        else
            tileA[ty * 4 + 1][tx] = 0.0f;

        if (row2 < M && a_col < K)
            tileA[ty * 4 + 2][tx] = A[row2 * K + a_col];
        else
            tileA[ty * 4 + 2][tx] = 0.0f;

        if (row3 < M && a_col < K)
            tileA[ty * 4 + 3][tx] = A[row3 * K + a_col];
        else
            tileA[ty * 4 + 3][tx] = 0.0f;

        // 2. 加载B：使用float4向量化读取
        size_t b_row = t + ty;

        float4 b = {0.0f, 0.0f, 0.0f, 0.0f};

        if (b_row < K && col0 + 3 < N)
        {
            b = *reinterpret_cast<const float4 *>(
                &B[b_row * N + col0]);
        }

        // 保留GEMM07的共享内存布局
        tileB[ty][tx]      = b.x;
        tileB[ty][tx + 16] = b.y;
        tileB[ty][tx + 32] = b.z;
        tileB[ty][tx + 48] = b.w;

        __syncthreads();

        // 3. 计算阶段：保持GEMM07不变
        for (size_t k = 0; k < TILE_SIZE; ++k)
        {
            // Shared Memory -> Register
            float a0 = tileA[ty * 4][k];
            float a1 = tileA[ty * 4 + 1][k];
            float a2 = tileA[ty * 4 + 2][k];
            float a3 = tileA[ty * 4 + 3][k];

            float b0 = tileB[k][tx];
            float b1 = tileB[k][tx + 16];
            float b2 = tileB[k][tx + 32];
            float b3 = tileB[k][tx + 48];

            // 16次乘加
            sum00 += a0 * b0;
            sum01 += a0 * b1;
            sum02 += a0 * b2;
            sum03 += a0 * b3;

            sum10 += a1 * b0;
            sum11 += a1 * b1;
            sum12 += a1 * b2;
            sum13 += a1 * b3;

            sum20 += a2 * b0;
            sum21 += a2 * b1;
            sum22 += a2 * b2;
            sum23 += a2 * b3;

            sum30 += a3 * b0;
            sum31 += a3 * b1;
            sum32 += a3 * b2;
            sum33 += a3 * b3;
        }

        __syncthreads();
    }

    // 4. 使用float4向量化写回C
    float4 result0 = {sum00, sum01, sum02, sum03};
    float4 result1 = {sum10, sum11, sum12, sum13};
    float4 result2 = {sum20, sum21, sum22, sum23};
    float4 result3 = {sum30, sum31, sum32, sum33};

    if (row0 < M && col0 + 3 < N)
    {
        *reinterpret_cast<float4 *>(&C[row0 * N + col0]) = result0;
    }

    if (row1 < M && col0 + 3 < N)
    {
        *reinterpret_cast<float4 *>(&C[row1 * N + col0]) = result1;
    }

    if (row2 < M && col0 + 3 < N)
    {
        *reinterpret_cast<float4 *>(&C[row2 * N + col0]) = result2;
    }

    if (row3 < M && col0 + 3 < N)
    {
        *reinterpret_cast<float4 *>(&C[row3 * N + col0]) = result3;
    }
}
/*
改进:采用float4的优化 优化了全局内存的读写

*/




int main()
{
    constexpr size_t M = 4096;
    constexpr size_t N = 4096;
    constexpr size_t K = 4096;

    // 1. 启动配置
    dim3 block(TILE_SIZE, TILE_SIZE);

    dim3 grid(
        (N + TILE_SIZE * THREAD_TILE - 1) /
            (TILE_SIZE * THREAD_TILE),

        (M + TILE_SIZE * THREAD_TILE - 1) /
            (TILE_SIZE * THREAD_TILE)
    );

    // 2. 初始化矩阵
    std::vector<float> h_A(M * K, 1.0f);
    std::vector<float> h_B(K * N, 1.0f);
    std::vector<float> h_C(M * N, 0.0f);

    // 3. 分配GPU显存
    DeviceBuffer<float> d_A(M * K);
    DeviceBuffer<float> d_B(K * N);
    DeviceBuffer<float> d_C(M * N);

    // 4. 拷贝输入数据
    d_A.copyFromHost(h_A);
    d_B.copyFromHost(h_B);

    // 5. Benchmark
    auto launch_gemm = [&]()
    {
        GEMM08<<<grid, block>>>(
            d_C.data(),
            d_A.data(),
            d_B.data(),
            M,
            N,
            K
        );
    };

    float avg_ms = benchmarkKernel(launch_gemm);

    // 6. 计算性能
    double total_flops = 2.0 * M * N * K;

    double gflops = total_flops / (avg_ms * 1e6);

    double tflops = gflops / 1000.0;

    // 7. 获取结果
    d_C.copyToHost(h_C);

    // 8. 正确性检查
    bool correct = true;

    for (size_t i = 0; i < M * N; ++i)
    {
        if (std::abs(h_C[i] - static_cast<float>(K)) > 1e-2f)
        {
            correct = false;
            break;
        }
    }

    // 9. 输出测试结果
    std::cout << "========== GEMM08 ==========\n";

    std::cout << "Matrix Size: "
              << M << " x " << N << '\n';

    std::cout << "Grid Size: "
              << grid.x << " x " << grid.y << '\n';

    std::cout << "Block Size: "
              << block.x << " x " << block.y << '\n';

    std::cout << "Thread Tile: "
              << THREAD_TILE << " x " << THREAD_TILE << '\n';

    std::cout << "Average Time: "
              << avg_ms << " ms\n";

    std::cout << "Performance: "
              << gflops << " GFLOPS\n";

    std::cout << "Performance: "
              << tflops << " TFLOPS\n";

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL") << '\n';

    return 0;
}