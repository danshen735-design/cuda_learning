#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

#define TILE_SIZE 32

__global__ void GEMM02(float *C, const float *A, const float *B, size_t M, size_t N, size_t K)
// 启动配置：tilesize=32时,<<<dim3(128,128), dim3(32,32)>>>   ;tilesize=16时,<<<dim3(256,256), dim3(16,16)>>> 
{
    __shared__ float tileA[TILE_SIZE][TILE_SIZE];
    __shared__ float tileB[TILE_SIZE][TILE_SIZE];

    size_t row = blockIdx.y * TILE_SIZE + threadIdx.y;
    size_t col = blockIdx.x * TILE_SIZE + threadIdx.x;

    float sum = 0.0f;

    for (size_t t = 0; t < K; t += TILE_SIZE)
    {

        size_t a_col = t + threadIdx.x;
        if (row < M && a_col < K)
            tileA[threadIdx.y][threadIdx.x] = A[row * K + a_col];
        else
            tileA[threadIdx.y][threadIdx.x] = 0.0f;

        size_t b_row = t + threadIdx.y;
        if (b_row < K && col < N)
            tileB[threadIdx.y][threadIdx.x] = B[b_row * N + col];
        else
            tileB[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        for (size_t k = 0; k < TILE_SIZE; ++k)
        {
            sum += tileA[threadIdx.y][k] *tileB[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < M && col < N)
    {
        C[row * N + col] = sum;
    }
}

/*
性能瓶颈:
1.每一轮循环都需要两次线程同步
2.在共享内存读两次,做一次浮点乘加
3.搬运方式还很直接：每次都是一个线程搬 1 个 float（4 字节），没有用 float2 / float4 一次拿更宽的数据。
4.共享内存访问：tileA 按行读，tileB 按列读 一旦分块尺寸或访问步长撞上共享内存 Bank 的对应关系，就容易出现 Bank Conflict
*/
int main()
{
    constexpr size_t M = 4096;
    constexpr size_t K = 4096;
    constexpr size_t N = 4096;



    // 1. 配置 Grid 和 Block
    dim3 block(TILE_SIZE, TILE_SIZE);

    dim3 grid(
        N / TILE_SIZE,
        M / TILE_SIZE
    );

    // 2. 初始化矩阵
    std::vector<float> h_A(M * K, 1.0f);
    std::vector<float> h_B(K * N, 1.0f);
    std::vector<float> h_C(M * N, 0.0f);

    // 3. 分配 GPU 显存
    DeviceBuffer<float> d_A(M * K);
    DeviceBuffer<float> d_B(K * N);
    DeviceBuffer<float> d_C(M * N);

    // 4. 复制数据到 GPU
    d_A.copyFromHost(h_A);
    d_B.copyFromHost(h_B);

    // 5. Benchmark
    auto launch_gemm = [&]()
    {
        GEMM02<<<grid, block>>>(
            d_C.data(),
            d_A.data(),
            d_B.data(),
            M,
            N,
            K
        );
    };

    float avg_ms = benchmarkKernel(launch_gemm);

    // 6. 计算 TFLOPS
    double total_flops = 2.0 * M * N * K;

    double gflops =
        total_flops / (avg_ms * 1e6);

    double tflops = gflops / 1000.0;

    // 7. 获取 GPU 计算结果
    d_C.copyToHost(h_C);

    // 8. 正确性验证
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
    std::cout << "========== GEMM02 ==========\n";

    std::cout << "Matrix A: "
              << M << " x " << K << '\n';

    std::cout << "Matrix B: "
              << K << " x " << N << '\n';

    std::cout << "Matrix C: "
              << M << " x " << N << '\n';

    std::cout << "Grid Size: "
              << grid.x << " x " << grid.y << '\n';

    std::cout << "Block Size: "
              << block.x << " x " << block.y << '\n';

    std::cout << "Average Time: "
              << avg_ms << " ms\n";

    std::cout << "Performance: "
              << gflops << " GFLOPS\n";

    std::cout << "Performance: "
              << tflops << " TFLOPS\n";

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL") << '\n';

    std::cout << "============================\n";

    return 0;
}