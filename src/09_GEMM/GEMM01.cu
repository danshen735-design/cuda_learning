#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>
__global__ void GEMM01(float *C,const float *A,const float *B,size_t M,size_t N,size_t K)
//启动配置:
// dim3 grid(256, 256);
// dim3 block(16, 16);

{
    // 当前线程负责的列
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;

    // 当前线程负责的行
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N)
    {
        float sum = 0.0f;

        for (size_t k = 0; k < K; ++k)
        {
            sum += A[row * K + k] * B[k * N + col];
        }

        C[row * N + col] = sum;
    }
}
/*
性能瓶颈:
1.在全局内存读两次数据 然后才计算一次乘加
2.重复读取数据 例如:计算c[0][1]和c[0][0]都需要读取A的第0行 我 但我们这种算法根本没有利用中间的读取数据


*/
int main()
{
    constexpr size_t M = 4096;
    constexpr size_t K = 4096;
    constexpr size_t N = 4096;

    constexpr size_t BLOCK_SIZE = 16;

    // 1. 配置 Grid 和 Block
    dim3 block(BLOCK_SIZE, BLOCK_SIZE);

    dim3 grid(
        (N + BLOCK_SIZE - 1) / BLOCK_SIZE,
        (M + BLOCK_SIZE - 1) / BLOCK_SIZE
    );

    // 2. 初始化矩阵
    std::vector<float> h_A(M * K, 1.0f);
    std::vector<float> h_B(K * N, 1.0f);
    std::vector<float> h_C(M * N, 0.0f);

    // 3. 分配GPU显存
    DeviceBuffer<float> d_A(M * K);
    DeviceBuffer<float> d_B(K * N);
    DeviceBuffer<float> d_C(M * N);

    // 4. 复制数据到GPU
    d_A.copyFromHost(h_A);
    d_B.copyFromHost(h_B);

    // 5. Benchmark
    auto launch_gemm = [&]()
    {
        GEMM01<<<grid, block>>>(
            d_C.data(),
            d_A.data(),
            d_B.data(),
            M,
            N,
            K
        );
    };

    float avg_ms = benchmarkKernel(launch_gemm);

    // 6. 计算TFLOPS
    double total_flops = 2.0 * M * N * K;

    double gflops =
        total_flops / (avg_ms * 1e6);

    double tflops = gflops / 1000.0;

    // 7. 获取GPU计算结果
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
    std::cout << "========== GEMM01 ==========\n";

    std::cout << "Matrix A: " << M << " x " << K << '\n';
    std::cout << "Matrix B: " << K << " x " << N << '\n';
    std::cout << "Matrix C: " << M << " x " << N << '\n';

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