#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>
#include <cublas_v2.h>

int main()
{
    constexpr size_t M = 4096;
    constexpr size_t K = 4096;
    constexpr size_t N = 4096;

    // 1. 初始化矩阵
    std::vector<float> h_A(M * K, 1.0f);
    std::vector<float> h_B(K * N, 1.0f);
    std::vector<float> h_C(M * N, 0.0f);

    // 2. 分配GPU显存
    DeviceBuffer<float> d_A(M * K);
    DeviceBuffer<float> d_B(K * N);
    DeviceBuffer<float> d_C(M * N);

    // 3. 复制数据到GPU
    d_A.copyFromHost(h_A);
    d_B.copyFromHost(h_B);

    // 4. 创建cuBLAS句柄
    cublasHandle_t handle;
    cublasCreate(&handle);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    // 5. GEMM计算
    auto launch_gemm = [&]()
    {
        cublasStatus_t status = cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            N,
            M,
            K,
            &alpha,
            d_B.data(),
            N,
            d_A.data(),
            K,
            &beta,
            d_C.data(),
            N
        );

        if (status != CUBLAS_STATUS_SUCCESS)
        {
            std::cerr << "cuBLAS GEMM failed\n";
            std::exit(EXIT_FAILURE);
        }
    };

    // 6. 性能测试
    float avg_ms = benchmarkKernel(launch_gemm);

    // 7. 计算GFLOPS
    double total_flops = 2.0 * M * N * K;

    double gflops =
        total_flops / (avg_ms * 1e6);

    double tflops = gflops / 1000.0;

    // 8. 获取结果
    d_C.copyToHost(h_C);

    // 9. 正确性验证
    bool correct = true;

    for (size_t i = 0; i < M * N; ++i)
    {
        if (std::abs(h_C[i] - static_cast<float>(K)) > 1e-2f)
        {
            correct = false;
            break;
        }
    }

    // 10. 输出结果
    std::cout << "========== GEMM00 (cuBLAS) ==========\n";

    std::cout << "Matrix A: " << M << " x " << K << '\n';
    std::cout << "Matrix B: " << K << " x " << N << '\n';
    std::cout << "Matrix C: " << M << " x " << N << '\n';

    std::cout << "Average Time: "
              << avg_ms << " ms\n";

    std::cout << "Performance: "
              << gflops << " GFLOPS\n";

    std::cout << "Performance: "
              << tflops << " TFLOPS\n";

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL") << '\n';

    std::cout << "=====================================\n";

    cublasDestroy(handle);

    return 0;
}