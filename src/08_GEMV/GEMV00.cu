#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>
#include <cublas_v2.h>

int main()
{
    constexpr size_t M = 4096;
    constexpr size_t K = 4096;

    // 1. 初始化矩阵和向量
    std::vector<float> h_A(M * K);
    std::vector<float> h_x(K);
    std::vector<float> h_y(M);

    for (size_t i = 0; i < M * K; ++i)
        h_A[i] = 1.0f;

    for (size_t i = 0; i < K; ++i)
        h_x[i] = 1.0f;

    // 2. 分配GPU显存
    DeviceBuffer<float> d_A(M * K);
    DeviceBuffer<float> d_x(K);
    DeviceBuffer<float> d_y(M);

    d_A.copyFromHost(h_A);
    d_x.copyFromHost(h_x);

    // 3. 创建cuBLAS句柄
    cublasHandle_t handle;
    cublasCreate(&handle);

    // 4. GEMV参数
    const float alpha = 1.0f;
    const float beta = 0.0f;

    // 5. 调用cuBLAS
    auto launch_gemv = [&]()
    {
        cublasSgemv(
            handle,
            CUBLAS_OP_T,
            K,
            M,
            &alpha,
            d_A.data(),
            K,
            d_x.data(),
            1,
            &beta,
            d_y.data(),
            1
        );
    };

    // 6. 性能测试
    float avg_ms = benchmarkKernel(launch_gemv);

    // 7. 获取计算结果
    d_y.copyToHost(h_y);

    // 8. 正确性检查
    bool correct = true;

    for (size_t i = 0; i < M; ++i)
    {
        if (std::abs(h_y[i] - K) > 1e-3f)
        {
            correct = false;
            break;
        }
    }

    std::cout << "GEMV Average Time: "
              << avg_ms << " ms\n";

    std::cout << "Correctness: "
              << (correct ? "PASS" : "FAIL") << '\n';

    cublasDestroy(handle);

    return 0;
}