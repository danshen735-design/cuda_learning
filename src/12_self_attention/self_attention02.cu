#include "cuda_utils.cuh"
#include <cublas_v2.h>

#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <iomanip>

// ============================================================
// 测试参数
// ============================================================

constexpr size_t N = 1024;
constexpr size_t M = 1024;
constexpr size_t DK = 64;
constexpr size_t DV = 64;

// Q：N × DK = 1024 × 64
constexpr size_t Q_SIZE = N * DK;

// K：M × DK = 1024 × 64
constexpr size_t K_SIZE = M * DK;

// V：M × DV = 1024 × 64
constexpr size_t V_SIZE = M * DV;

// S=QK'：N × M = 1024 × 1024
constexpr size_t S_SIZE = N * M;

// P=softmax(S/(DK^0.5))：N × M = 1024 × 1024
constexpr size_t P_SIZE = N * M;

// O=PV：N × DV = 1024 × 64
constexpr size_t O_SIZE = N * DV;

constexpr int BLOCK_SIZE = 256;

// ============================================================
// Online Softmax Kernel
// 一个 Block 负责一行
// ============================================================

__global__ void softmax_kernel(
    float *P,
    const float *S,
    size_t N,
    size_t M,
    float scale)
{
    size_t row = blockIdx.x;
    size_t tid = threadIdx.x;

    __shared__ float shared_max[BLOCK_SIZE];
    __shared__ float shared_sum[BLOCK_SIZE];

    float local_max = -INFINITY;
    float local_sum = 0.0f;

    for (size_t j = tid; j < M; j += blockDim.x)
    {
        float value = S[row * M + j] * scale;

        float new_max = fmaxf(local_max, value);

        local_sum =local_sum * expf(local_max - new_max) + expf(value - new_max);

        local_max = new_max;
    }

    shared_max[tid] = local_max;
    shared_sum[tid] = local_sum;

    __syncthreads();

    for (int stride = blockDim.x / 2;stride > 0;stride /= 2)
    {
        if (tid < stride)
        {
            float max_a = shared_max[tid];
            float max_b = shared_max[tid + stride];

            float sum_a = shared_sum[tid];
            float sum_b = shared_sum[tid + stride];

            float new_max = fmaxf(max_a, max_b);

            float new_sum =sum_a * expf(max_a - new_max) + sum_b * expf(max_b - new_max);

            shared_max[tid] = new_max;
            shared_sum[tid] = new_sum;
        }

        __syncthreads();
    }

    float row_max = shared_max[0];
    float row_sum = shared_sum[0];

    // 归一化
    for (size_t j = tid; j < M; j += blockDim.x)
    {
        float value = S[row * M + j] * scale;
        P[row * M + j] = expf(value - row_max) / row_sum;
    }
}

// ============================================================
// Main
// ============================================================

int main()
{
    // 1. 初始化输入数据

    std::mt19937 gen(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> h_Q(Q_SIZE);
    std::vector<float> h_K(K_SIZE);
    std::vector<float> h_V(V_SIZE);

    for (auto &x : h_Q)
        x = dist(gen);

    for (auto &x : h_K)
        x = dist(gen);

    for (auto &x : h_V)
        x = dist(gen);

    // 2. 分配 GPU 显存

    DeviceBuffer<float> d_Q(Q_SIZE);
    DeviceBuffer<float> d_K(K_SIZE);
    DeviceBuffer<float> d_V(V_SIZE);

    DeviceBuffer<float> d_S(S_SIZE);
    DeviceBuffer<float> d_P(S_SIZE);
    DeviceBuffer<float> d_O(O_SIZE);

    d_Q.copyFromHost(h_Q);
    d_K.copyFromHost(h_K);
    d_V.copyFromHost(h_V);

    // 3. 创建 cuBLAS Handle

    cublasHandle_t handle;
    cublasCreate(&handle);

    float alpha = 1.0f;
    float beta = 0.0f;

    // ========================================================
    // 4. QK^T：cuBLAS
    // ========================================================

    auto launch_qk = [&]()
    {
        cublasSgemm(
            handle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            M,
            N,
            DK,
            &alpha,
            d_K.data(),
            DK,
            d_Q.data(),
            DK,
            &beta,
            d_S.data(),
            M);
    };

    float qk_ms = benchmarkKernel(
        launch_qk, 5, 50);

    // ========================================================
    // 5. Scale + Online Softmax：CUDA Kernel
    // ========================================================

    float scale =
        1.0f / std::sqrt(static_cast<float>(DK));

    auto launch_softmax = [&]()
    {
        softmax_kernel<<<N, BLOCK_SIZE>>>(
            d_P.data(),
            d_S.data(),
            N,
            M,
            scale);
    };

    float softmax_ms = benchmarkKernel(
        launch_softmax, 5, 50);

    // ========================================================
    // 6. PV：cuBLAS
    // ========================================================

    auto launch_pv = [&]()
    {
        cublasSgemm(
            handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            DV,
            N,
            M,
            &alpha,
            d_V.data(),
            DV,
            d_P.data(),
            M,
            &beta,
            d_O.data(),
            DV);
    };

    float pv_ms = benchmarkKernel(
        launch_pv, 5, 50);

    // ========================================================
    // 7. 整体 Benchmark
    // ========================================================

    auto launch_attention = [&]()
    {
        launch_qk();
        launch_softmax();
        launch_pv();
    };

    float total_ms = benchmarkKernel(
        launch_attention, 5, 50);

    // ========================================================
    // 8. 输出结果
    // ========================================================

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "\n========== Attention01 ==========\n";

    std::cout << "Q Size: "
              << N << " x " << DK << '\n';

    std::cout << "K Size: "
              << M << " x " << DK << '\n';

    std::cout << "V Size: "
              << M << " x " << DV << '\n';

    std::cout << "QK^T Time: "
              << qk_ms << " ms\n";

    std::cout << "Softmax Time: "
              << softmax_ms << " ms\n";

    std::cout << "PV Time: "
              << pv_ms << " ms\n";

    std::cout << "Total Time: "
              << total_ms << " ms\n";

    cublasDestroy(handle);

    return 0;
}


/*
把大矩阵切成小块做分块矩阵乘法。针对每一行的小块，从左到右往后扫，扫一块、算一块、更新一次最大值和累计值。
因为扫描途中看到的局部 max 不一定是整行的最终 max，所以每次发现更大的 max，就顺手把之前攒下来的旧结果统一缩小修正，永远不用回头重读旧块。
这个方法为:FlashAttention

*/