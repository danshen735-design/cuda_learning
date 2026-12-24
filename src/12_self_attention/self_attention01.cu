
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
// Softmax Kernel 由S计算P
// 一个 Block 负责一行
// ============================================================

// 流程:1.找局部最大 2.找整体最大 3.每个元素减去最大值 4.每个元素做指数  5.规约求和 6.每个元素除以和
// 为啥要找最大值:e的幂次增长太快了
__global__ void softmax_kernel(
    float *P,
    const float *S,
    size_t N,
    size_t M,
    float scale)
{
    size_t row = blockIdx.x;
    size_t tid = threadIdx.x;

    __shared__ float shared_data[BLOCK_SIZE];

    // 计算当前行最大值

    float local_max = -INFINITY;

    for (size_t j = tid; j < M; j += blockDim.x)
    {
        float value = S[row * M + j] * scale;
        local_max = fmaxf(local_max, value);
    }
    shared_data[tid] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            shared_data[tid] = fmaxf(shared_data[tid], shared_data[tid + stride]);
        }
        __syncthreads();
    }
    float row_max = shared_data[0];

    //  计算和

    float local_sum = 0.0f;

    for (size_t j = tid; j < M; j += blockDim.x)
    {
        float value = S[row * M + j] * scale;
        float e = expf(value - row_max);
        P[row * M + j] = e;
        local_sum += e;
    }
    shared_data[tid] = local_sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (tid < stride)
        {
            shared_data[tid] += shared_data[tid + stride];
        }
        __syncthreads();
    }
    float row_sum = shared_data[0];

    // 归一化

    for (size_t j = tid; j < M; j += blockDim.x)
    {
        P[row * M + j] /= row_sum;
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
    // 5. Scale + Softmax：CUDA Kernel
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
