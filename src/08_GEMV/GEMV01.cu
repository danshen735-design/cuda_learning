#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

// 测试矩阵4096*4096
// 启动配置<<<512,256>>>  一个warp负责一行,因此一个block负责8行 ,于是要512个block
__global__ void GEMV01(float *out, const float *V, const float *M, size_t n, size_t k)
{
    size_t idx = threadIdx.x;
    
   
    // 计算线程负责哪一行,以及线程负责这一行的哪部分元素
    int block_warp_id = idx / 32;              // 当前线程在所属 block 中的 warp 编号 (0..7)
    int lane_id = idx % 32;                    // 当前线程在所属 warp 中的编号 (0..31)
    int block_row_start = blockIdx.x * 8;      // 当前 block 负责的起始行号
    int row = block_row_start + block_warp_id; // 当前线程负责的矩阵行号
    int col_start = 128 * lane_id;             // 当前线程负责的矩阵起始列号 它总共负责128列

    
    float sum = 0.0f;
    for (int i = 0; i < 128; ++i)
    {
        int col = col_start + i;
        sum += M[row*k+col] * V[col];
    }

    for (int offset = 16; offset > 0; offset /= 2)
    {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }

    if (lane_id == 0)
    {
        out[row] = sum;
    }


}
__global__ void x_GEMV01(float *out, const float *V, const float *M, size_t n, size_t k)
{
    size_t idx = threadIdx.x;
    
   
    // 计算线程负责哪一行,以及线程负责这一行的哪部分元素
    int block_warp_id = idx / 32;              // 当前线程在所属 block 中的 warp 编号 (0..7)
    int lane_id = idx % 32;                    // 当前线程在所属 warp 中的编号 (0..31)
    int block_row_start = blockIdx.x * 8;      // 当前 block 负责的起始行号
    int row = block_row_start + block_warp_id; // 当前线程负责的矩阵行号
    int col_start = lane_id;             // 当前线程负责的矩阵起始列号 它总共负责128列分别是lane_id,lane_id+32,....

    
    float sum = 0.0f;
    for (int i = 0; i < 128; ++i)
    {
        int col = col_start + i*32;
        sum += M[row*k+col] * V[col];
    }

    for (int offset = 16; offset > 0; offset /= 2)
    {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }

    if (lane_id == 0)
    {
        out[row] = sum;
    }


}
int main()
{
    constexpr size_t M = 4096;
    constexpr size_t K = 4096;

    constexpr size_t BLOCK_SIZE = 256;
    constexpr size_t GRID_SIZE = 512;

    // 1. 初始化矩阵和向量
    std::vector<float> h_M(M * K, 1.0f);
    std::vector<float> h_V(K, 1.0f);
    std::vector<float> h_out(M, 0.0f);

    // 2. 分配GPU显存
    DeviceBuffer<float> d_M(M * K);
    DeviceBuffer<float> d_V(K);
    DeviceBuffer<float> d_out(M);

    // 3. 复制数据到GPU
    d_M.copyFromHost(h_M);
    d_V.copyFromHost(h_V);

    // 4. 测试 GEMV01：原始版本
    auto launch_gemv01 = [&]()
    {
        GEMV01<<<GRID_SIZE, BLOCK_SIZE>>>(
            d_out.data(),
            d_V.data(),
            d_M.data(),
            M,
            K
        );
    };

    float time01 = benchmarkKernel(launch_gemv01);

    // 获取 GEMV01 的结果
    d_out.copyToHost(h_out);

    bool correct01 = true;

    for (size_t i = 0; i < M; ++i)
    {
        if (std::abs(h_out[i] - K) > 1e-3f)
        {
            correct01 = false;
            break;
        }
    }

    // 5. 测试 x_GEMV01：合并访存版本
    auto launch_x_gemv01 = [&]()
    {
        x_GEMV01<<<GRID_SIZE, BLOCK_SIZE>>>(
            d_out.data(),
            d_V.data(),
            d_M.data(),
            M,
            K
        );
    };

    float time02 = benchmarkKernel(launch_x_gemv01);

    // 获取 x_GEMV01 的结果
    d_out.copyToHost(h_out);

    bool correct02 = true;

    for (size_t i = 0; i < M; ++i)
    {
        if (std::abs(h_out[i] - K) > 1e-3f)
        {
            correct02 = false;
            break;
        }
    }

    // 6. 计算有效带宽
    double total_bytes =
        (M * K + K + M) * sizeof(float);

    double bandwidth01 =
        total_bytes / (time01 * 1e6);

    double bandwidth02 =
        total_bytes / (time02 * 1e6);

    // 7. 输出测试结果
    std::cout << "========== GEMV Benchmark ==========\n";

    std::cout << "Matrix Size: "
              << M << " x " << K << '\n';

    std::cout << "Grid Size: "
              << GRID_SIZE << '\n';

    std::cout << "Block Size: "
              << BLOCK_SIZE << '\n';

    std::cout << "\n---------- GEMV01 ----------\n";

    std::cout << "Average Time: "
              << time01 << " ms\n";

    std::cout << "Effective Bandwidth: "
              << bandwidth01 << " GB/s\n";

    std::cout << "Correctness: "
              << (correct01 ? "PASS" : "FAIL") << '\n';

    std::cout << "\n---------- x_GEMV01 ----------\n";

    std::cout << "Average Time: "
              << time02 << " ms\n";

    std::cout << "Effective Bandwidth: "
              << bandwidth02 << " GB/s\n";

    std::cout << "Correctness: "
              << (correct02 ? "PASS" : "FAIL") << '\n';

    // 8. 计算优化倍数
    std::cout << "\n---------- Comparison ----------\n";

    std::cout << "Speedup: "
              << time01 / time02 << "x\n";

    std::cout << "Bandwidth Improvement: "
              << bandwidth02 / bandwidth01 << "x\n";

    std::cout << "====================================\n";

    return 0;
}