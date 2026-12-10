#include <iostream>
#include <vector>
#include <cmath>
#include "cuda_utils.cuh"

__global__ void saxpy02(float *c, const float a, const float *x, const float *y, const size_t n)
{
    // 1. 视角转换：把 float* 指针强转成 float4*（不消耗任何运行时间）
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    const float4 *y4 = reinterpret_cast<const float4 *>(y);
    float4 *c4 = reinterpret_cast<float4 *>(c);

    size_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    size_t num_vec4 = n / 4; // 一共有多少个完整的 float4

    // 2. 主体部分：每个线程一次读写 4 个 float
    if (tid < num_vec4)
    {
        float4 vx = x4[tid];
        float4 vy = y4[tid];

        float4 vc;
        vc.x = a * vx.x + vy.x;
        vc.y = a * vx.y + vy.y;
        vc.z = a * vx.z + vy.z;
        vc.w = a * vx.w + vy.w;

        c4[tid] = vc;
    }

    // 3. 尾巴部分：处理 n 不能被 4 整除时多出来的最后 1~3 个元素
    size_t remainder = n % 4;
    if (tid < remainder)
    {
        size_t idx = num_vec4 * 4 + tid;
        c[idx] = a * x[idx] + y[idx];
    }
}

int main()
{
    // 测试规模：1000 万个 float（约 40 MB/向量）
    const size_t N = 10'000'000;

    // 2. 在 CPU 准备初始数据
    std::vector<float> h_x(N, 1.0f); // 全是 1.0
    std::vector<float> h_y(N, 2.0f); // 全是 2.0
    std::vector<float> h_z(N);
    const float a = 2.5f; // 计算ax+y

    // 3. 在gpu申请内存
    DeviceBuffer<float> d_x(N);
    DeviceBuffer<float> d_y(N);
    DeviceBuffer<float> d_z(N);

    // 4. 把cpu的数据复制到gpu
    d_x.copyFromHost(h_x);
    d_y.copyFromHost(h_y);

    // 5. 配置blcok,thread
    size_t thread = 256;
     size_t block = ((N + 3) / 4 + thread - 1) / thread;

    // 6. 启动kernel,并计时
    float avg_ms = benchmarkKernel([&]() { saxpy02<<<block, thread>>>(d_z.data(), a, d_x.data(), d_y.data(), N);});
    // 7. 把gpu的数据复制回cpu
    d_z.copyToHost(h_z);
    // 8. 检查结果
    for (size_t i = 0; i < N; i++)
    {
        if (std::fabs(h_z[i] - 4.5f) > 1e-5f)
        {
            std::cout << "计算错误" << '\n';
            return -1;
        }
    }
    // 8. 计算有效显存带宽（每次元素计算涉及：读 x + 读 y + 写 z = 3 次 float 访存）
    double total_bytes = 3.0 * N * sizeof(float);
    double bandwidth_gb_s = (total_bytes / 1e9) / (avg_ms / 1000.0);

    std::cout << "计算正确！\n";
    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return 0;
}