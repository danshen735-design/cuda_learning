#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>

__global__ void convolution01(
    float *out,
    size_t m,
    const float *input,
    const float *filter,
    size_t n,
    size_t k)
// 参数含义: input是数组,长度为n   filter是卷积核,长度为k(K<=n)   out是输出数组,长度为n-k+1=m(这里m是输入,不是这个kernel计算的 在cpu中计算)
// 测试数据: n=1'000'0000 k=31
// 启动配置:<<<39063,256>>> 让每个thread去计算输出数组的一个元素
{
    size_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    /*
    线程需要原数组的哪31个元素(采取左闭右开表示):thread 0 ------>0---31    thread1----->1---32
    thread tid------>tid----tid+31       thread m-1------>m-1----m+30  (k=31)
    */
    if (tid < m)
    {
        float sum = 0.0f;

        for (size_t i = 0; i < k; i++)
        {
            sum += input[tid + i] * filter[i];
        }

        out[tid] = sum;
    }
}
/*
性能瓶颈:
反复读取:每个Block 在代码层面共读取7936个输入元素,但是这7936次读取，涉及的不同元素实际上只有286个.
当然，重复读取的数据可能被 L1、L2 Cache 缓存，并不意味着实际访问显存7936次。


*/
int main()
{
    constexpr size_t N = 10'000'000;
    constexpr size_t K = 31;
    constexpr size_t M = N - K + 1;

    constexpr int BLOCK_SIZE = 256;
    constexpr int GRID_SIZE = (M + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // 1. 初始化输入数据
    std::vector<float> h_input(N, 1.0f);
    std::vector<float> h_filter(K, 1.0f);
    std::vector<float> h_out(M, 0.0f);

    // 2. 分配GPU显存
    DeviceBuffer<float> d_input(N);
    DeviceBuffer<float> d_filter(K);
    DeviceBuffer<float> d_out(M);

    // 3. 拷贝输入数据到GPU
    d_input.copyFromHost(h_input);
    d_filter.copyFromHost(h_filter);

    // 4. Benchmark
    auto launch_convolution = [&]()
    {
        convolution01<<<GRID_SIZE, BLOCK_SIZE>>>(
            d_out.data(),
            M,
            d_input.data(),
            d_filter.data(),
            N,
            K
        );
    };

    float avg_ms = benchmarkKernel(launch_convolution);

    // 5. 计算有效带宽
    double total_bytes = (N + K + M) * sizeof(float);

    double bandwidth_gb_s = total_bytes / (avg_ms * 1e6);

    // 6. 计算浮点运算性能
    double total_flops = 2.0 * M * K;

    double gflops = total_flops / (avg_ms * 1e6);

    // 7. 获取计算结果
    d_out.copyToHost(h_out);

    // 8. 正确性检查（全1输入，期望结果为31）
    bool correct = true;

    for (size_t i = 0; i < M; ++i)
    {
        if (!(std::abs(h_out[i] - static_cast<float>(K)) <= 1e-5f))
        {
            correct = false;
            break;
        }
    }

    // 9. 输出测试结果
    std::cout << "========== convolution01 ==========\n";
    std::cout << "Input Size: " << N << '\n';
    std::cout << "Filter Size: " << K << '\n';
    std::cout << "Output Size: " << M << '\n';
    std::cout << "Grid Size: " << GRID_SIZE << '\n';
    std::cout << "Block Size: " << BLOCK_SIZE << '\n';
    std::cout << "Average Time: " << avg_ms << " ms\n";
    std::cout << "Effective Bandwidth: " << bandwidth_gb_s << " GB/s\n";
    std::cout << "Performance: " << gflops << " GFLOPS\n";
    std::cout << "Correctness: " << (correct ? "PASS" : "FAIL") << '\n';

    return correct ? 0 : 1;
}