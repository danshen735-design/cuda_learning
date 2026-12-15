#include <iostream>
#include <vector>
#include <cmath>
#include "cuda_utils.cuh"
// 这里假设输入数组就只有256个元素 我们用一个block 256个线程去处理
// 思路:
// step1. 让每个线程去1读取输入数组的一个元素 进行判断 如果大于0 取1 ,否则取0 ;得到一个与原数组长度相同的flag数组
// step2. 对flag数组做exclusive scan 这样可以得到在某个元素之前有几个元素大于0
__global__ void stable01(int *out, int *count, const int *in, size_t n)
{
    size_t idx = threadIdx.x;
    extern __shared__ int data[]; // 这个动态数组长度由kernel启动时确定 ,长度应与原数组长度的2倍相同
    int *FLAG = data;
    int *prefix = data + n;
    if ((idx < n) && (in[idx] > 0))
    {
        FLAG[idx] = 1;
        prefix[idx] = 1;
    }
    else
    {
        FLAG[idx] = 0;
        prefix[idx] = 0;
    }
    __syncthreads();
    for (size_t i = 2; i <= n; i *= 2)
    {
        if ((idx + 1) % i == 0)
            prefix[idx] = prefix[idx] + prefix[idx - i / 2];
        __syncthreads();
    }
    if (idx == 0)
    {
        count[0] = prefix[n - 1];
        prefix[n - 1] = 0;
    }
    __syncthreads();
    for (size_t i = n; i > 1; i /= 2)
    {
        if ((idx + 1) % i == 0)
        {
            int temp = prefix[idx];
            prefix[idx] = prefix[idx] + prefix[idx - i / 2];
            prefix[idx - i / 2] = temp;
        }

        __syncthreads();
    }
    if (FLAG[idx] == 1)
        out[prefix[idx]] = in[idx];
}
int main()
{
    constexpr size_t N = 256;
    constexpr int GRID_SIZE = 1;
    constexpr int BLOCK_SIZE = 256;

    // 1. 准备输入数据
    // 0, -1, 2, -3, 4, -5 ...
    std::vector<int> h_in(N);

    for (size_t i = 0; i < N; ++i)
    {
        if (i % 2 == 0)
            h_in[i] = static_cast<int>(i);
        else
            h_in[i] = -static_cast<int>(i);
    }

    // 2. CPU Reference：Stable Compaction
    std::vector<int> cpu_out;

    for (size_t i = 0; i < N; ++i)
    {
        if (h_in[i] > 0)
        {
            cpu_out.push_back(h_in[i]);
        }
    }

    // 3. 初始化 GPU 输出
    std::vector<int> h_out(N, -999);
    std::vector<int> h_count(1, 0);

    // 4. 分配 GPU 显存
    DeviceBuffer<int> d_in(N);
    DeviceBuffer<int> d_out(N);
    DeviceBuffer<int> d_count(1);

    d_in.copyFromHost(h_in);
    d_out.copyFromHost(h_out);

    // 5. Shared Memory 大小
    const size_t shared_bytes =
        2 * N * sizeof(int);

    // 6. Kernel 启动
    auto launch_stable = [&]()
    {
        stable01<<<GRID_SIZE, BLOCK_SIZE, shared_bytes>>>(
            d_out.data(),
            d_count.data(),
            d_in.data(),
            N
        );
    };

    // 7. 预热 + 多次迭代计时
    float avg_ms = benchmarkKernel(launch_stable, 5, 50);

    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    // 8. 拷回结果
    d_out.copyToHost(h_out);
    d_count.copyToHost(h_count);

    // 9. 正确性验证
    bool is_correct = true;

    if (h_count[0] != static_cast<int>(cpu_out.size()))
    {
        std::cout << "元素数量错误！\n";
        std::cout << "CPU: " << cpu_out.size() << '\n';
        std::cout << "GPU: " << h_count[0] << '\n';

        is_correct = false;
    }

    for (size_t i = 0; i < cpu_out.size(); ++i)
    {
        if (h_out[i] != cpu_out[i])
        {
            std::cout << "校验失败！\n";
            std::cout << "下标: " << i << '\n';
            std::cout << "CPU: " << cpu_out[i] << '\n';
            std::cout << "GPU: " << h_out[i] << '\n';

            is_correct = false;
            break;
        }
    }

    // 10. 计算有效带宽
    // 输入读取 N 个 int
    // Scatter 阶段读取 K 个 int
    // 输出写入 K 个 int
    // count 写入 1 个 int

    const double total_bytes =
        (N + 2.0 * cpu_out.size() + 1.0) * sizeof(int);

    const double bandwidth_gb_s =
        (total_bytes / 1e9) /
        (static_cast<double>(avg_ms) / 1000.0);

    // 11. 输出结果
    if (is_correct)
    {
        std::cout << "计算正确！\n";

        std::cout << "输入元素数量: " << N << '\n';
        std::cout << "保留元素数量: " << h_count[0] << '\n';

        std::cout << "压缩结果: ";

        for (size_t i = 0; i < cpu_out.size(); ++i)
        {
            std::cout << h_out[i] << " ";
        }

        std::cout << '\n';
    }
    else
    {
        std::cout << "计算错误！\n";
    }

    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return is_correct ? 0 : 1;
}