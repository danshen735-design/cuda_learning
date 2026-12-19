#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>



__global__ void sort01(int* data, int n)//<<<1,256>>>处理 256个元素
{
    // 当前线程负责的数组下标
    int tid = threadIdx.x;

    // k：当前排序范围
    for (int k = 2; k <= n; k *= 2)
    {
        // j：当前比较距离
        for (int j = k / 2; j > 0; j /= 2)
        {
            // 计算当前线程的比较对象
            int partner = tid ^ j;

            // 每一对元素只由索引较小的线程负责
            if (partner > tid)
            {
                // 判断当前比较方向
                bool ascending = ((tid & k) == 0);

                // 读取两个元素
                int a = data[tid];
                int b = data[partner];

                // 升序
                if (ascending)
                {
                    if (a > b)
                    {
                        data[tid] = b;
                        data[partner] = a;
                    }
                }
                // 降序
                else
                {
                    if (a < b)
                    {
                        data[tid] = b;
                        data[partner] = a;
                    }
                }
            }

            // 等待当前轮所有线程完成
            __syncthreads();
        }
    }
}
int main()
{
    constexpr int N = 256;
    constexpr int WARMUP = 5;
    constexpr int TEST = 50;

    // 构造逆序数组
    std::vector<int> h_input(N);

    for (int i = 0; i < N; ++i)
        h_input[i] = N - i;

    DeviceBuffer<int> d_data(N);

    CudaTimer timer;

    // Warmup
    for (int i = 0; i < WARMUP; ++i)
    {
        d_data.copyFromHost(h_input);

        sort01<<<1, 256>>>(d_data.data(), N);

        CUDA_CHECK_LAST();
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // Benchmark
    float total_ms = 0.0f;

    for (int i = 0; i < TEST; ++i)
    {
        // 恢复输入，不计入 Kernel 时间
        d_data.copyFromHost(h_input);

        timer.start();

        sort01<<<1, 256>>>(d_data.data(), N);

        timer.stop();

        CUDA_CHECK_LAST();

        total_ms += timer.elapsed_ms();
    }

    float avg_ms = total_ms / TEST;

    std::cout << "N: " << N << '\n';
    std::cout << "Grid: 1, Block: 256\n";
    std::cout << "Average Kernel Time: "
              << avg_ms << " ms\n";

    std::cout << "Average Kernel Time: "
              << avg_ms * 1000.0f << " us\n";

    return 0;
}