#include "cuda_utils.cuh"
#include <iostream>
#include <vector>
#include <cmath>
#include <thrust/partition.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>
/*
thrust::stable_partition(thrust::device,first, last,predicate);

thrust::device	指定在 GPU 上执行
first	数据起始位置
last	数据末尾的下一个位置
predicate	判断元素属于哪一组的条件
其中 predicate 称为谓词，就是一个返回 bool 的判断函数。
- 返回 true：元素放在前面。
- 返回 false：元素放在后面。
两组内部均保持原有的相对顺序。
*/

int main()
{
    constexpr size_t N = 256 * 256;

    // 构造测试数据（非负 int）
    std::vector<int> h_input(N);

    for (size_t i = 0; i < N; ++i)
    {
        h_input[i] = static_cast<int>(
            (i * 31337ULL + 12345ULL) % 2000000000ULL
        );
    }

    // GPU 内存
    DeviceBuffer<int> d_data(N);

    // 复制数据到 GPU
    d_data.copyFromHost(h_input);

    // 获取 Thrust 设备迭代器
    auto begin = thrust::device_pointer_cast(d_data.data());//把指向申请的gpu地址的int* 转换为thrust能用的

    CudaTimer timer;

    timer.start();

    // Binary LSD Radix Sort
    // 每轮处理一个二进制位
    for (unsigned int bit = 0; bit < 31; ++bit)
    {
        // 定义当前轮的判断规则
        auto is_bit_zero = [bit] __host__ __device__ (int value)   
        {
            unsigned int x = static_cast<unsigned int>(value);

            return ((x >> bit) & 1u) == 0u;
        };//lambda表达式  这里可以去掉host

        // 稳定划分：0 放前面，1 放后面
        thrust::stable_partition(thrust::device,begin,begin + N,is_bit_zero);
    }

    timer.stop();

    CUDA_CHECK_LAST();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::cout << "N: " << N << '\n';
    std::cout << "Radix Bits: 31\n";

    std::cout << "Execution Time: "
              << timer.elapsed_ms() << " ms\n";

    return 0;
}