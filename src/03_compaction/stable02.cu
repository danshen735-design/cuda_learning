#include <iostream>
#include <vector>
#include <cmath>
#include "cuda_utils.cuh"
// 以下我们简化处理:输入数组长度=256*256*m ; 第一个核函数启动配置 gridsize=256   blockssize=256   
__global__ void computeBlockLocalPrefix(int *block_sum, int *local_prefix, const int *in, size_t n)
// in是输入数组的首地址,n是输入数组的大小;
// int*lock_sum是每个block负责的元素中有多少符合要求的,int*local_prefix是确定每个block中符合要求的元素填入最终
// 压缩数组的相当位置(再加上偏差就是绝对位置)
{
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + idx;
   
   
    // 计算每个线程负责哪些元素
    size_t elementforblock = n / gridDim.x;                 // 每个block计算多少元素
    size_t elementforthread = elementforblock / blockDim.x; // 每个thread计算多少元素
    size_t thread_start = tid * elementforthread;
    size_t thread_end = tid * elementforthread + elementforthread - 1;
    //可修改为适合任意元素大小 见最下面
   
   
   
    // 计算每个线程负责的元素有几个是大于0的,用thread_count去记录
    size_t thread_count = 0;
    for (size_t i = thread_start; i <= thread_end; i++)
    {
        if (in[i] > 0)
            thread_count++;
    }

    // 把thread_count写入共享内存
    extern __shared__ int scan[]; // 这个动态数组的大小与blockDim相同,在启动kernel的时候确定
    scan[idx] = thread_count;
    __syncthreads();
    // 对scan做向上归约
    for (int offset = 2; offset <= blockDim.x; offset *= 2)
    {
        if ((idx + 1) % offset == 0)
            scan[idx] = scan[idx] + scan[idx - offset / 2];
        __syncthreads();
    }
    // 先把scan的最后一个元素赋给block_sum然后再取0
    if (idx == 0)
    {
        block_sum[blockIdx.x] = scan[blockDim.x - 1];
        scan[blockDim.x - 1] = 0;
    }
    __syncthreads();
    // 向下sweep得到exclusive前缀和,即在一个block中,每个线程前面有多少个大于0的元素
    for (int offset = blockDim.x; offset >= 2; offset /= 2)
    {
        if ((idx + 1) % offset == 0)
        {
            int temp = scan[idx];
            scan[idx] = scan[idx] + scan[idx - offset / 2];
            scan[idx - offset / 2] = temp;
        }
        __syncthreads();
    }
    // 计算个block中符合要求的元素填入最终压缩数组的相当位置
    int thread_offset = scan[idx];
    int local_count = 0;
    for (size_t i = thread_start; i <= thread_end; ++i)
    {
        local_prefix[i] = thread_offset + local_count;
        if (in[i] > 0)
        {
            local_count++;
        }
    }
}

__global__ void computeBlockOffsets(int *block_offset,int*count, const int *block_sum, size_t n)
// 这里的n就等于定义一个核函数启动时block的个数,其实并不需要,加上只是为了在引用这个函数的时候提示一下
//第二个核函数启动配置<<<1,256>>>
//计算第一个kernel中每个block的偏差,即每个block之前有多少个符合要求的元素;这里采用ble扫描;计算输入数组中符合要求元素的个数
{

    size_t idx = threadIdx.x;
    extern __shared__ int data[]; // 动态数组 长度等于第一个核函数启动时block的数量
    data[idx] = block_sum[idx];
    __syncthreads();
    for (int offset = 2; offset <= blockDim.x; offset *= 2)
    {
        if ((idx + 1) % offset == 0)
            data[idx] = data[idx] + data[idx - offset / 2];
        __syncthreads();
    }

    if (idx == 0)
    {   
        count[0] = data[blockDim.x - 1];
        data[blockDim.x - 1] = 0;
    }
    __syncthreads();
    for (int offset = blockDim.x; offset >= 2; offset /= 2)
    {
        if ((idx + 1) % offset == 0)
        {
            int temp = data[idx];
            data[idx] = data[idx] + data[idx - offset / 2];
            data[idx - offset / 2] = temp;
        }
        __syncthreads();
    }
    block_offset[idx] = data[idx];
}

__global__ void scatterCompaction(int* out, const int* in,const int* local_prefix,const int* block_offsets,size_t n)
//启动配置<<<256,256>>>
//计算最终的压缩数组
{
    //照抄第一个kernel就行,同样也可以修改成适合任意元素大小的
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + idx;
    size_t elementforblock = n / gridDim.x;
    size_t elementforthread = elementforblock / blockDim.x;
    size_t thread_start = tid * elementforthread;
    size_t thread_end = thread_start + elementforthread;
    


    // 当前 Block 在最终输出数组中的起始位置
    int block_offset = block_offsets[blockIdx.x];

    // 遍历当前线程负责的元素
    for (size_t i = thread_start; i < thread_end; ++i)
    {
        if (in[i] > 0)
        {
            // 计算元素在最终输出数组中的位置
            size_t pos = block_offset + local_prefix[i];

            // 写入压缩数组
            out[pos] = in[i];
        }
    }
}

int main()
{
    // 1. 实验配置
    constexpr int GRID_SIZE = 256;
    constexpr int BLOCK_SIZE = 256;
    constexpr size_t M = 152;

    constexpr size_t N = GRID_SIZE * BLOCK_SIZE * M;

    constexpr size_t SHARED_BYTES = BLOCK_SIZE * sizeof(int);

    // 2. 初始化输入数组
    std::vector<int> h_in(N);

    for (size_t i = 0; i < N; ++i)
    {
        if (i % 2 == 0)
            h_in[i] = static_cast<int>(i);
        else
            h_in[i] = -static_cast<int>(i);
    }

    // 3. 分配 GPU 显存
    DeviceBuffer<int> d_in(N);
    DeviceBuffer<int> d_out(N);

    DeviceBuffer<int> d_block_sum(GRID_SIZE);
    DeviceBuffer<int> d_local_prefix(N);

    DeviceBuffer<int> d_block_offset(GRID_SIZE);
    DeviceBuffer<int> d_count(1);

    // 4. CPU -> GPU
    d_in.copyFromHost(h_in);

    // 5. 定义三个 Kernel 的启动过程
    auto launch = [&]()
    {
        // Kernel 1
        computeBlockLocalPrefix<<<
            GRID_SIZE, BLOCK_SIZE, SHARED_BYTES>>>(
                d_block_sum.data(),
                d_local_prefix.data(),
                d_in.data(),
                N
            );

        // Kernel 2
        computeBlockOffsets<<<
            1, BLOCK_SIZE, SHARED_BYTES>>>(
                d_block_offset.data(),
                d_count.data(),
                d_block_sum.data(),
                GRID_SIZE
            );

        // Kernel 3
        scatterCompaction<<<
            GRID_SIZE, BLOCK_SIZE>>>(
                d_out.data(),
                d_in.data(),
                d_local_prefix.data(),
                d_block_offset.data(),
                N
            );
    };

    // 6. Benchmark
    float avg_ms = benchmarkKernel(launch);

    // 7. GPU -> CPU
    std::vector<int> h_out;
    std::vector<int> h_count;

    d_out.copyToHost(h_out);
    d_count.copyToHost(h_count);

    // 8. 计算有效带宽
    size_t K = static_cast<size_t>(h_count[0]);

    size_t T = GRID_SIZE * BLOCK_SIZE;
    size_t B = GRID_SIZE;

    // 估算逻辑 Global Memory 访问量
    double total_bytes =
        (4.0 * N + 2.0 * K + T + 3.0 * B + 1.0)
        * sizeof(int);

    double bandwidth = total_bytes / (avg_ms * 1e6);

    // 9. 输出结果
    std::cout << "\n========== Stable Compaction ==========\n";

    std::cout << "N: " << N << '\n';

    std::cout << "Grid Size: " << GRID_SIZE << '\n';

    std::cout << "Block Size: " << BLOCK_SIZE << '\n';

    std::cout << "Elements Per Thread: " << M << '\n';

    std::cout << "Compacted Count: " << K << '\n';

    std::cout << "Average Time: " << avg_ms << " ms\n";

    std::cout << "Logical Bandwidth: " << bandwidth << " GB/s\n";

    std::cout << "First 20 Elements:\n";

    for (int i = 0; i < 20; ++i)
    {
        std::cout << h_out[i] << " ";
    }

    std::cout << "\n=======================================\n";

    return 0;
}


/*
size_t total_threads = gridDim.x * blockDim.x;

size_t q = n / total_threads;
size_t r = n % total_threads;//先每个线程处理q个 多余的r个 前r个线程 都多处理一个

size_t elements_for_thread = q + (tid < r ? 1 : 0);

size_t extra_before = (tid < r ? tid : r);

size_t thread_start = tid * q + extra_before;

size_t thread_end = thread_start + elements_for_thread;
*/

/*
性能瓶颈:
1.每个线程需要处理的元素太多了 可考虑增大gridDim ,blockDim,使得每个线程处理元素减少               //容易修改
2.同一轮中，Warp 内线程访问不连续地址,会跳着访问                                                 //对于输入数组的大小比较合适的时候容易修改
3.在第一个kernel中要计算local_prefix;在第三个kernel中又要读取local_prefix中部分元素 有一定重复;  
可以考虑在kernel1中只计算每个 Block 的有效元素数量 把其他剩余的计算放在kernel3里面 不一定会加快    //容易修改














*/

