#include <iostream>
#include <vector>
#include <cmath>
#include "cuda_utils.cuh"

__global__ void vector_sum04(float *result, const float *a, size_t n)
{
    size_t idx = threadIdx.x;
    size_t tid = blockDim.x * blockIdx.x + threadIdx.x;
    extern __shared__ float data[];

    float locallocalsum = 0.0f;

    // 1. 按 float4（128-bit 向量化）进行 Grid-Stride 跨步读取
    size_t vec_n = n / 4;
    const float4 *vec_a = reinterpret_cast<const float4 *>(a);

    for (size_t i = tid; i < vec_n; i += gridDim.x * blockDim.x)
    {
        float4 v = vec_a[i];
        locallocalsum += (v.x + v.y + v.z + v.w);
    }

    // 2. 处理末尾零头（当 n 不能被 4 整除时，补齐最后最多 3 个元素）
    size_t tail_idx = vec_n * 4 + tid;
    if (tail_idx < n)
    {
        locallocalsum += a[tail_idx];
    }

    // 3. 写入共享内存并同步
    data[idx] = locallocalsum;
    __syncthreads();

    // 4. Block 内部共享内存树状归约
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2)
    {
        if (idx < stride)
        {
            data[idx] += data[idx + stride];
        }
        __syncthreads();
    }

    // 5. 每个 Block 的 0 号线程原子累加到全局最终结果
    if (idx == 0)
    {
        atomicAdd(result, data[0]);
    }
}

int main()
{
    const size_t N = 10'000'000;

    // 1. 准备测试数据：1000 万个 1.0f（总和应该等于 10,000,000）
    std::vector<float> h_a(N, 1.0f);
    const float expected_sum = static_cast<float>(N);

    // 2. 申请显存并拷贝数据
    DeviceBuffer<float> d_a(N);
    d_a.copyFromHost(h_a);

    size_t thread = 256;
    size_t block = 256;
    DeviceBuffer<float> d_sum(1);

    // 3. 测速（每次运行前必须用 cudaMemset 清零 d_sum，避免 atomicAdd 跨次累加）
    float avg_ms = benchmarkKernel([&]()
    {
        cudaMemset(d_sum.data(), 0, sizeof(float));
        vector_sum04<<<block, thread, thread * sizeof(float)>>>(d_sum.data(), d_a.data(), N);
    });

    std::vector<float> h_sum(1);
    d_sum.copyToHost(h_sum);
    float gpu_sum = h_sum[0];

    // 4. 校验结果
    if (std::fabs(gpu_sum - expected_sum) > 1.0f)
    {
        std::cout << "计算错误！期望: " << expected_sum << ", 实际: " << gpu_sum << '\n';
        return -1;
    }

    // 5. 计算有效带宽
    double total_bytes = 1.0 * N * sizeof(float);
    double bandwidth_gb_s = (total_bytes / 1e9) / (avg_ms / 1000.0);

    std::cout << "计算正确！总和: " << gpu_sum << '\n';
    std::cout << "平均用时: " << avg_ms << " ms\n";
    std::cout << "有效带宽: " << bandwidth_gb_s << " GB/s\n";

    return 0;
}

/*
vector_sum04(float *, const float *, unsigned long)
Begins: 1.34225s                                                   开始时间 
Ends: 1.34277s (+524.046 μs)                                       结束时间
grid:  <<<256, 1, 1>>>                                             grid配置,三维
block: <<<256, 1, 1>>>                                             block配置,三维
Static Shared Memory: 0 bytes                                      固定共享内存大小(对于单个block)
Dynamic Shared Memory: 1,024 bytes                                 动态共享内存大小(对于单个block)
Registers Per Thread: 16                                           系统给每个thread分配多少寄存器  这里指每个线程分配了16个 32-bit 寄存器，也就是64Bytes。
Local Memory Per Thread: 0 bytes                                   系统给每个thread分配多少local memory
Local Memory Total: 8,257,536 bytes                                //跳过 不知道这是啥
 
Shared Memory executed: 32,768 bytes                                //跳过,不知道这是啥
Shared Memory Bank Size: 4 B                                        bank的宽度 用于研究bank冲突
Cluster X: 0
Cluster Y: 0
Cluster Z: 0
Cluster Scheduling Policy: 0
Max Potential Cluster Size: 0
Max Active Clusters: 0                                               cluster集群(多个block)是更高级的架构使用的 这里暂时跳过 我的电脑上做不了
Function Execution Model: Unknown 
Launched from thread: 27408
Latency: ←5.619 ms                                                   判断 GPU 性能瓶颈究竟在计算，还是在任务提交和调度。 这里暂时不用关注
Correlation ID: 203
Stream: Default stream 7                                             这次 Kernel 所属的 CUDA Stream。 

*/

/*
H----->D copy
Begins: 1.32039s
Ends: 1.32709s (+6.692 ms)
HtoD memcpy 40,000,000 bytes
Source memory kind: Pageable
Destination memory kind: Device
Throughput: 5.56658 GiB/s
Copy count: 1
Channel type: Async Memcpy
Launched from thread: 27408
Latency: ←1.836 ms
Correlation ID: 119
Stream: Default stream 7



---
pinned内存 和pageble内存
### 先认识一下场地里的 3 个角色

* **CPU（你）**：负责打包货物、安排发货。
* **GPU（收货工厂）**：等着用你的货做加工。
* **自动传送带（DMA）**：不用你盯着，自己就能把货从 CPU 这边拉到 GPU 工厂。但**它很死板，只认焊死在原地的固定仓库位置**，抓不到会乱跑的货架。

---

1. 用 Pageable Memory（普通内存）= 货放在“会乱跑的货架”上

你平时 `malloc` / `new` 申请的内存，操作系统随时可能为了省地方把它挪位置，甚至塞到地下室（硬盘）去。这就是会乱跑的货架。

假设你要连续发 **4 批货**：

1. 你得先把第 1 批货，从**乱跑的货架**搬进一个**固定仓库（Pinned 中转区）**。
2. 你还得站在旁边**盯着这批货交接稳当**（别在路上被改坏、确保已经安全交给传送带/搬运完成）。
3. 传送带把货拉去 GPU 工厂。
4. 轮到第 2、3、4 批，再重复一遍：**搬进仓库 → 盯着交接 → 拉走**。

**痛点**：

* 每一批都多了一次“从乱跑货架搬进固定仓库”的力气活。
* 你老得停下来盯着交接，没法腾出手同时准备下一批。

---

### 2. 用 Pinned Memory（锁页内存）= 直接把货放进“焊死的固定仓库”

你用 `cudaMallocHost` 申请的内存，就是提前跟操作系统打招呼：“**把这间仓库焊死在原地，谁也不准动！**”

同样是发 **4 批货**：

1. 你直接把第 1 批货放进这个**固定仓库**。
2. 自动传送带（DMA）**直接从固定仓库把货拉走**，送往 GPU 工厂。
3. **直接省掉了“先从乱跑货架搬进仓库”那一步！**

---

### 3. 再加上 `cudaMemcpyAsync`（异步传输）= 真正做到“边拉货、边打包”

光有固定仓库还不够，如果你就一个仓库、还是干完再走，那就只是省了搬运力气。
当你再配上 **两个固定仓库（A 仓库、B 仓库，也就是双缓冲）** + **异步发货（`cudaMemcpyAsync`）**：

1. 你把第 1 批货放进 **A 仓库**，按一下按钮让自动传送带去拉。
2. **你不用站在 A 仓库旁边傻盯着！**
3. 在传送带正从 **A 仓库**拉第 1 批货去 GPU 的同时，你立刻转身去 **B 仓库**打包第 2 批货。
4. 因为 A 和 B 是两间分开的仓库，你打包 B 的时候，绝对不会把 A 里正在拉的货给弄乱。

---

### 一句话总结你的这套比喻

* **普通内存（Pageable）**：货在**会乱跑的货架**上 → 每批都得先**搬进固定仓库** + **盯着交接**，费劲又耽误事。
* **锁页内存（Pinned）**：货直接放在**焊死的固定仓库**里 → **省掉中转搬运**，传送带直接拉走。
* **异步 + 双缓冲**：准备 **A、B 两个固定仓库** → 传送带拉 A 的时候，你安心打包 B，两件事同时干，效率直接拉满。


简单了解下语法:
//申请pinned内存
float* h_data = nullptr;
cudaMallocHost(&h_data, N * sizeof(float));
//异步传输
cudaMemcpyAsync(
    d_data,
    h_data,
    N * sizeof(float),
    cudaMemcpyHostToDevice,
    stream
);
//释放pinned内存
cudaFreeHost(h_data);
*/


/*
GPU Speed Of Light Throughput

Compute (SM) Throughput [%]       7.54                          // SM 计算吞吐量/理论峰值
Memory Throughput [%]             97.36
L1/TEX Cache Throughput [%]       29.73
L2 Cache Throughput [%]           53.86
DRAM Throughput [%]               97.36

Duration [us]                     221.95
Elapsed Cycles [cycle]            306124
SM Active Cycles [cycle]          300312.43
SM Frequency [GHz]                1.38
DRAM Frequency [GHz]              5.87

*/