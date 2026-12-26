
# CUDA Parallel Algorithms Learning

基于 C++20、CMake 与 CUDA 手写实现的高性能 GPU 并行算子学习仓库，重点关注访存合并、共享内存（Shared Memory）、Warp Shuffle、原子操作与实测有效带宽优化。

## 📁 项目结构

- `CMakeLists.txt`：CMake 构建配置（自动匹配本机 GPU 算力，默认 Release 优化）
- `include/cuda_utils.cuh`：RAII 显存封装 (`DeviceBuffer<T>`) 与 `cudaEvent` 精准计时工具
- `src/`：GPU并行算子


## 🛠️ 编译与运行

1. 生成构建文件：`cmake -S . -B build`
2. 编译所有算子：`cmake --build build`
3. 运行测试：`./build/vector_sum05`

## 📊 算子性能基准测试 (Benchmark)

> 测试说明：基于 `cudaEvent` 测速，取多次运行平均耗时；计算结果均与 CPU 基准校验 100% 一致。

### 1. SAXPY（向量乘加 $y = a \cdot x + y$，`N = 10,000,000`）

| 版本 | 核心实现策略 | 平均用时 | 有效带宽 |
| :--- | :--- | :---: | :---: |
| `saxpy01` | 基础 Grid-Stride 逐元素访存 | `0.736911 ms` | `162.842 GB/s` |
| `saxpy02` | `float4` 128-bit 向量化访存优化 | **`0.730644 ms`** | **`164.239 GB/s`** |

### 2. Vector Reduction（数组求和归约，`N = 10,000,000`）

| 版本 | 核心实现策略 | Grid / Block 配置 | 平均用时 | 有效带宽 | 性能提升 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `vector_sum01` | 单 Block + Grid-Stride 循环 + 共享内存树状归约 | `<<<1, 256>>>` | `11.3972 ms` | `3.51 GB/s` | 基准 (1.0x) |
| `vector_sum02` | 多 Block + Grid-Stride 循环 + 共享内存归约 + `atomicAdd` | `<<<256, 256>>>` | `0.3283 ms` | `121.84 GB/s` | 34.7x |
| `vector_sum03` | 两阶段多 Kernel 接力归约（无 `cudaMemset`、无原子锁） | `<<<256, 256>>>` + `<<<1, 256>>>` | `0.33847 ms` | `118.179 GB/s` | 33.7x |
| `vector_sum04` | `float4` 向量化访存 + 共享内存归约 + `atomicAdd` | `<<<256, 256>>>` | `0.220143 ms` | `181.7 GB/s` | 51.8x |
| `vector_sum05` | `float4` 向量化访存 + 两级 Warp Shuffle (`__shfl_down_sync`) + 共享内存汇总 | `<<<256, 256>>>` | `0.228364 ms` | `175.159 GB/s` | 49.9x |

### 3. Dot Product（向量点乘，N = 10,000,000）

| 版本 | 核心实现策略 | Grid / Block 配置 | 平均用时 | 有效带宽 | 性能提升 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `dot01` | `float4` 向量化读取 + Shared Memory 树状归约 + `atomicAdd` | `<<<256, 256>>>` | `0.444434 ms` | `180.004 GB/s` | 基准（1.0x） |
| `dot02` | `float4` 向量化读取 + 两级 Warp Shuffle 归约 + Shared Memory 汇总 + `atomicAdd` | `<<<256, 256>>>` | `0.458556 ms` | `174.461 GB/s` | `0.969x` |

### 4. 前缀和（Inclusive Scan）

| 版本 | 核心实现思路 | 测试配置 | 结果校验 | 平均用时 | 有效带宽 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `scan01` | 单 Block Hillis-Steele 双缓冲（`src` / `dst`）动态共享内存前缀和 | `N = 1,000`，`<<<1, 256>>>` | 通过（末尾总和 `499500`） | `0.01872 ms` | `0.42735 GB/s` |
| `scan02` | 多 Block 分块 Hillis-Steele 局部前缀和 + 块总和偏移修正（`add_block_offsets`） | `N = 10,000,000`，`<<<2048, 256>>>` | 通过（最终前缀和 `5e+13`） | `5.38577 ms` | `29.7079 GB/s` |
| `scan03` | 线程内局部前缀和 + Block 内 Hillis-Steele 扫描线程总和 + Block 间偏移修正 | `N = 10,000,000`，`<<<2048, 256>>>` | 通过（最终前缀和 `5e+13`） | `2.70025 ms` | `59.2538 GB/s` |
| `scan04` | 单 Block Blelloch Scan（Upsweep + Downsweep）+ Exclusive 转 Inclusive | `N = 4096`，`<<<1, 256>>>` | 通过（最终前缀和 `8.39066e+06`） | `0.0841952 ms` | `0.389191 GB/s` |
| `scan05` | Multi-Block Blelloch Scan（Block 内 Blelloch + Block 总和 Hillis-Steele + Offset 修正） | `N = 65,536`，`<<<256, 256>>>` | 通过（最终前缀和 `262139`） | `0.051536 ms` | `20.426 GB/s` |

### 5. Unstable Compaction（不稳定压缩）（N = 10,000,000）

| 版本 | 核心实现策略 | Grid / Block | 保留比例 | 平均用时 | 有效带宽 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `unstable01` | 多 Block + AtomicAdd（NVCC 自动 Warp Aggregation） | `<<<39063, 256>>>` | 50% | 0.683061 ms | 87.8399 GB/s |
| `unstable02` | 手动 Warp Aggregation（Ballot + POPC + Rank + Shuffle） | `<<<39063, 256>>>` | 50% | 3.48377 ms | 17.2227 GB/s |

**性能分析：**
- `unstable01` 的 SASS 中出现 `VOTE.ANY`、`POPC`、`ATOM.E.ADD`、`SHFL.IDX` 等指令，表明 NVCC 很可能已经自动进行了 Warp Aggregation。
- `unstable02` 手动实现 Warp Aggregation 后，性能反而下降。
- `unstable01` 比 `unstable02` 快约 5.1 倍。
- 实验说明：手动优化不一定优于编译器优化，需要结合 SASS 和 Benchmark 判断。

### 6. Stable Compaction（稳定压缩）

| 版本 | 核心实现策略 | Grid / Block | 输入规模 | 保留数量 | 平均用时 | 有效带宽 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `stable01` | Flag + Blelloch Exclusive Scan + Scatter | `<<<1, 256>>>` | 256 | 127 | 0.0336307 ms | 0.0607778 GB/s |
| `stable02` | 多 Block + Thread Local Count + Blelloch Scan + Block Offset + Scatter | `<<<256, 256>>>` | 262,144 (M=4) | 131,071 | 0.0807219 ms | 68.2354 GB/s |
| `stable02` | 多 Block + Thread Local Count + Blelloch Scan + Block Offset + Scatter | `<<<256, 256>>>` | 9,961,472 (M=152) | 4,980,735 | 35.3272 ms | 5.64705 GB/s |

### 7. Stable partition（稳定划分）

| 版本 | 核心实现策略 | Grid / Block | 输入规模 | 正数数量 | 平均用时 | 有效带宽 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `stable_partition01` | Multi Block + Thread Local Count + Blelloch Scan + Block Offset + Scatter | `<<<256, 256>>>` | 10,000,000 | 2,500,000 | 46.1833 ms | 5.19668 GB/s |

### 8. Histogram（直方图）

输入为长度 N 的整数数组，元素范围为 [0, 255]，统计每个元素出现的次数。

测试配置：
- N = 10,000,000
- Grid Size = 256
- Block Size = 256
- Bin Count = 256
- Benchmark Iterations = 50

#### 性能测试（Benchmark）

| 版本 | 核心实现策略 | Grid / Block | 输入规模 | 均匀分布平均耗时 | 均匀分布有效带宽 | 高度集中平均耗时 | 高度集中有效带宽 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `histogram01` | Global Memory Atomic | `<<<256, 256>>>` | 10,000,000 | 6.12409 ms | 6.53158 GB/s | 7.46823 ms | 5.35602 GB/s |
| `histogram02` | Shared Memory Histogram + Block Atomic Merge | `<<<256, 256>>>` | 10,000,000 | 1.67281 ms | 23.9119 GB/s | 1.81099 ms | 22.0873 GB/s |
| `histogram03` | Shared Memory + Warp Aggregation + Match Any | `<<<256, 256>>>` | 10,000,000 | 5.72588 ms | 6.98582 GB/s | 5.83774 ms | 6.85197 GB/s |
| `histogram04` | Shared Memory + Warp Aggregation + Grid-Stride | `<<<256, 256>>>` | 10,000,000 | 1.15474 ms | 34.6399 GB/s | 0.415514 ms | 96.2663 GB/s |

#### 优化过程

1. `histogram01`：基础版本，每个线程读取元素后直接使用 Global Memory Atomic 更新对应 Bin。

2. `histogram02`：引入 Shared Memory Histogram。每个 Block 在共享内存中建立局部直方图，统计完成后再合并到 Global Memory，减少全局原子操作竞争。

3. `histogram03`：引入 Warp Aggregation，使用 `__match_any_sync()` 匹配 Warp 内相同数值的线程，通过 `__popc()` 统计匹配数量，仅由 Leader 执行 Atomic，减少相同 Bin 的原子操作次数。但原有连续分块的数据分配方式导致访存效率较低，整体性能不理想。

4. `histogram04`：将线程数据分配方式改为 Grid-Stride，使同一 Warp 内的线程每轮访问连续的 Global Memory 地址，改善合并访存，同时保留 Warp Aggregation，减少相同 Bin 的 Atomic 竞争。

#### 实验结论

- Shared Memory Histogram 相比直接使用 Global Memory Atomic 有明显性能提升。
- Warp Aggregation 并不一定带来性能提升，其效果与数据分布、访存模式有关。
- `histogram03` 虽然减少了 Atomic 操作次数，但访存效率较低，整体性能反而下降。
- `histogram04` 结合 Grid-Stride 和 Warp Aggregation，同时改善访存效率和原子操作竞争，取得了当前最好的测试结果。
- 高度集中分布下，同一个 Warp 内有大量相同数值，可以将最多 32 个线程的 Atomic 操作合并为一次，因此 `histogram04` 在高度集中分布下表现尤其突出。

### 9. Sort（排序）

输入为长度 N 的整数数组，使用双调排序（Bitonic Sort）和基数排序（Radix Sort）实现 GPU 并行升序排序。

测试配置：
- N = 256 / 65,536
- Block Size = 256（手写 Kernel）
- Bitonic Sort：单 Block 排序 / 多 Block 排序
- Radix Sort：1-bit / 4-bit

#### 性能测试（Benchmark）

| 版本 | 核心实现策略 | Grid / Block | 输入规模 | 平均耗时 |
| :--- | :--- | :--- | :--- | :--- |
| `sort01` | Single Block Bitonic Sort + Global Memory | `<<<1, 256>>>` | 256 | 0.0238963 ms |
| `sort02` | Multi-Block Bitonic Sort + Shared Memory Local Sort + Global Merge + Local Merge | `<<<256, 256>>>` | 65,536 | 0.946318 ms |
| `radix01` | 1-bit Radix Sort + Thrust Stable Partition | Thrust 自动配置 | 65,536 | 8.71405 ms |
| `radix02` | 4-bit Radix Sort + Shared Memory Histogram + Blelloch Exclusive Scan + Stable Scatter | 多 Kernel | 65,536 | 0.455951 ms |

### 10. Matrix Transpose（矩阵转置）

输入为一个 `ROWS × COLS` 的二维矩阵，使用 CUDA 实现矩阵转置。


测试配置：
- ROWS = 4096
- COLS = 4096
- Data Type = float
- Grid Size = 128 × 128
- Block Size = 32 × 32
- 每个 Block 包含 1024 个线程
- 每个线程处理一个元素
- Benchmark Warmup Iterations = 5
- Benchmark Test Iterations = 50

#### 性能测试（Benchmark）

| 版本 | 核心实现策略 | Grid / Block | 输入规模 | 平均耗时 | 有效带宽 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `transpose01` | Naive Transpose + Global Memory | `<<<128×128, 32×32>>>` | 4096 × 4096 | 3.9791 ms | 33.7307 GB/s |
| `transpose02` | Shared Memory Tiled Transpose | `<<<128×128, 32×32>>>` | 4096 × 4096 | 2.67837 ms | 50.1116 GB/s |
| `transpose03` | Shared Memory Tiled Transpose + Padding（消除 Bank Conflict） | `<<<128×128, 32×32>>>` | 4096 × 4096 | 1.34859 ms | 99.5248 GB/s |

#### 核心优化策略

**transpose01：Naive Transpose**
- 采用二维 Grid 和二维 Block。
- 每个线程处理一个矩阵元素。
- Global Memory 读取为合并访存。
- Global Memory 写入存在非合并访存。

**transpose02：Shared Memory Tiled Transpose**
- 使用 Shared Memory 暂存矩阵分块。
- 读取阶段实现 Global Memory 合并访存。
- 通过 Shared Memory 内部交换行列，实现转置。
- 改善 Global Memory 写入效率。

**transpose03：Shared Memory + Padding**
- 在 Shared Memory 中使用 `float tile[32][33]`。
- 每行额外增加一个元素的存储空间。
- 改变 Shared Memory 的 Bank 映射关系。
- 消除转置读取过程中的 Bank Conflict。

### 11. GEMV（矩阵向量乘法）

计算：

\[
y=Ax
\]

其中：
- A：输入矩阵。
- x：输入向量。
- y：输出向量。

测试配置：
- M = 4096
- K = 4096
- Matrix Size = 4096 × 4096
- Data Type = float
- Grid Size = 512
- Block Size = 256
- 每个 Block 包含 8 个 Warp。
- 每个 Warp 负责矩阵的一行。
- 每个线程处理 128 个元素。
- Benchmark Warmup Iterations = 5
- Benchmark Test Iterations = 50

#### 性能测试（Benchmark）

| 版本 | 核心实现策略 | Grid / Block | 输入规模 | 平均耗时 | 有效带宽 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `GEMV00` | cuBLAS `cublasSgemv` | Library | 4096 × 4096 | 0.378737 ms | 177.28 GB/s |
| `GEMV01` | Warp-per-row + 非合并访存 + Warp Shuffle | `<<<512, 256>>>` | 4096 × 4096 | 3.66212 ms | 18.3341 GB/s |
| `x_GEMV01` | Warp-per-row + 合并访存 + Warp Shuffle | `<<<512, 256>>>` | 4096 × 4096 | 0.381088 ms | 176.184 GB/s |

#### 核心优化策略

**GEMV00：cuBLAS**

- 使用 NVIDIA cuBLAS 库函数 `cublasSgemv`。
- 作为性能参考基准。
- 注意 cuBLAS 默认采用列优先矩阵布局，通过 `CUBLAS_OP_T` 适配行优先输入。

**GEMV01：非合并访存**

- 一个 Warp 负责矩阵的一行。
- 一个 Block 负责8行。
- 每个线程负责128个元素。
- 使用 `__shfl_down_sync` 实现 Warp 内归约。
- 相邻 Lane 访问的矩阵地址相距512 Bytes，导致 Global Memory 非合并访存。

**x_GEMV01：合并访存**

- 保持原有 Grid、Block 和 Warp 分工不变。
- 改变每个线程负责的元素位置。
- 使用：

```cpp
int col = lane_id + i * 32;
```

- 相邻 Lane 每次访问连续的32个 float。
- 实现 Global Memory 合并访存。
- 使用 Warp Shuffle 完成归约。

#### 性能分析

以 GEMV01 为基准：

- x_GEMV01 加速约 9.61 倍。
- 有效带宽从 18.3341 GB/s 提升至 176.184 GB/s。

与 cuBLAS 对比：

- x_GEMV01 耗时仅比 cuBLAS 高约 0.62%。
- 手写 Kernel 达到 cuBLAS 约 99.38% 的执行性能。


### 12. GEMM（通用矩阵乘法）

计算矩阵乘法 C = A × B，依次实现朴素矩阵乘法、共享内存分块、寄存器分块、Bank Conflict 优化以及向量化访存，并与 cuBLAS 进行性能对比。

测试配置：
- Matrix A = 4096 × 4096
- Matrix B = 4096 × 4096
- Matrix C = 4096 × 4096
- Data Type = FP32
- FLOPs = 2 × M × N × K
- Warmup Iterations = 5
- Benchmark Iterations = 50

#### 性能测试（Benchmark）

| 版本 | 核心实现策略 | Grid Size | Block Size | Thread Tile | 平均耗时 | 计算性能 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `GEMM00` | cuBLAS（性能基准） | Library | Library | Library | 76.4906 ms | 1.79681 TFLOPS |
| `GEMM01` | Naive GEMM | — | — | 1 × 1 | 582.060 ms | 0.236125 TFLOPS |
| `GEMM02` | Shared Memory Tiling（Tile = 16） | 256 × 256 | 16 × 16 | 1 × 1 | 354.802 ms | 0.387368 TFLOPS |
| `GEMM02` | Shared Memory Tiling（Tile = 32） | 128 × 128 | 32 × 32 | 1 × 1 | 345.756 ms | 0.397503 TFLOPS |
| `GEMM03` | Shared Memory + 1×2 Register Tiling | 128 × 256 | 16 × 16 | 1 × 2 | 285.001 ms | 0.482240 TFLOPS |
| `GEMM04` | Shared Memory + 1×4 Register Tiling | 64 × 256 | 16 × 16 | 1 × 4 | 297.203 ms | 0.462442 TFLOPS |
| `GEMM05` | Shared Memory + 2×2 Register Tiling | 128 × 128 | 16 × 16 | 2 × 2 | 187.005 ms | 0.734947 TFLOPS |
| `GEMM06` | Shared Memory + 4×4 Register Tiling | 64 × 64 | 16 × 16 | 4 × 4 | 107.897 ms | 1.27379 TFLOPS |
| `GEMM07` | 4×4 Register Tiling + Padding + Shared Memory Layout | 64 × 64 | 16 × 16 | 4 × 4 | 92.9208 ms | 1.47910 TFLOPS |
| `GEMM08` | GEMM07 + float4 Vectorized Load/Store（B/C） | 64 × 64 | 16 × 16 | 4 × 4 | 84.3818 ms | 1.62878 TFLOPS |

#### 当前优化结果

- GEMM08 相比 GEMM01，性能提升约 6.90 倍。
- GEMM08 达到当前 cuBLAS 基准性能的 90.65%。
- GEMM07 通过 Padding 和共享内存布局调整，消除标量访存模式下的 Bank Conflict。
- GEMM08 使用 float4 向量化加载矩阵 B、写回矩阵 C，保留 GEMM07 的共享内存布局。
- 当前采用全 1 矩阵进行初步正确性验证，尚未完成任意输入及边界条件的全面验证。

#### 后续优化方向（Future Optimizations）

CUDA Core 优化：
- Double Buffering（双缓冲）
- Register Prefetching（寄存器预取）
- Block Swizzling（Block 索引重排）
- Split-K（K 维度拆分）
- Vectorized Load A（A 矩阵向量化加载）
- Loop Unrolling（循环展开）
- Kernel Specialization（核函数特化）
- Tile Size Tuning（分块尺寸调优）
- Software Pipelining（软件流水线）
- Kernel Fusion（核函数融合）

高级架构优化：
- Tensor Core（张量核心）
- WMMA（Warp 矩阵乘加）
- MMA（矩阵乘加指令）
- Async Copy（异步拷贝）
- Multi-stage Pipeline（多阶段流水线）
- Shared Memory Swizzling（共享内存地址重排）
- Persistent Kernel（持久化 Kernel）
- Stream-K（K 维度任务调度）



# 13. 1D Convolution

## 测试配置

- Input Size: 10,000,000
- Kernel Size: 31
- Output Size: 9,999,970
- Block Size: 256
- GPU: 本机测试环境

##  已完成优化

| Version | Optimization | Average Time |
|---|---|---:|
| 01 | Naive Convolution | 2.39762 ms |
| 02 | Shared Memory + Halo | 2.53620 ms |
| 03 | Constant Memory | 1.36835 ms |
| 04 | Register Tiling (2 Outputs/Thread) | 1.33258 ms |
| 05A | Register + Warp Shuffle | 2.72341 ms |
| 06 | Shared Memory + Warp Shuffle | 2.30533 ms |
| 07 | Float2 Vectorized Load + Register Tiling | 0.769242 ms |
| 08 | Float4 Vectorized Load + Register Tiling | 0.585956 ms |

# 14. 2D Convolution


### 可分离条件

卷积核矩阵的 Rank = 1，即可以分解为两个向量的外积

### 使用方法

将一次二维卷积分解为两次一维卷积：

1. Horizontal Convolution：横向卷积。
2. Vertical Convolution：纵向卷积。

两次计算结果与原二维卷积数学等价。
中间结果通过 Global Memory 传递。

## Benchmark

| 版本 | 优化方式 | Average Time |
|---|---|---:|
| 01 | Direct Convolution | 2.60817 ms |
| 02 | Shared + Constant Memory | 2.58875 ms |
| 03 | Separable Convolution | 2.06356 ms |

# 15. Self-Attention

### 实现内容

- **Attention01：** cuBLAS 计算 QKᵀ 和 PV，自定义 CUDA Kernel 实现 Softmax。
- **Attention02：** 使用 Online Softmax，在线维护最大值和指数和。

### Benchmark

测试规模：Q（1024×64）、K（1024×64）、V（1024×64），FP32。

| 指标 | Attention01 | Attention02 |
|---|---:|---:|
| QKᵀ | 0.088965 ms | 0.088920 ms |
| Softmax | 0.117023 ms | 0.108602 ms |
| PV | 0.109233 ms | 0.108943 ms |
| **Total** | **0.316517 ms** | **0.299932 ms** |

- Softmax 耗时降低约 7.20%。
- 整体 Attention 耗时降低约 5.24%。

### FlashAttention
把大矩阵切成小块做分块矩阵乘法。针对每一行的小块，从左到右往后扫，扫一块、算一块、更新一次最大值和累计值。
因为扫描途中看到的局部 max 不一定是整行的最终 max，所以每次发现更大的 max，就顺手把之前攒下来的旧结果统一缩小修正，永远不用回头重读旧块。
