cat << 'EOF' > README.md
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


EOF