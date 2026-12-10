cat << 'EOF' > README.md
# CUDA Parallel Algorithms Learning

基于 C++20、CMake 与 CUDA 手写实现的高性能 GPU 并行算子学习仓库，重点关注访存合并、共享内存（Shared Memory）、Warp Shuffle、原子操作与实测有效带宽优化。

## 📁 项目结构

- `CMakeLists.txt`：CMake 构建配置（自动匹配本机 GPU 算力，默认 Release 优化）
- `include/cuda_utils.cuh`：RAII 显存封装 (`DeviceBuffer<T>`) 与 `cudaEvent` 精准计时工具
- `src/00_saxpy/saxpy01.cu`：SAXPY 基础网格跨步实现
- `src/00_saxpy/saxpy02.cu`：SAXPY `float4` 向量化访存优化
- `src/01_reduction/vector_sum01.cu`：单 Block 共享内存树状归约
- `src/01_reduction/vector_sum02.cu`：多 Block 网格跨步 + 共享内存归约 + `atomicAdd` 汇总
- `src/01_reduction/vector_sum03.cu`：两阶段多 Kernel 接力归约（无锁、确定性计算顺序）
- `src/01_reduction/vector_sum04.cu`：`float4` 向量化访存 + 共享内存归约 + `atomicAdd`
- `src/01_reduction/vector_sum05.cu`：`float4` 向量化访存 + 两级 Warp Shuffle (`__shfl_down_sync`) + 共享内存汇总
- `src/01_reduction/dot01.cu`： `float4` 向量化访存 + 共享内存归约 + `atomicAdd`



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
EOF