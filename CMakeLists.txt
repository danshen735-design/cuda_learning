cmake_minimum_required(VERSION 3.18)

# 1. 声明项目名称与支持的语言（同时开启 CXX 和 CUDA）
project(cuda_operators LANGUAGES CXX CUDA)

# 2. 统一设置 C++17 和 CUDA 17 标准（支持 10'000'000 数字分隔符等特性）
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# 3. 设置 CUDA 编译架构（GTX 1650，Compute Capability 7.5）
set(CMAKE_CUDA_ARCHITECTURES 75)

# 4. 默认开启 Release 高性能编译优化（避免 Debug 模式拖慢测速）
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# 5. 设置全局头文件搜索目录（以后所有 .cu 文件直接写 #include "cuda_utils.cuh" 即可）
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# 6. 编译目标（以后每新增一个算子，照抄这一行即可）
add_executable(saxpy01      src/00_saxpy/saxpy01.cu)
add_executable(saxpy02      src/00_saxpy/saxpy02.cu)

add_executable(vector_sum01 src/01_reduction/vector_sum01.cu)
add_executable(vector_sum02 src/01_reduction/vector_sum02.cu)
add_executable(vector_sum03 src/01_reduction/vector_sum03.cu)
add_executable(vector_sum04 src/01_reduction/vector_sum04.cu)
add_executable(vector_sum05 src/01_reduction/vector_sum05.cu)
add_executable(dot01        src/01_reduction/dot01.cu)
add_executable(dot02        src/01_reduction/dot02.cu)

add_executable(scan01       src/02_scan/scan01.cu)
add_executable(scan02       src/02_scan/scan02.cu)
add_executable(scan03       src/02_scan/scan03.cu)
add_executable(scan04       src/02_scan/scan04.cu)
add_executable(scan05       src/02_scan/scan05.cu)

add_executable(unstable01   src/03_compaction/unstable01.cu)
add_executable(unstable02   src/03_compaction/unstable02.cu)
add_executable(stable01     src/03_compaction/stable01.cu)
add_executable(stable02     src/03_compaction/stable02.cu)

add_executable(stable_partition01     src/04_partition/stable_partition01.cu)

add_executable(histogram01    src/05_histogram/histogram01.cu)
add_executable(histogram02    src/05_histogram/histogram02.cu)
add_executable(histogram03    src/05_histogram/histogram03.cu)
add_executable(histogram04    src/05_histogram/histogram04.cu)

add_executable(sort01    src/06_sort/sort01.cu)
add_executable(sort02    src/06_sort/sort02.cu)
add_executable(radix01    src/06_sort/radix01.cu)
target_compile_options(radix01 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
add_executable(radix02    src/06_sort/radix02.cu)

add_executable(tranpose01    src/07_tranpose/tranpose01.cu)
add_executable(tranpose02    src/07_tranpose/tranpose02.cu)
add_executable(tranpose03    src/07_tranpose/tranpose03.cu)

add_executable(GEMV00    src/08_GEMV/GEMV00.cu)
find_package(CUDAToolkit REQUIRED)
target_link_libraries(GEMV00 PRIVATE CUDA::cublas)
add_executable(GEMV01    src/08_GEMV/GEMV01.cu)

add_executable(GEMM00    src/09_GEMM/GEMM00.cu)
target_link_libraries(GEMM00 PRIVATE CUDA::cublas)
add_executable(GEMM01    src/09_GEMM/GEMM01.cu)
add_executable(GEMM02    src/09_GEMM/GEMM02.cu)
add_executable(GEMM03    src/09_GEMM/GEMM03.cu)
add_executable(GEMM04    src/09_GEMM/GEMM04.cu)
add_executable(GEMM05    src/09_GEMM/GEMM05.cu)
add_executable(GEMM06    src/09_GEMM/GEMM06.cu)
add_executable(GEMM07    src/09_GEMM/GEMM07.cu)
add_executable(GEMM08    src/09_GEMM/GEMM08.cu)


add_executable(1D01 "src/10_1D convolution/1Dconvolution01.cu")
add_executable(1D02 "src/10_1D convolution/1Dconvolution02.cu")
add_executable(1D03 "src/10_1D convolution/1Dconvolution03.cu")
add_executable(1D04 "src/10_1D convolution/1Dconvolution04.cu")
add_executable(1D05 "src/10_1D convolution/1Dconvolution05.cu")
add_executable(1D06 "src/10_1D convolution/1Dconvolution06.cu")
add_executable(1D07 "src/10_1D convolution/1Dconvolution07.cu")
add_executable(1D08 "src/10_1D convolution/1Dconvolution08.cu")

add_executable(2D01 "src/11_2D_convolution/2Dconvolution01.cu")
add_executable(2D02 "src/11_2D_convolution/2Dconvolution02.cu")
add_executable(2D03 "src/11_2D_convolution/2Dconvolution03.cu")

add_executable(self_attention01 src/12_self_attention/self_attention01.cu)
target_link_libraries(self_attention01  PRIVATE CUDA::cublas)
add_executable(self_attention02 src/12_self_attention/self_attention02.cu)
target_link_libraries(self_attention02  PRIVATE CUDA::cublas)




















































