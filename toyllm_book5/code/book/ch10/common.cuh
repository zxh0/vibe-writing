// 各个.cu文件共用的头文件，以及三种精度和fp32之间的转换。
// kernels.py把它和各个.cu文件拼在一起，一次编译。

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ float to_f(float x) { return x; }
__device__ float to_f(__half x) { return __half2float(x); }
__device__ float to_f(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T> __device__ T from_f(float x);
template <> __device__ float from_f<float>(float x) { return x; }
template <> __device__ __half from_f<__half>(float x) {
    return __float2half(x);
}
template <> __device__ __nv_bfloat16 from_f<__nv_bfloat16>(float x) {
    return __float2bfloat16(x);
}

// 舍入成T再转回fp32
template <typename T> __device__ float round_to(float x) {
    return to_f(from_f<T>(x));
}
