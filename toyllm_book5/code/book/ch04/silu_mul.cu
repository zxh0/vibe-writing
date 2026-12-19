// 第四章：第一批CUDA kernel。
//
// silu：每个线程算一个元素，out[i] = x[i] / (1 + exp(-x[i]))，只支持fp32。
// whoami：不做计算，只把每个线程的编号记下来，看清楚谁算哪一个。
// silu_mul：SwiGLU的后半段，silu(gate) * up，一个kernel做完原来两个kernel
//          的事；支持fp32、fp16、bf16，中间一律用fp32算。twice为true时，
//          像PyTorch那样先把silu的结果舍入成T再乘，结果和PyTorch逐位相同。

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

// ---- silu ---------------------------------------------------------------

__global__ void silu_kernel(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // 我是第几个线程
    if (i < n) {                                     // 多出来的线程什么也不做
        float v = x[i];
        out[i] = v / (1.0f + expf(-v));
    }
}

torch::Tensor silu(torch::Tensor x, int64_t threads) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x要在GPU上，且连续");
    TORCH_CHECK(x.scalar_type() == torch::kFloat, "silu只支持fp32");
    auto out = torch::empty_like(x);
    int n = x.numel();
    int blocks = (n + threads - 1) / threads;        // 向上取整
    auto stream = at::cuda::getCurrentCUDAStream();
    silu_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}

// ---- whoami -------------------------------------------------------------

__global__ void whoami_kernel(int* block, int* thread, int* index,
                              int* active, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    block[i] = blockIdx.x;
    thread[i] = threadIdx.x;
    index[i] = i;
    active[i] = i < n;
}

std::vector<torch::Tensor> whoami(int64_t n, int64_t threads) {
    int blocks = (n + threads - 1) / threads;
    auto opts = torch::dtype(torch::kInt).device(torch::kCUDA);
    std::vector<torch::Tensor> t;
    for (int k = 0; k < 4; k++) {
        t.push_back(torch::empty({blocks * threads}, opts));
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    whoami_kernel<<<blocks, threads, 0, stream>>>(
        t[0].data_ptr<int>(), t[1].data_ptr<int>(), t[2].data_ptr<int>(),
        t[3].data_ptr<int>(), n);
    return t;
}

// ---- silu_mul -----------------------------------------------------------

// 三种精度和fp32之间的转换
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

template <typename T>
__global__ void silu_mul_kernel(const T* gate, const T* up, T* out, int n,
                                bool twice) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = to_f(gate[i]);
        float s = g / (1.0f + expf(-g));
        if (twice) s = to_f(from_f<T>(s));         // 多舍入一次
        out[i] = from_f<T>(s * to_f(up[i]));
    }
}

template <typename T>
void launch(torch::Tensor gate, torch::Tensor up, torch::Tensor out,
            int threads, bool twice) {
    int n = gate.numel();
    int blocks = (n + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    silu_mul_kernel<T><<<blocks, threads, 0, stream>>>(
        static_cast<const T*>(gate.data_ptr()),
        static_cast<const T*>(up.data_ptr()),
        static_cast<T*>(out.data_ptr()), n, twice);
}

torch::Tensor silu_mul(torch::Tensor gate, torch::Tensor up, int64_t threads,
                       bool twice) {
    TORCH_CHECK(gate.is_cuda() && gate.is_contiguous() && up.is_contiguous(),
                "gate和up要在GPU上，且连续");
    TORCH_CHECK(gate.sizes() == up.sizes() &&
                gate.scalar_type() == up.scalar_type(),
                "gate和up的形状、精度要一样");
    auto out = torch::empty_like(gate);
    switch (gate.scalar_type()) {
        case torch::kFloat:
            launch<float>(gate, up, out, threads, twice); break;
        case torch::kHalf:
            launch<__half>(gate, up, out, threads, twice); break;
        case torch::kBFloat16:
            launch<__nv_bfloat16>(gate, up, out, threads, twice); break;
        default: TORCH_CHECK(false, "不支持的精度");
    }
    return out;
}
