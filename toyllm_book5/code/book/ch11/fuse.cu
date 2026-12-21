// 第十一章：把相邻的两步合进一个kernel。
//
//   add_rms_norm_kernel   残差加法和紧跟着的RMSNorm：x += d，再对新的x做
//                         RMSNorm。x读一遍、写一遍，省掉一次读写和一个kernel。
//                         舍入和求和顺序与“先add、再第6章的block写法”一样，
//                         结果逐位相同。
//   silu_mul_cat_kernel   gate和up两个线性层合成一个以后，输出是(T, 2F)，
//                         前F列是gate、后F列是up，直接从里面取。

// 一个block算一行，blockDim.x要是2的幂。x原地更新。
template <typename T>
__global__ void add_rms_norm_kernel(T* x, const T* d, const T* w, T* out,
                                    int D, float eps) {
    extern __shared__ float partial[];
    T* xr = x + (int64_t)blockIdx.x * D;
    const T* dr = d + (int64_t)blockIdx.x * D;
    T* o = out + (int64_t)blockIdx.x * D;
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        T v = from_f<T>(to_f(xr[i]) + to_f(dr[i]));   // 残差：舍入成T
        xr[i] = v;
        float f = to_f(v);
        sum += f * f;
    }
    partial[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    float r = rsqrtf(partial[0] * (1.0f / D) + eps);
    // 这几个数是这个线程自己刚写的，不用再同步
    for (int i = tid; i < D; i += blockDim.x) o[i] = normalize(xr[i], w[i], r);
}

template <typename T>
__global__ void silu_mul_cat_kernel(const T* gu, T* out, int64_t n, int F,
                                    bool twice) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int64_t r = i / F, c = i % F;
    float g = to_f(gu[r * 2 * F + c]);
    float s = g / (1.0f + expf(-g));
    if (twice) s = to_f(from_f<T>(s));
    out[i] = from_f<T>(s * to_f(gu[r * 2 * F + F + c]));
}

// ---- 从Python调用 --------------------------------------------------------

// x (T, D)原地加上d，返回RMSNorm(x)
torch::Tensor add_rms_norm(torch::Tensor x, torch::Tensor d, torch::Tensor w,
                           double eps, int64_t threads) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
                d.is_contiguous() && d.sizes() == x.sizes() &&
                w.size(0) == x.size(1) &&
                d.scalar_type() == x.scalar_type() &&
                w.scalar_type() == x.scalar_type(),
                "x、d要是GPU上连续的(T, D)，w是同样精度的(D,)");
    TORCH_CHECK((threads & (threads - 1)) == 0, "线程数要是2的幂");
    auto out = torch::empty_like(x);
    int rows = x.size(0), D = x.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();
    size_t sm = threads * sizeof(float);
    switch (x.scalar_type()) {
#define CASE(TT, ST)                                                        \
        case ST:                                                            \
            add_rms_norm_kernel<TT><<<rows, threads, sm, stream>>>(         \
                static_cast<TT*>(x.data_ptr()),                             \
                static_cast<const TT*>(d.data_ptr()),                       \
                static_cast<const TT*>(w.data_ptr()),                       \
                static_cast<TT*>(out.data_ptr()), D, eps);                  \
            break;
        CASE(float, torch::kFloat)
        CASE(__half, torch::kHalf)
        CASE(__nv_bfloat16, torch::kBFloat16)
#undef CASE
        default: TORCH_CHECK(false, "不支持的精度");
    }
    return out;
}

// gu (T, 2F) -> (T, F)
torch::Tensor silu_mul_cat(torch::Tensor gu, int64_t threads, bool twice) {
    TORCH_CHECK(gu.is_cuda() && gu.dim() == 2 && gu.is_contiguous() &&
                gu.size(1) % 2 == 0, "gu要是GPU上连续的(T, 2F)");
    int F = gu.size(1) / 2;
    auto out = torch::empty({gu.size(0), F}, gu.options());
    int64_t n = out.numel();
    int blocks = (n + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    switch (gu.scalar_type()) {
#define CASE(TT, ST)                                                        \
        case ST:                                                            \
            silu_mul_cat_kernel<TT><<<blocks, threads, 0, stream>>>(        \
                static_cast<const TT*>(gu.data_ptr()),                      \
                static_cast<TT*>(out.data_ptr()), n, F, twice);             \
            break;
        CASE(float, torch::kFloat)
        CASE(__half, torch::kHalf)
        CASE(__nv_bfloat16, torch::kBFloat16)
#undef CASE
        default: TORCH_CHECK(false, "不支持的精度");
    }
    return out;
}
