// 第六章：RMSNorm，第一个要多个线程合作的kernel。
//
// 每一行D = 576个数：先求平方和，再算r = 1 / sqrt(平方和 / D + eps)，
// 最后每个数乘r、再乘权重。后一半是逐元素的，难的是前一半：576个数
// 加成一个数，叫归约（Reduction）。三种分工：
//   rms_norm_serial_kernel  一个线程算一整行，自己从头加到尾
//   rms_norm_block_kernel   一个block算一行，在共享内存里两两相加
//   rms_norm_warp_kernel    一个warp算一行，用warp shuffle交换部分和
// 求和的顺序不同，结果的最后一位就可能不同，三种都没法和PyTorch逐位相同。

// 和transformers一样：x * r舍入成T，再乘权重，再舍入一次
template <typename T>
__device__ T normalize(T x, T w, float r) {
    return from_f<T>(to_f(w) * round_to<T>(to_f(x) * r));
}

// 一个线程算一整行
template <typename T>
__global__ void rms_norm_serial_kernel(const T* x, const T* w, T* out,
                                       int rows, int D, float eps) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const T* xr = x + (int64_t)row * D;
    T* o = out + (int64_t)row * D;
    float sum = 0.0f;
    for (int i = 0; i < D; i++) {
        float v = to_f(xr[i]);
        sum += v * v;
    }
    float r = rsqrtf(sum * (1.0f / D) + eps);
    for (int i = 0; i < D; i++) o[i] = normalize(xr[i], w[i], r);
}

// 一个block算一行。blockDim.x要是2的幂。
template <typename T>
__global__ void rms_norm_block_kernel(const T* x, const T* w, T* out, int D,
                                      float eps) {
    extern __shared__ float partial[];            // 每个线程一格
    const T* xr = x + (int64_t)blockIdx.x * D;
    T* o = out + (int64_t)blockIdx.x * D;
    int tid = threadIdx.x;

    float sum = 0.0f;                             // 一、各自加一部分
    for (int i = tid; i < D; i += blockDim.x) {
        float v = to_f(xr[i]);
        sum += v * v;
    }
    partial[tid] = sum;
    __syncthreads();

    // 二、两两相加：每一轮，前一半的线程把后一半的部分和加过来
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }

    float r = rsqrtf(partial[0] * (1.0f / D) + eps);   // 三、人人都读总和
    for (int i = tid; i < D; i += blockDim.x) o[i] = normalize(xr[i], w[i], r);
}

// 一个warp里32个线程的值加起来，加完以后每个线程手里都是总和
__device__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset /= 2)
        v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
}

// 一个warp算一行，一个block里有blockDim.x / 32行
template <typename T>
__global__ void rms_norm_warp_kernel(const T* x, const T* w, T* out,
                                     int rows, int D, float eps) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;                  // 我是这个warp里的第几个
    if (row >= rows) return;                      // 整个warp一起退出
    const T* xr = x + (int64_t)row * D;
    T* o = out + (int64_t)row * D;
    float sum = 0.0f;
    for (int i = lane; i < D; i += 32) {
        float v = to_f(xr[i]);
        sum += v * v;
    }
    sum = warp_sum(sum);
    float r = rsqrtf(sum * (1.0f / D) + eps);
    for (int i = lane; i < D; i += 32) o[i] = normalize(xr[i], w[i], r);
}

// ---- 从Python调用 --------------------------------------------------------

// kind：0一个线程一行，1一个block一行，2一个warp一行
template <typename T>
void launch_rms(torch::Tensor x, torch::Tensor w, torch::Tensor out,
                float eps, int kind, int threads) {
    int rows = x.size(0), D = x.size(1);
    auto xp = static_cast<const T*>(x.data_ptr());
    auto wp = static_cast<const T*>(w.data_ptr());
    auto op = static_cast<T*>(out.data_ptr());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (kind == 0) {
        int blocks = (rows + threads - 1) / threads;
        rms_norm_serial_kernel<T><<<blocks, threads, 0, stream>>>(
            xp, wp, op, rows, D, eps);
    } else if (kind == 1) {
        rms_norm_block_kernel<T><<<rows, threads, threads * sizeof(float),
                                   stream>>>(xp, wp, op, D, eps);
    } else {
        int blocks = (rows * 32 + threads - 1) / threads;
        rms_norm_warp_kernel<T><<<blocks, threads, 0, stream>>>(
            xp, wp, op, rows, D, eps);
    }
}

torch::Tensor rms_norm(torch::Tensor x, torch::Tensor w, double eps,
                       int64_t kind, int64_t threads) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.is_contiguous() &&
                w.is_contiguous() && w.size(0) == x.size(1) &&
                w.scalar_type() == x.scalar_type(),
                "x要是GPU上连续的(T, D)，w是同样精度的(D,)");
    TORCH_CHECK(kind != 1 || (threads & (threads - 1)) == 0,
                "一个block一行时，线程数要是2的幂");
    auto out = torch::empty_like(x);
    switch (x.scalar_type()) {
        case torch::kFloat:
            launch_rms<float>(x, w, out, eps, kind, threads); break;
        case torch::kHalf:
            launch_rms<__half>(x, w, out, eps, kind, threads); break;
        case torch::kBFloat16:
            launch_rms<__nv_bfloat16>(x, w, out, eps, kind, threads); break;
        default: TORCH_CHECK(false, "不支持的精度");
    }
    return out;
}
