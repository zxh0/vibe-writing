// 第七章：softmax，注意力里的那一步。
//
// 输入是注意力分数(H, T, L)，看成H * T行、每行L个数。每一行先乘上scale，
// 再做softmax：p_i = exp(x_i - m) / Σ exp(x_j - m)，m是这一行的最大值。
// T > 1时（prefill）带因果掩码：第i个查询只看得见前L - T + i + 1个键，
// 后面的概率是0。中间一律用fp32算，输出和输入的精度一样。
//
// 一个block算一行。三种算法：
//   kind 0  三遍：先求最大值，再求指数和，最后写出概率，一行读三遍
//   kind 1  三遍，但不减最大值：数值不稳定，只为了演示它怎样出错
//   kind 2  在线softmax：一遍同时求出最大值和指数和，再一遍写出，读两遍

// 一个warp里32个值的最大值，结果每个线程都有（warp_sum在rmsnorm.cu里）
__device__ float warp_max(float v) {
    for (int offset = 16; offset > 0; offset /= 2)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    return v;
}

// 一个block里所有线程的值合成一个，结果每个线程都有。先在各自的warp里合，
// 每个warp的第0个线程把结果写进共享内存；然后每个warp都把这些结果再合一遍。
// blockDim.x要是32的倍数。
__device__ float block_max(float v) {
    __shared__ float buf[32];
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    v = warp_max(v);
    if (lane == 0) buf[wid] = v;
    __syncthreads();
    v = warp_max(lane < blockDim.x / 32 ? buf[lane] : -INFINITY);
    __syncthreads();                              // buf下一次还要用
    return v;
}

__device__ float block_sum(float v) {
    __shared__ float buf[32];
    int lane = threadIdx.x % 32, wid = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) buf[wid] = v;
    __syncthreads();
    v = warp_sum(lane < blockDim.x / 32 ? buf[lane] : 0.0f);
    __syncthreads();
    return v;
}

template <typename T>
__global__ void softmax_kernel(const T* x, T* out, int T_, int L,
                               float scale, int kind) {
    const T* xr = x + (int64_t)blockIdx.x * L;
    T* o = out + (int64_t)blockIdx.x * L;
    int i = blockIdx.x % T_;                      // 这一行是第几个查询
    int n = L - T_ + i + 1;                       // 看得见的键有几个
    int tid = threadIdx.x;

    float m = -INFINITY, s = 0.0f;
    if (kind == 2) {
        // 在线softmax：最大值变大时，把已经加起来的和按比例缩小
        for (int j = tid; j < n; j += blockDim.x) {
            float v = to_f(xr[j]) * scale;
            if (v > m) {
                s *= expf(m - v);
                m = v;
            }
            s += expf(v - m);
        }
        float M = block_max(m);
        s = block_sum(s == 0.0f ? 0.0f : s * expf(m - M));
        m = M;
    } else {
        if (kind == 0) {                          // 第一遍：最大值
            for (int j = tid; j < n; j += blockDim.x)
                m = fmaxf(m, to_f(xr[j]) * scale);
            m = block_max(m);
        } else {
            m = 0.0f;                             // 不减最大值
        }
        for (int j = tid; j < n; j += blockDim.x)   // 第二遍：指数和
            s += expf(to_f(xr[j]) * scale - m);
        s = block_sum(s);
    }

    for (int j = tid; j < L; j += blockDim.x)       // 最后一遍：写出概率
        o[j] = from_f<T>(j < n ? expf(to_f(xr[j]) * scale - m) / s : 0.0f);
}

// ---- 从Python调用 --------------------------------------------------------

template <typename T>
void launch_softmax(torch::Tensor x, torch::Tensor out, float scale, int kind,
                    int threads) {
    int T_ = x.size(1), L = x.size(2);
    softmax_kernel<T><<<x.size(0) * T_, threads, 0,
                        at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const T*>(x.data_ptr()), static_cast<T*>(out.data_ptr()),
        T_, L, scale, kind);
}

torch::Tensor softmax(torch::Tensor x, double scale, int64_t kind,
                      int64_t threads) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.is_contiguous(),
                "x要是GPU上连续的(H, T, L)");
    TORCH_CHECK(threads % 32 == 0 && threads <= 1024,
                "线程数要是32的倍数，不超过1024");
    auto out = torch::empty_like(x);
    switch (x.scalar_type()) {
        case torch::kFloat:
            launch_softmax<float>(x, out, scale, kind, threads); break;
        case torch::kHalf:
            launch_softmax<__half>(x, out, scale, kind, threads); break;
        case torch::kBFloat16:
            launch_softmax<__nv_bfloat16>(x, out, scale, kind, threads);
            break;
        default: TORCH_CHECK(false, "不支持的精度");
    }
    return out;
}
