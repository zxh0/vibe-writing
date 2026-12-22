// 第八章：矩阵乘向量（GEMV），decode时所有的线性层。
//
// y = W x：W是(rows, cols)，按行存放，每一行cols个数在内存里连续；x有cols
// 个数，y有rows个数。y的第r个数是W的第r行和x的内积。中间一律用fp32累加。
// 三种分工：
//   gemv_thread_kernel  一个线程算一个输出，自己把一整行加完
//   gemv_warp_kernel    一个warp算一个输出，32个线程读一行里相邻的数，
//                       最后用warp shuffle加起来（warp_sum在rmsnorm.cu里）
//   gemv_vec_kernel     同上，但每个线程一次读16字节（128位）：
//                       fp32是4个数，fp16是8个数

template <typename T>
__global__ void gemv_thread_kernel(const T* W, const T* x, T* y, int rows,
                                   int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const T* w = W + (int64_t)r * cols;
    float sum = 0.0f;
    for (int i = 0; i < cols; i++) sum += to_f(w[i]) * to_f(x[i]);
    y[r] = from_f<T>(sum);
}

// 一个block里有blockDim.x / 32个warp，算blockDim.x / 32个输出
template <typename T>
__global__ void gemv_warp_kernel(const T* W, const T* x, T* y, int rows,
                                 int cols) {
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (r >= rows) return;                        // 整个warp一起退出
    const T* w = W + (int64_t)r * cols;
    float sum = 0.0f;
    for (int i = lane; i < cols; i += 32) sum += to_f(w[i]) * to_f(x[i]);
    sum = warp_sum(sum);
    if (lane == 0) y[r] = from_f<T>(sum);
}

// 每次读一个float4（16字节），再把它看成N个T。要求cols * sizeof(T)是16的
// 倍数、W和x的地址按16字节对齐，从Python调用时会检查。
template <typename T>
__global__ void gemv_vec_kernel(const T* W, const T* x, T* y, int rows,
                                int cols) {
    constexpr int N = 16 / sizeof(T);
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    if (r >= rows) return;
    const float4* w4 = reinterpret_cast<const float4*>(W + (int64_t)r * cols);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float sum = 0.0f;
    for (int k = lane; k < cols / N; k += 32) {
        float4 wv = w4[k], xv = x4[k];            // 一条指令读16字节
        const T* wp = reinterpret_cast<const T*>(&wv);
        const T* xp = reinterpret_cast<const T*>(&xv);
#pragma unroll
        for (int e = 0; e < N; e++) sum += to_f(wp[e]) * to_f(xp[e]);
    }
    sum = warp_sum(sum);
    if (lane == 0) y[r] = from_f<T>(sum);
}

// ---- 从Python调用 --------------------------------------------------------

// kind：0一个线程一个输出，1一个warp一个输出，2一个warp一个输出、向量化
template <typename T>
void launch_gemv(torch::Tensor W, torch::Tensor x, torch::Tensor y, int kind,
                 int threads) {
    int rows = W.size(0), cols = W.size(1);
    auto Wp = static_cast<const T*>(W.data_ptr());
    auto xp = static_cast<const T*>(x.data_ptr());
    auto yp = static_cast<T*>(y.data_ptr());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (kind == 0) {
        int blocks = (rows + threads - 1) / threads;
        gemv_thread_kernel<T><<<blocks, threads, 0, stream>>>(
            Wp, xp, yp, rows, cols);
    } else {
        int blocks = (rows * 32 + threads - 1) / threads;
        auto kernel = kind == 1 ? gemv_warp_kernel<T> : gemv_vec_kernel<T>;
        kernel<<<blocks, threads, 0, stream>>>(Wp, xp, yp, rows, cols);
    }
}

// x是(1, cols)，W是(rows, cols)，返回(1, rows)，和F.linear(x, W)一样
torch::Tensor gemv(torch::Tensor x, torch::Tensor W, int64_t kind,
                   int64_t threads) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.size(0) == 1 &&
                x.is_contiguous() && W.is_contiguous() &&
                W.size(1) == x.size(1) && W.scalar_type() == x.scalar_type(),
                "x要是GPU上连续的(1, cols)，W是同样精度的(rows, cols)");
    if (kind == 2) {
        TORCH_CHECK((W.size(1) * W.element_size()) % 16 == 0 &&
                    (uintptr_t)W.data_ptr() % 16 == 0 &&
                    (uintptr_t)x.data_ptr() % 16 == 0,
                    "向量化读取要求每行的字节数是16的倍数、地址按16字节对齐");
    }
    auto y = torch::empty({1, W.size(0)}, x.options());
    switch (x.scalar_type()) {
        case torch::kFloat:
            launch_gemv<float>(W, x, y, kind, threads); break;
        case torch::kHalf:
            launch_gemv<__half>(W, x, y, kind, threads); break;
        case torch::kBFloat16:
            launch_gemv<__nv_bfloat16>(W, x, y, kind, threads); break;
        default: TORCH_CHECK(false, "不支持的精度");
    }
    return y;
}
