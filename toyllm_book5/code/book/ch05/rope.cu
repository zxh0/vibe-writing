// 第五章：RoPE。
//
// 输入x是(H, T, 64)，每一行64个数分成前后两半，第j个和第j+32个配成一对，
// 按位置t的角度旋转：
//     out[j]      = x[j] * cos[t][j] - x[j+32] * sin[t][j]
//     out[j + 32] = x[j+32] * cos[t][j] + x[j] * sin[t][j]
// 一个线程负责一对，一行正好32个线程，也就是一个warp。
//
// x可以不连续：引擎里的q、k是(T, H, 64)的数组转置过来的视图，这里按
// 步长取数，输出一律是连续的(H, T, 64)。
//
// 三个kernel，算的是同一件事：
//   rope_kernel          相邻的线程处理同一行里相邻的数（合并访存）
//   rope_strided_kernel  相邻的线程处理相邻的行里同一个位置（不合并）
//   rope_compute_kernel  不读cos、sin表，在kernel里现算角度
// exact为true时，像PyTorch那样每一步乘法、加法都单独舍入，结果逐位相同。

constexpr int HALF = 32;                       // head_dim 64的一半

// 一对数的旋转。exact时照PyTorch的x * cos + rotated * sin：两个乘积各舍入
// 一次，相加再舍入一次；__fmul_rn、__fadd_rn不许编译器把乘加合成一条FMA。
template <typename T>
__device__ void rotate(float a, float b, float c, float s, T* out_a,
                       T* out_b, bool exact) {
    if (exact) {
        *out_a = from_f<T>(__fadd_rn(round_to<T>(__fmul_rn(a, c)),
                                     round_to<T>(__fmul_rn(-b, s))));
        *out_b = from_f<T>(__fadd_rn(round_to<T>(__fmul_rn(b, c)),
                                     round_to<T>(__fmul_rn(a, s))));
    } else {
        *out_a = from_f<T>(a * c - b * s);
        *out_b = from_f<T>(b * c + a * s);
    }
}

// 合并访存：第g个线程处理第g / 32行的第g % 32对
template <typename T>
__global__ void rope_kernel(const T* x, const T* cos, const T* sin, T* out,
                            int H, int T_, int64_t sh, int64_t st,
                            bool exact) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int row = g / HALF, j = g % HALF;
    if (row >= H * T_) return;
    int h = row / T_, t = row % T_;
    const T* xr = x + h * sh + t * st;                // 这一行的开头
    float c = to_f(cos[t * 2 * HALF + j]), s = to_f(sin[t * 2 * HALF + j]);
    T* o = out + (int64_t)row * 2 * HALF;
    rotate(to_f(xr[j]), to_f(xr[j + HALF]), c, s, o + j, o + j + HALF,
           exact);
}

// 不合并：第g个线程处理第g % rows行的第g / rows对，算的完全一样
template <typename T>
__global__ void rope_strided_kernel(const T* x, const T* cos, const T* sin,
                                    T* out, int H, int T_, int64_t sh,
                                    int64_t st, bool exact) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int rows = H * T_;
    int row = g % rows, j = g / rows;
    if (j >= HALF) return;
    int h = row / T_, t = row % T_;
    const T* xr = x + h * sh + t * st;
    float c = to_f(cos[t * 2 * HALF + j]), s = to_f(sin[t * 2 * HALF + j]);
    T* o = out + (int64_t)row * 2 * HALF;
    rotate(to_f(xr[j]), to_f(xr[j + HALF]), c, s, o + j, o + j + HALF,
           exact);
}

// 现算角度：第t行的位置是pos + t，频率是theta的-2j/64次方，
// 和model.py里建表的算法一样，只是在GPU上、用fp32算
template <typename T>
__global__ void rope_compute_kernel(const T* x, T* out, int H, int T_,
                                    int64_t sh, int64_t st, int pos,
                                    float theta) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int row = g / HALF, j = g % HALF;
    if (row >= H * T_) return;
    int h = row / T_, t = row % T_;
    const T* xr = x + h * sh + t * st;
    float inv_freq = 1.0f / powf(theta, (float)(2 * j) / (2 * HALF));
    float c, s;
    sincosf((float)(pos + t) * inv_freq, &s, &c);
    T* o = out + (int64_t)row * 2 * HALF;
    rotate(to_f(xr[j]), to_f(xr[j + HALF]), c, s, o + j, o + j + HALF,
           false);
}

// ---- 从Python调用 --------------------------------------------------------

void check(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 3 && x.size(2) == 2 * HALF &&
                x.stride(2) == 1, "x要是GPU上的(H, T, 64)，最后一维连续");
}

template <typename T>
void launch_rope(torch::Tensor x, torch::Tensor cos, torch::Tensor sin,
                 torch::Tensor out, bool exact, bool coalesced, int threads) {
    int H = x.size(0), T_ = x.size(1);
    int blocks = (H * T_ * HALF + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto kernel = coalesced ? rope_kernel<T> : rope_strided_kernel<T>;
    kernel<<<blocks, threads, 0, stream>>>(
        static_cast<const T*>(x.data_ptr()),
        static_cast<const T*>(cos.data_ptr()),
        static_cast<const T*>(sin.data_ptr()),
        static_cast<T*>(out.data_ptr()), H, T_, x.stride(0), x.stride(1),
        exact);
}

torch::Tensor rope(torch::Tensor x, torch::Tensor cos, torch::Tensor sin,
                   bool exact, bool coalesced, int64_t threads) {
    check(x);
    TORCH_CHECK(cos.is_contiguous() && sin.is_contiguous() &&
                cos.size(0) == x.size(1) &&
                cos.scalar_type() == x.scalar_type(),
                "cos、sin要是连续的(T, 64)，精度和x一样");
    auto out = torch::empty({x.size(0), x.size(1), 2 * HALF}, x.options());
    switch (x.scalar_type()) {
        case torch::kFloat:
            launch_rope<float>(x, cos, sin, out, exact, coalesced, threads);
            break;
        case torch::kHalf:
            launch_rope<__half>(x, cos, sin, out, exact, coalesced, threads);
            break;
        case torch::kBFloat16:
            launch_rope<__nv_bfloat16>(x, cos, sin, out, exact, coalesced,
                                       threads);
            break;
        default: TORCH_CHECK(false, "不支持的精度");
    }
    return out;
}

template <typename T>
void launch_compute(torch::Tensor x, torch::Tensor out, int pos,
                    float theta, int threads) {
    int H = x.size(0), T_ = x.size(1);
    int blocks = (H * T_ * HALF + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    rope_compute_kernel<T><<<blocks, threads, 0, stream>>>(
        static_cast<const T*>(x.data_ptr()), static_cast<T*>(out.data_ptr()),
        H, T_, x.stride(0), x.stride(1), pos, theta);
}

torch::Tensor rope_compute(torch::Tensor x, int64_t pos, double theta,
                           int64_t threads) {
    check(x);
    auto out = torch::empty({x.size(0), x.size(1), 2 * HALF}, x.options());
    switch (x.scalar_type()) {
        case torch::kFloat:
            launch_compute<float>(x, out, pos, theta, threads); break;
        case torch::kHalf:
            launch_compute<__half>(x, out, pos, theta, threads); break;
        case torch::kBFloat16:
            launch_compute<__nv_bfloat16>(x, out, pos, theta, threads); break;
        default: TORCH_CHECK(false, "不支持的精度");
    }
    return out;
}

// 什么也不做，只是从Python进来、再出去：量调用本身的开销
torch::Tensor noop(torch::Tensor x) { return x; }
