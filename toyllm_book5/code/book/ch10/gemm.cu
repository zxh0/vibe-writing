// 第九章：矩阵乘矩阵（GEMM），prefill时所有的线性层。
//
// C = A W^T：A是(M, K)，就是T个词元的输入；W是(N, K)，线性层的权重，
// 都按行存放；C是(M, N)。C的第(m, n)个数是A的第m行和W的第n行的内积。
// 五种写法，从朴素到用上Tensor Core：
//   gemm_naive_kernel    一个线程算一个输出
//   gemm_tiled_kernel    一个block算一块32x32的输出，A和W分块搬进共享内存
//   gemm_reg_kernel      一个block算64x64，每个线程算4x4，用寄存器再分一层块
//   gemm_wmma_kernel     Tensor Core，一个warp算一块16x16，直接从显存读
//   gemm_wmma_tiled_kernel  Tensor Core，一个block算64x64，经共享内存
// 前三种在普通的CUDA核心上算，fp32、fp16都行；后两种只支持fp16，
// 用fp16乘、fp32累加。中间一律用fp32累加。

#include <mma.h>

// ---- 一、一个线程算一个输出 ------------------------------------------------

template <typename T>
__global__ void gemm_naive_kernel(const T* A, const T* W, T* C, int M, int N,
                                  int K) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m >= M || n >= N) return;
    float sum = 0.0f;
    for (int k = 0; k < K; k++)
        sum += to_f(A[(int64_t)m * K + k]) * to_f(W[(int64_t)n * K + k]);
    C[(int64_t)m * N + n] = from_f<T>(sum);
}

// ---- 二、分块，经共享内存 -------------------------------------------------

constexpr int TILE = 32;

// block是32x32个线程，线程(ty, tx)算输出的(m0 + ty, n0 + tx)
template <typename T>
__global__ void gemm_tiled_kernel(const T* A, const T* W, T* C, int M, int N,
                                  int K) {
    __shared__ float As[TILE][TILE];              // A的一块：32行、32列
    __shared__ float Ws[TILE][TILE + 1];          // W的一块，多一列防冲突
    int tx = threadIdx.x, ty = threadIdx.y;
    int m0 = blockIdx.y * TILE, n0 = blockIdx.x * TILE;
    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        // 每个线程搬一个A、一个W，相邻的线程搬相邻的k，访存合并
        int m = m0 + ty, n = n0 + ty, k = k0 + tx;
        As[ty][tx] = m < M && k < K ? to_f(A[(int64_t)m * K + k]) : 0.0f;
        Ws[ty][tx] = n < N && k < K ? to_f(W[(int64_t)n * K + k]) : 0.0f;
        __syncthreads();
        for (int kk = 0; kk < TILE; kk++)         // 这一块在共享内存里算完
            sum += As[ty][kk] * Ws[tx][kk];
        __syncthreads();
    }
    int m = m0 + ty, n = n0 + tx;
    if (m < M && n < N) C[(int64_t)m * N + n] = from_f<T>(sum);
}

// ---- 三、两级分块：共享内存加寄存器 ---------------------------------------

constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;

// block是16x16个线程，算64x64的输出，每个线程算4x4。要求M、N是64的倍数，
// K是16的倍数。
template <typename T>
__global__ void gemm_reg_kernel(const T* A, const T* W, T* C, int M, int N,
                                int K) {
    __shared__ float As[BK][BM + 4];              // 转置着存：As[k][m]
    __shared__ float Ws[BK][BN + 4];              // Ws[k][n]；多4列减少冲突
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
    float acc[TM][TN] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        // 64x16 = 1024个数，256个线程每个搬4个
        for (int i = tid; i < BM * BK; i += 256) {
            int r = i / BK, k = i % BK;
            As[k][r] = to_f(A[(int64_t)(m0 + r) * K + k0 + k]);
            Ws[k][r] = to_f(W[(int64_t)(n0 + r) * K + k0 + k]);
        }
        __syncthreads();
        for (int k = 0; k < BK; k++) {
            float a[TM], b[TN];                   // 先读进寄存器，各用4次
            for (int i = 0; i < TM; i++) a[i] = As[k][ty * TM + i];
            for (int j = 0; j < TN; j++) b[j] = Ws[k][tx * TN + j];
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; i++)
        for (int j = 0; j < TN; j++)
            C[(int64_t)(m0 + ty * TM + i) * N + n0 + tx * TN + j] =
                from_f<T>(acc[i][j]);
}

// ---- 四、Tensor Core：一个warp算16x16 -------------------------------------

using namespace nvcuda;

// 一个block只有一个warp。W是(N, K)按行存放，看成W^T就是(K, N)按列存放，
// 所以B矩阵用col_major加载。要求M、N、K都是16的倍数。
__global__ void gemm_wmma_kernel(const __half* A, const __half* W, __half* C,
                                 int M, int N, int K) {
    int m0 = blockIdx.y * 16, n0 = blockIdx.x * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k0 = 0; k0 < K; k0 += 16) {
        wmma::load_matrix_sync(a, A + (int64_t)m0 * K + k0, K);
        wmma::load_matrix_sync(b, W + (int64_t)n0 * K + k0, K);
        wmma::mma_sync(acc, a, b, acc);           // 16x16x16，一条指令
    }
    // 累加器是fp32：先存进共享内存，再转成fp16写出去
    __shared__ __align__(32) float out[16 * 16];
    wmma::store_matrix_sync(out, acc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int i = threadIdx.x; i < 256; i += 32)
        C[(int64_t)(m0 + i / 16) * N + n0 + i % 16] = __float2half(out[i]);
}

// ---- 五、Tensor Core，经共享内存 ------------------------------------------

constexpr int WK = 32, WPAD = WK + 8;            // 每次搬32列，每行多8个防冲突

// 一个block有4个warp，排成2x2，算64x64的输出；每个warp算32x32，也就是
// 2x2个16x16的块。要求M、N是64的倍数，K是32的倍数。
__global__ void gemm_wmma_tiled_kernel(const __half* A, const __half* W,
                                       __half* C, int M, int N, int K) {
    // wmma要求地址按32字节对齐
    __shared__ __align__(32) __half As[64][WPAD], Ws[64][WPAD];
    __shared__ __align__(32) float out[4][16 * 16];   // 每个warp一块
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int wm = warp / 2, wn = warp % 2;             // 这个warp在2x2里的位置
    int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) wmma::fill_fragment(acc[i][j], 0.0f);

    for (int k0 = 0; k0 < K; k0 += WK) {
        // A、W各64x32个fp16，每次搬16字节（8个），128个线程各搬2次
        for (int i = tid; i < 64 * WK / 8; i += 128) {
            int r = i / (WK / 8), c = i % (WK / 8) * 8;
            *(float4*)&As[r][c] = *(const float4*)&A[(int64_t)(m0 + r) * K
                                                      + k0 + c];
            *(float4*)&Ws[r][c] = *(const float4*)&W[(int64_t)(n0 + r) * K
                                                      + k0 + c];
        }
        __syncthreads();
        for (int kk = 0; kk < WK; kk += 16) {
            for (int i = 0; i < 2; i++)
                wmma::load_matrix_sync(a[i], &As[wm * 32 + i * 16][kk], WPAD);
            for (int j = 0; j < 2; j++)
                wmma::load_matrix_sync(b[j], &Ws[wn * 32 + j * 16][kk], WPAD);
            for (int i = 0; i < 2; i++)
                for (int j = 0; j < 2; j++)
                    wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            wmma::store_matrix_sync(out[warp], acc[i][j], 16,
                                    wmma::mem_row_major);
            __syncwarp();
            int r0 = m0 + wm * 32 + i * 16, c0 = n0 + wn * 32 + j * 16;
            for (int e = lane; e < 256; e += 32)
                C[(int64_t)(r0 + e / 16) * N + c0 + e % 16] =
                    __float2half(out[warp][e]);
            __syncwarp();
        }
}

// ---- 从Python调用 --------------------------------------------------------

// kind：0朴素，1分块，2两级分块，3 Tensor Core，4 Tensor Core经共享内存
template <typename T>
void launch_cuda_core(torch::Tensor A, torch::Tensor W, torch::Tensor C,
                      int kind) {
    int M = A.size(0), N = W.size(0), K = A.size(1);
    auto Ap = static_cast<const T*>(A.data_ptr());
    auto Wp = static_cast<const T*>(W.data_ptr());
    auto Cp = static_cast<T*>(C.data_ptr());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (kind == 0) {
        dim3 block(32, 8), grid((N + 31) / 32, (M + 7) / 8);
        gemm_naive_kernel<T><<<grid, block, 0, stream>>>(Ap, Wp, Cp, M, N, K);
    } else if (kind == 1) {
        dim3 block(TILE, TILE), grid((N + TILE - 1) / TILE,
                                     (M + TILE - 1) / TILE);
        gemm_tiled_kernel<T><<<grid, block, 0, stream>>>(Ap, Wp, Cp, M, N, K);
    } else {
        TORCH_CHECK(M % BM == 0 && N % BN == 0 && K % BK == 0,
                    "两级分块要求M、N是64的倍数，K是16的倍数");
        dim3 block(16, 16), grid(N / BN, M / BM);
        gemm_reg_kernel<T><<<grid, block, 0, stream>>>(Ap, Wp, Cp, M, N, K);
    }
}

// A是(M, K)，W是(N, K)，返回(M, N)，和F.linear(A, W)一样
torch::Tensor gemm(torch::Tensor A, torch::Tensor W, int64_t kind) {
    TORCH_CHECK(A.is_cuda() && A.dim() == 2 && A.is_contiguous() &&
                W.is_contiguous() && W.size(1) == A.size(1) &&
                W.scalar_type() == A.scalar_type(),
                "A要是GPU上连续的(M, K)，W是同样精度的(N, K)");
    int M = A.size(0), N = W.size(0), K = A.size(1);
    auto C = torch::empty({M, N}, A.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (kind >= 3) {
        TORCH_CHECK(A.scalar_type() == torch::kHalf,
                    "Tensor Core的写法只支持fp16");
        auto Ap = reinterpret_cast<const __half*>(A.data_ptr());
        auto Wp = reinterpret_cast<const __half*>(W.data_ptr());
        auto Cp = reinterpret_cast<__half*>(C.data_ptr());
        if (kind == 3) {
            TORCH_CHECK(M % 16 == 0 && N % 16 == 0 && K % 16 == 0,
                        "要求M、N、K都是16的倍数");
            gemm_wmma_kernel<<<dim3(N / 16, M / 16), 32, 0, stream>>>(
                Ap, Wp, Cp, M, N, K);
        } else {
            TORCH_CHECK(M % 64 == 0 && N % 64 == 0 && K % WK == 0,
                        "要求M、N是64的倍数，K是32的倍数");
            gemm_wmma_tiled_kernel<<<dim3(N / 64, M / 64), 128, 0, stream>>>(
                Ap, Wp, Cp, M, N, K);
        }
        return C;
    }
    switch (A.scalar_type()) {
        case torch::kFloat: launch_cuda_core<float>(A, W, C, kind); break;
        case torch::kHalf: launch_cuda_core<__half>(A, W, C, kind); break;
        case torch::kBFloat16:
            launch_cuda_core<__nv_bfloat16>(A, W, C, kind); break;
        default: TORCH_CHECK(false, "不支持的精度");
    }
    return C;
}
