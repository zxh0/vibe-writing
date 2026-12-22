# 矩阵乘矩阵：prefill的主角

![cover](../aigc/ch09.webp)

> DEC PDP-11（1970）：小型机时代的传奇之作，C 语言与 Unix 操作系统在此孕育，重塑了底层系统编程。

上一章换掉的是decode时的线性层，一次一个词元，矩阵乘向量，速度取决于读权重。prefill时一次喂进整段提示词，几百上千个词元一起过每一个线性层，输入从一个向量变成了一个矩阵，矩阵乘向量也就变成了**矩阵乘矩阵**（GEMM，General Matrix-Matrix multiplication）。同样一份权重，读一次要和几百个词元相乘，算术强度高了几百倍。第3章画过屋顶线，这时候限制速度的不再是带宽，而是算力。

在这一章里，我们从最朴素的写法出发，一步一步往上加：共享内存分块、寄存器分块、Tensor Core，看每一步换来多少，最后和cuBLAS比一比。矩阵乘法是GPU上被研究得最透的问题，cuBLAS背后是NVIDIA多年的手工调优，这一章并不指望追上它，而是要弄清楚差距在哪里。分块的细节，《GPU学习笔记》用了整本书来讲，这里只写到能看清原理为止。

本章的代码在`code/book/ch09/`下面。五个新的kernel都在`gemm.cu`里，`model.py`里的`linear`和`lm_head`在多个词元时换成了自己写的。



## prefill时是矩阵乘矩阵

在prefill时，一个线性层的输入是 $T$ 个词元的向量，排成一个 $T \times K$ 的矩阵 $\mathbf{A}$ ，权重 $\mathbf{W}$ 仍是 $N \times K$ ，输出是 $T \times N$ 的矩阵 $\mathbf{C}$ ：

$$
\mathbf{C} = \mathbf{A}\mathbf{W}^\top, \qquad C_{m,n} = \sum_{k=1}^{K} A_{m,k}\, W_{n,k}
$$

输出的每一个数，是 $\mathbf{A}$ 的一行和 $\mathbf{W}$ 的一行的内积， $\mathbf{A}$ 和 $\mathbf{W}$ 都按行存放。一共要做 $2MNK$ 次运算（ $M$ 就是 $T$ ，一次乘法加一次加法），要读的数据却只有 $MK + NK$ 个。以gate为例， $T$ 是512时，要做9亿次运算，读的数据不到2.4MB（fp16），连同写出的结果，算术强度也有两百多，远远超过T4的屋脊点。这时候的问题变成了：怎样让每一个从显存读进来的数，被尽可能多地用上。

在`model.py`里，`linear`又多了一个判断：

```python
def linear(x, w):
    """(T, in) -> (T, out)。权重按(out, in)存放，所以是x乘w的转置。"""
    if ours("linear", x) and x.shape[0] == 1:
        return kernels.gemv(x, w, kind=GEMV_KIND)
    if ours("linear", x) and ours("gemm", x):
        return kernels.gemm(x, w, kind=GEMM_KIND)
    return F.linear(x, w)
```

只有一个词元时用上一章的矩阵乘向量，多个词元时用这一章的矩阵乘矩阵。这里的`"gemm"`不是函数名，只是给“多个词元时的线性层”单独起的名字，把它放进第7章的`PYTORCH_OPS`，prefill时的线性层就退回cuBLAS，decode时不受影响。`lm_head`也是一样。



## 一个线程算一个输出

最直接的写法，仍然是一个线程算一个输出，自己从头加到尾：

```c++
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
```

一个block是32乘8个线程，同一个warp的32个线程算同一行相邻的32个输出：它们读的 $\mathbf{A}$ 是同一个数，读的 $\mathbf{W}$ 却是相隔一整行的32个数，又是不合并的访存。更要紧的是，算一个输出要读 $2K$ 个数，做 $2K$ 次运算，算术强度只有1，和矩阵乘向量一样。 $\mathbf{A}$ 的一行被 $N$ 个线程各读一遍， $\mathbf{W}$ 的一行被 $M$ 个线程各读一遍，能不能少读几遍，全看缓存。



## 分块：一块数据被反复使用

要让一个数被多次使用，就要让需要它的线程一起来读。把输出 $\mathbf{C}$ 切成32乘32的小块，一个block算一块。这一块要用到 $\mathbf{A}$ 的32行和 $\mathbf{W}$ 的32行，沿着 $K$ 方向每次各搬32列进共享内存，block里的线程都从共享内存里取数，算完这一段再搬下一段：

<img src="../images/ch09/tiling.png" alt="tiling" width="762" />

一个数从显存搬进共享内存以后，被32个线程用到，从显存读的数据少了32倍。代码是这样的：

```c++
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
```

搬数据时，线程`(ty, tx)`搬第`ty`行的第`tx`列，相邻的线程搬相邻的列，访存是合并的。计算时，线程`(ty, tx)`要读`Ws[tx][kk]`，同一个warp里`tx`不同、`kk`相同，读的是共享内存里同一列的32个数。共享内存分成32个bank，每4个字节轮换一个，如果一行正好32个float，同一列的32个数就全落在同一个bank上，32个线程排着队一个一个读。`Ws`每行多放一个数，同一列的数就错开到了32个不同的bank上，这是最常见的防冲突的办法。两个`__syncthreads()`，一个等这一块搬完再算，一个等这一块算完再搬下一块。



## 两级分块：寄存器也是一层缓存

分块以后，显存不再是瓶颈，瓶颈挪到了共享内存：每做一次乘加，要从共享内存读两个数。共享内存比显存快得多，但比寄存器慢，带宽也有限。再往下分一层，让每个线程算4乘4共16个输出：每一步从共享内存读 $\mathbf{A}$ 的4个数、 $\mathbf{W}$ 的4个数放进寄存器，做16次乘加，每个数在寄存器里被用了4次。

```c++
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
```

一个block有256个线程，算64乘64的输出，沿着 $K$ 每次搬16列。共享内存里的数据转置着存，`As[k][m]`，这样计算时一个线程要的4个数在同一行里，挨在一起。为了简单，这个写法要求 $M$ 、 $N$ 是64的倍数， $K$ 是16的倍数。SmolLM2的576、192、1536、49152都满足，词元数 $T$ 不一定，`kernels.py`在输入下面补0行，补到64的倍数，算完再切掉。



## Tensor Core

前面三种写法，都在普通的CUDA核心上做乘加，一条指令一次乘加。T4还有一种专门做矩阵乘法的部件，Tensor Core：一个warp的32个线程合在一起，一条指令算完两个16乘16的fp16矩阵相乘，加到一个fp32的16乘16矩阵上，一共4096次乘加。T4的fp32峰值是每秒8.1万亿次（8.1TFLOPS），fp16用Tensor Core是65TFLOPS，高了八倍。

<img src="../images/ch09/mma.png" alt="mma" width="560" />

在CUDA C++里，用Tensor Core最简单的办法是`wmma`接口。一个`fragment`代表一个16乘16的矩阵，它的256个数分散在32个线程的寄存器里，哪个线程拿哪几个数由硬件决定，程序只能整块地加载、相乘、存回。最朴素的用法是一个warp算一块16乘16的输出，沿着 $K$ 每次直接从显存加载 $\mathbf{A}$ 和 $\mathbf{W}$ 的16乘16，乘一次：

```c++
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
```

这里 $\mathbf{W}$ 是 $N \times K$ 按行存放，它的转置 $K \times N$ 就是按列存放，所以第二个矩阵用`col_major`加载，不用真的转置。累加器是fp32的，先存进共享内存，再转成fp16写出去。

这个写法没有分块：每个warp直接从显存读，一个数只在这一个16乘16里用16次。Tensor Core算得太快，喂数据的速度跟不上，算力再高也用不上。所以要把前面的分块搬过来：一个block有4个warp，算64乘64的输出，每个warp算其中的32乘32，也就是2乘2个`fragment`；沿着 $K$ 每次把 $\mathbf{A}$ 和 $\mathbf{W}$ 的64乘32搬进共享内存，每个线程一次搬16个字节：

```c++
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
```

共享内存里每行多放8个数，作用和前面一样，是让各行错开bank。`wmma`要求地址按32字节对齐，所以共享内存的数组都加了`__align__(32)`。每个warp从共享内存加载的2个 $\mathbf{A}$ 的`fragment`和2个 $\mathbf{W}$ 的`fragment`，各被用了两次。



## 核对

核对脚本`check_gemm.py`用的是真实的数据：把128个词元的提示词喂进模型，记下第0层各个线性层的输入，加上`lm_head`，以fp64的结果为准。fp32下q的结果：

```
float32，q，(128, 576)乘(576, 576)的转置
算法              和PyTorch不同    平均误差    最大误差
PyTorch（cuBLAS）             0    1.04e-07    2.74e-06
朴素                     67,868    2.32e-07    6.45e-06
分块                     67,868    2.32e-07    6.45e-06
两级分块                 67,868    2.32e-07    6.45e-06
```

三种写法和cuBLAS都有六七万个数不同，但它们彼此之间完全一样：三种写法都是沿着 $K$ 从头加到尾，顺序相同，结果就相同。cuBLAS的误差只有一半，它多半把 $K$ 分成了几段各自累加，再合起来，这和第6章说的一样，分段求和比顺序求和准。到了`lm_head`，cuBLAS换了一个kernel，和我们一个数都不差：

```
float32，lm_head，(128, 576)乘(49152, 576)的转置
算法              和PyTorch不同    平均误差    最大误差
PyTorch（cuBLAS）             0    3.04e-06    5.21e-05
朴素                          0    3.04e-06    5.21e-05
分块                          0    3.04e-06    5.21e-05
两级分块                      0    3.04e-06    5.21e-05
```

在fp16下，k和`lm_head`上，用Tensor Core的两种写法和cuBLAS逐位相同，cuBLAS用的也是Tensor Core、每次16个数的顺序。down上，五种写法都比cuBLAS准：

```
float16，down，(128, 1536)乘(576, 1536)的转置
算法              和PyTorch不同    平均误差    最大误差
PyTorch（cuBLAS）             0    2.39e-04    1.12e-02
朴素                     26,298    1.76e-04    7.80e-03
分块                     26,298    1.76e-04    7.80e-03
两级分块                 26,298    1.76e-04    7.80e-03
Tensor Core              26,308    1.76e-04    7.83e-03
Tensor Core分块          26,308    1.76e-04    7.83e-03
```

在down上， $K$ 是1536，比别的长。cuBLAS可能把它分成几段，分别在不同的block里算，各段的结果先舍入成fp16再相加，所以误差反而大。这只是从结果推断的，cuBLAS用了哪个kernel，从外面看不到。最后用9个词元再核对一次，9不是64的倍数，要补0行：

```
float16，gate，(9, 576)乘(1536, 576)的转置
算法              和PyTorch不同    平均误差    最大误差
PyTorch（cuBLAS）             0    5.32e-05    9.69e-04
朴素                         48    5.32e-05    9.69e-04
分块                         48    5.32e-05    9.69e-04
两级分块                     48    5.32e-05    9.69e-04
Tensor Core                   0    5.32e-05    9.69e-04
Tensor Core分块               0    5.32e-05    9.69e-04
```

补0行的办法是对的，Tensor Core的写法仍然和cuBLAS逐位相同。



## 测速：离峰值多远

测速脚本`bench_gemm.py`的第一部分，是边长1024、2048、4096的方阵，每格是每秒多少万亿次运算（TFLOPS）：

```
一、方阵（每格：TFLOPS）

float32
大小       cuBLAS     朴素     分块 两级分块
1024         2.55     0.03     1.05     3.56
2048         6.75     0.06     0.86     3.01
4096         4.34        -     0.89     1.97

float16
大小       cuBLAS     朴素     分块 两级分块       TC   TC分块
1024        16.40     0.04     1.11     3.55     3.91    15.80
2048        43.00     0.06     0.89     3.21     2.39    10.84
4096        33.21        -     0.90     2.40     2.29     7.46
```

在fp32下，每一步都换来了好几倍：朴素的写法只有0.03到0.06TFLOPS，分块到了1左右，两级分块到了2到3.5，在1024上还超过了cuBLAS。cuBLAS在2048上是6.75，是峰值8.1的八成多。

在fp16下，Tensor Core不分块，只有2到4TFLOPS，在2048、4096上还不如CUDA核心上的两级分块，喂不饱的Tensor Core一点用也没有。分块以后，1024上到了15.80，和cuBLAS不相上下；可是到了2048，cuBLAS是43.00，我们只有10.84，四分之一。我们的写法，矩阵越大越慢，一个可能的原因是L2：1024的矩阵fp16下每个2MB，T4的L2有4MB，几乎全装得下，一个block从显存搬进来的数据，下一个block还能在L2里找到；4096的矩阵就装不下了。cuBLAS在4096上也从43.00掉到了33.21，第3章量同样的4096方阵fp16是23.71，同一块卡，前后能差这么多，多半是70瓦的功耗上限在压时钟频率，这是猜测，没有量过。

差距在哪里，cuBLAS没有公开，但大致的方向是知道的：块更大，比如128乘128，每个数被用的次数更多；搬下一块和算这一块同时进行（双缓冲），Tensor Core不用等数据；直接写PTX的`mma`指令，而不是`wmma`，对寄存器的安排更细；按形状从几十个kernel里挑一个最合适的。每一项都要几十上百行代码，这些正是《GPU学习笔记》讲的内容，这本书就停在这里。

第二部分把一次prefill的全部线性层加起来：30层，每层7个，再加一个`lm_head`，fp16：

```
二、一次prefill的全部线性层，fp16（30层，每层7个，加lm_head）
词元数       cuBLAS       分块   两级分块         TC     TC分块
128          9.26ms    44.65ms    21.65ms    17.83ms    12.80ms
              3.7TF      0.8TF      1.6TF      1.9TF      2.7TF
512         25.09ms   168.66ms    52.11ms    65.40ms    27.96ms
              5.5TF      0.8TF      2.6TF      2.1TF      4.9TF
2048        30.77ms   672.48ms   198.25ms   222.13ms    60.33ms
             17.9TF      0.8TF      2.8TF      2.5TF      9.1TF
```

这张表要小心读。词元数是128时，cuBLAS合计9.26毫秒，一共211次调用，平均每次44微秒，可是一个128乘576乘576的矩阵乘法，算力上只要几微秒。第2章说过，用CUDA事件量单个小kernel，量到的是CPU准备它的时间，四五十微秒。这里又踩了同一个坑：词元数少的两行，量的主要是CPU的开销，自己写的写法还要先在Python里补0行，开销更大。只有2048个词元那一行，GPU上的时间盖过了CPU，才算数：cuBLAS 30.77毫秒，Tensor Core分块60.33毫秒，慢了一倍。



## 接回引擎

照例先核对整个引擎，`check_engine.py`比较生成的60个词元，以及decode第一步的logits，这时prefill的线性层已经用上了自己写的：

```
生成60个词元；logits是decode第一步的，和PyTorch原来的写法比
精度     写法          和CPU fp32相同  和PyTorch相同  logits最大差
float32  PyTorch原来的           60            60     0.000e+00
float32  自己写的EXACT           60            60     3.624e-05
float32  自己写的默认            60            60     3.433e-05
float16  PyTorch原来的           60            60     0.000e+00
float16  自己写的EXACT           33            33     1.953e-02
float16  自己写的默认            60            60     3.125e-02
```

在fp32下全部相同，logits差在 $10^{-5}$ 量级。fp16下的结果和上一章完全一样，`EXACT`的写法照旧在第34个词元分叉。

最后，`prefill.py`比较一次prefill要多久：PyTorch原来的写法；前几章的kernel，prefill的线性层仍走cuBLAS；再换上自己写的矩阵乘矩阵。fp16和fp32的结果是：

```
  词元数   PyTorch原来的  线性层用cuBLAS        加上GEMM
     128         36.78ms         22.90ms         22.66ms
     512         37.37ms         23.49ms         26.64ms
  词元数   PyTorch原来的  线性层用cuBLAS        加上GEMM
     128         33.24ms         23.79ms         25.20ms
     512         65.05ms         56.29ms         81.00ms
```

在fp16下，128个词元和512个词元，一次prefill都是二十三毫秒左右，几乎不随词元数变化，这说明时间花在CPU一个一个发kernel上，GPU在等。512个词元时，换上自己写的反而慢了3毫秒。fp32下，512个词元的prefill由GPU决定，换上两级分块，从56.29毫秒变成了81.00毫秒，慢得更明显。

所以这一章的结论是：自己写的矩阵乘矩阵，原理都在了，速度还远不如cuBLAS。引擎从下一章起把`"gemm"`默认放进`PYTORCH_OPS`，prefill的线性层交还给cuBLAS，decode仍用上一章的矩阵乘向量。



## 本章小结

在prefill时，线性层是矩阵乘矩阵，算术强度高，限制速度的是算力。要用上算力，就要让每一个读进来的数被多次使用：一个block算一块输出，把要用的数据分块搬进共享内存，一个数被32个线程使用；每个线程再算4乘4个输出，一个数在寄存器里又用4次。fp32下，这两步把速度从0.06TFLOPS提到了3TFLOPS左右。Tensor Core一条指令做4096次乘加，但不分块喂不饱它；分块以后，fp16在1024的方阵上和cuBLAS相当，在2048上只有四分之一。

核对时，几种写法彼此之间逐位相同，和cuBLAS的差别来自求和的顺序，有的形状上cuBLAS更准，有的形状上我们更准。量一次prefill的线性层时，又碰到了第2章的坑：小的矩阵乘法只要几微秒，CUDA事件量到的却是CPU准备的四十多微秒。放进引擎，自己写的写法让prefill变慢了，所以从下一章起，prefill的线性层仍交给cuBLAS。下一章写注意力，它的两次矩阵乘法，第7章的softmax夹在中间，要把它们合成一个kernel。
