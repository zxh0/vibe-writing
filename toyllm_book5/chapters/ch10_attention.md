# 注意力

![cover](../aigc/ch10.webp)

> Cray-1（1976年）：向量超级计算机的传奇巅峰，标志性的 **C 型（马蹄形）结构** 就是为了最大限度缩短铜线长度、降低信号传输延迟。

到上一章为止，注意力仍然是PyTorch的几步拼起来的：把3组键值各复制成3份，算 $\mathbf{q}\mathbf{k}^\top$ ，第7章的softmax，再乘 $\mathbf{v}$ 。每一层光注意力就要五个kernel，中间的分数和概率还要写进显存、再读出来。这一章把它们合成一个kernel，分数和概率只在芯片上存在，算完就丢。

在decode和prefill时，注意力的样子很不一样。decode时只有一个查询，要和缓存里所有的键算分数，算术强度很低，和第8章的矩阵乘向量一样，比的是读KV缓存的速度；问题是缓存长了以后，怎样让足够多的block一起读。prefill时有几百上千个查询，分数是一个 $T \times L$ 的矩阵，问题是怎样不把它写出来，这就是FlashAttention的做法。中间还要顾到GQA：9个查询头共用3组键值，能不能少读几遍。

本章的代码在`code/book/ch10/`下面，kernel都在`attention.cu`里。在`model.py`里，`attention`多了两行：

```python
    H, T, d = q.shape
    if ours("attention", q):
        return kernels.attention(q, k, v, 1 / d ** 0.5, gqa=ATTN_GQA,
                                 chunk=ATTN_CHUNK)
```

另外，照上一章的结论，`PYTORCH_OPS`默认放进了`"gemm"`，prefill时的线性层仍走cuBLAS。



## decode：一个查询读整个KV缓存

在decode时，第 $h$ 个查询头只有一个查询向量 $\mathbf{q}$ ，缓存里有 $L$ 个键 $\mathbf{k}_j$ 和值 $\mathbf{v}_j$ ，都是64维：

$$
x_j = \frac{\mathbf{q}^\top \mathbf{k}_j}{8}, \qquad \mathbf{o} = \sum_{j=1}^{L} \frac{e^{x_j}}{\sum_{i} e^{x_i}}\, \mathbf{v}_j
$$

第7章的在线softmax可以直接用在这里。一边往前走，一边记住见过的最大分数 $m$ 、指数和 $s$ ，以及按同样的权重加起来的输出 $\mathbf{o}$ ；每来一个新的分数 $x$ ，如果 $m$ 变大成了 $m'$ ，已有的 $s$ 和 $\mathbf{o}$ 都先乘上 $e^{m - m'}$ ：

$$
\begin{aligned}
s &\leftarrow s\, e^{m - m'} + e^{x - m'} \\
\mathbf{o} &\leftarrow \mathbf{o}\, e^{m - m'} + e^{x - m'}\, \mathbf{v}_j
\end{aligned}
$$

走到最后， $\mathbf{o} / s$ 就是结果。每个键只读一遍，分数一个也不用存。

写成kernel时，一个block有4个warp，每个warp每次算一个键：32个线程各管64维里的两维，乘完用第6章的`warp_sum`加起来，就是这个键的分数，32个线程人手一份，各自更新自己那两维的 $\mathbf{o}$ 。4个warp轮流取键，第0个warp取第0、4、8……个，各自维护一份 $(m, s, \mathbf{o})$ ：

```cuda
constexpr int DW = 4;                             // decode时一个block 4个warp

// grid是(H / G, S)，每个warp每次算一个键：32个线程各管两维。
// S == 1时直接写出结果；否则把这一段的(m, s, o[64])写进part。
template <typename T, int G>
__global__ void attn_decode_kernel(const T* q, const T* k, const T* v,
                                   T* out, float* part, int L, int chunk,
                                   int64_t ks, int64_t vs, int group,
                                   float scale) {
    int h0 = blockIdx.x * G;                      // 第一个查询头
    const T* kh = k + (int64_t)(h0 / group) * ks;
    const T* vh = v + (int64_t)(h0 / group) * vs;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int start = blockIdx.y * chunk, end = min(L, start + chunk);

    float q0[G], q1[G], m[G], s[G], o0[G], o1[G];
    for (int g = 0; g < G; g++) {
        const T* qh = q + (int64_t)(h0 + g) * HD;
        q0[g] = to_f(qh[2 * lane]) * scale;       // 先乘上scale
        q1[g] = to_f(qh[2 * lane + 1]) * scale;
        m[g] = -INFINITY;
        s[g] = o0[g] = o1[g] = 0.0f;
    }
    for (int j = start + warp; j < end; j += DW) {
        float k0 = to_f(kh[(int64_t)j * HD + 2 * lane]);
        float k1 = to_f(kh[(int64_t)j * HD + 2 * lane + 1]);
        float v0 = to_f(vh[(int64_t)j * HD + 2 * lane]);
        float v1 = to_f(vh[(int64_t)j * HD + 2 * lane + 1]);
        for (int g = 0; g < G; g++) {             // 这一行k、v给G个头用
            float x = warp_sum(q0[g] * k0 + q1[g] * k1);
            float mn = fmaxf(m[g], x);
            float c = expf(m[g] - mn), p = expf(x - mn);
            s[g] = s[g] * c + p;
            o0[g] = o0[g] * c + p * v0;
            o1[g] = o1[g] * c + p * v1;
            m[g] = mn;
        }
    }

```

模板参数`G`是一个block算几个查询头，先当它是1。最后，4个warp的结果还要合成一个，办法和在线softmax一样：取最大的 $m$ ，各自的 $s$ 和 $\mathbf{o}$ 乘上 $e^{m_w - m}$ 再相加：

```cuda
    // 各个warp的结果合成一个：先都写进共享内存，再让每个线程合一个头的一维
    __shared__ float sm[DW][G], ss[DW][G], so[DW][G][HD];
    for (int g = 0; g < G; g++) {
        if (lane == 0) sm[warp][g] = m[g], ss[warp][g] = s[g];
        so[warp][g][2 * lane] = o0[g];
        so[warp][g][2 * lane + 1] = o1[g];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < G * HD; e += blockDim.x) {
        int g = e / HD, d = e % HD;
        float M = -INFINITY;
        for (int w = 0; w < DW; w++) M = fmaxf(M, sm[w][g]);
        float S = 0.0f, O = 0.0f;
        for (int w = 0; w < DW; w++) {
            if (sm[w][g] == -INFINITY) continue;  // 这个warp一个键也没轮到
            float c = expf(sm[w][g] - M);
            S += ss[w][g] * c;
            O += so[w][g][d] * c;
        }
        int h = h0 + g;
        if (gridDim.y == 1) {
            out[(int64_t)h * HD + d] = from_f<T>(O / S);
        } else {                                  // 部分结果：(m, s, o[64])
            float* pp = part + ((int64_t)h * gridDim.y + blockIdx.y) * (HD + 2);
            if (d == 0) pp[0] = M, pp[1] = S;
            pp[2 + d] = O;
        }
    }
}
```

这样一个block算一个查询头，9个头就是9个block，这是第一种分工。



## GQA：一组查询头共用一次读取

这个模型有9个查询头，键值却只有3组，头0、1、2共用第0组，头3、4、5共用第1组，以此类推。上一种分工里，算头0、1、2的三个block，各自把第0组的k和v从头读到尾，同样的数据读了三遍。把`G`设成3，一个block就算共用一组键值的三个头：一行k、v读进来，三个头各算一个分数，各更新一份状态，k和v只读一遍。

可是这样一来，一共只剩3个block。第7章已经碰到过这个问题：缓存长了，一个block要走完几千上万个键，只有9个block时GPU的40个SM大半闲着，只有3个更糟。办法是把键也分开：每256个键分成一段，一段交给一个block，各自算出这一段的 $(m, s, \mathbf{o})$ 写进显存，再用一个小kernel把各段合起来，合的办法和合并4个warp一样：

```cuda
template <typename T>
__global__ void attn_combine_kernel(const float* part, T* out, int S) {
    int h = blockIdx.x, d = threadIdx.x;
    const float* ph = part + (int64_t)h * S * (HD + 2);
    float M = -INFINITY;
    for (int i = 0; i < S; i++) M = fmaxf(M, ph[i * (HD + 2)]);
    float sum = 0.0f, o = 0.0f;
    for (int i = 0; i < S; i++) {
        const float* pp = ph + i * (HD + 2);
        if (pp[0] == -INFINITY) continue;
        float c = expf(pp[0] - M);
        sum += pp[1] * c;
        o += pp[2 + d] * c;
    }
    out[(int64_t)h * HD + d] = from_f<T>(o / sum);
}
```

这就是FlashDecoding的做法。三种分工画在一起：

<img src="../images/ch10/decode.png" alt="decode" width="759" />

缓存里有2048个键时，分段以后有8段；按组分，3组乘8段，24个block；按头分，72个block。



## prefill：分块加在线softmax

在prefill时， $T$ 个查询一起算，因果掩码下第 $i$ 个查询只看位置不超过它的键。照前几章的写法，要先算出 $T \times L$ 的分数矩阵，写进显存，softmax读一遍写一遍，再读进来乘 $\mathbf{v}$ ，2048个词元时，每个头的分数就有400万个。FlashAttention的想法很简单：分数不写出来，一块一块地算，用在线softmax累加。

我们的写法是一个线程算一个查询：自己的 $\mathbf{q}$ 和 $\mathbf{o}$ 各64个数，都放在寄存器里，外加 $m$ 和 $s$ 。一个block算64个查询，k和v每次32行搬进共享内存，block里的线程都拿这32个键来更新自己的状态，算完再搬下一块。因果掩码让一大半的块根本不用算：block里最后一个查询都看不见的块，整块跳过；对角线上的块，每个线程只算自己看得见的那几个键。

<img src="../images/ch10/flash.png" alt="flash" width="845" />

代码是这样的：

```cuda
constexpr int KB = 32;                            // 每次搬进共享内存的键数

// grid是((T + BQ - 1) / BQ, H / G)，block有BQ * G个线程：前BQ个算第一个
// 查询头，接着BQ个算第二个……G个头共用搬进来的键和值。
template <typename T, int G>
__global__ void attn_prefill_kernel(const T* q, const T* k, const T* v,
                                    T* out, int T_, int L, int64_t ks,
                                    int64_t vs, int group, float scale) {
    int BQ = blockDim.x / G;
    int g = threadIdx.x / BQ, r = threadIdx.x % BQ;
    int h = blockIdx.y * G + g;
    int i = blockIdx.x * BQ + r;                  // 这个线程算第i个查询
    const T* kh = k + (int64_t)(blockIdx.y * G / group) * ks;
    const T* vh = v + (int64_t)(blockIdx.y * G / group) * vs;
    __shared__ float Ks[KB][HD], Vs[KB][HD];

    float qr[HD], o[HD];
    bool live = i < T_;
#pragma unroll
    for (int d = 0; d < HD; d++) {                // 都在寄存器里
        qr[d] = live ? to_f(q[((int64_t)h * T_ + i) * HD + d]) * scale : 0.0f;
        o[d] = 0.0f;
    }
    float m = -INFINITY, s = 0.0f;
    int see = L - T_ + i + 1;                     // 看得见前see个键
    // 这个block里最后一个查询看得见的键数；再往后的块整个跳过
    int last = min(T_ - 1, blockIdx.x * BQ + BQ - 1);
    int n = L - T_ + last + 1;

    for (int j0 = 0; j0 < n; j0 += KB) {
        __syncthreads();                          // 上一块都用完了再搬
        for (int e = threadIdx.x; e < KB * HD; e += blockDim.x) {
            int j = j0 + e / HD, d = e % HD;
            Ks[e / HD][d] = j < L ? to_f(kh[(int64_t)j * HD + d]) : 0.0f;
            Vs[e / HD][d] = j < L ? to_f(vh[(int64_t)j * HD + d]) : 0.0f;
        }
        __syncthreads();
        int jn = min(KB, see - j0);               // 这一块里看得见几个
        for (int jj = 0; jj < jn; jj++) {
            float x = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; d++) x += qr[d] * Ks[jj][d];
            float mn = fmaxf(m, x);
            float c = expf(m - mn), p = expf(x - mn);
            s = s * c + p;
#pragma unroll
            for (int d = 0; d < HD; d++) o[d] = o[d] * c + p * Vs[jj][d];
            m = mn;
        }
    }
    if (live)
#pragma unroll
        for (int d = 0; d < HD; d++)
            out[((int64_t)h * T_ + i) * HD + d] = from_f<T>(o[d] / s);
}
```

计算时，一个warp的32个线程读的都是`Ks[jj][d]`，同一个地址，共享内存会把它广播给所有线程，没有bank冲突。`G`的作用和decode时一样，设成3时一个block算三个头的各64个查询，共用搬进来的k和v。这个写法只用了CUDA核心，没有用Tensor Core，上一章已经看到，用好Tensor Core要多写不少代码。



## 核对

核对脚本`check_attention.py`用第0层真实的q、k、v：喂进128个词元的提示词，再decode一步，各记下第0层注意力的输入，k和v就是KV缓存的切片。除了PyTorch原来的写法，还和PyTorch自带的`F.scaled_dot_product_attention`（下面叫SDPA）比，以fp64为准。decode时为了让分段真的发生，每段只放32个键。fp16下的结果是：

```
float16，prefill，q是(9, 128, 64)，k、v是(3, 128, 64)
算法              和PyTorch不同    平均误差    最大误差
PyTorch原来的                 0    3.24e-06    1.70e-04
SDPA                     36,189    1.85e-06    1.41e-04
一个block一个头          35,433    1.67e-06    1.22e-04
一个block一组            35,433    1.67e-06    1.22e-04

float16，decode，q是(9, 1, 64)，k、v是(3, 129, 64)
算法              和PyTorch不同    平均误差    最大误差
PyTorch原来的                 0    4.09e-06    1.11e-04
SDPA                        307    1.81e-06    1.11e-04
一个block一个头             298    1.74e-06    1.11e-04
一个block一组               298    1.74e-06    1.11e-04
分段                        298    1.74e-06    1.11e-04
分段、一组                  298    1.74e-06    1.11e-04
```

自己写的写法误差只有PyTorch原来写法的一半甚至更少，和SDPA差不多。原因在第4章就见过了：PyTorch原来的写法，分数算出来先舍入成fp16，softmax的结果又舍入一次，再去乘 $\mathbf{v}$ ；一个kernel算完的写法，中间一直是fp32，只在最后舍入一次。decode时，分段不分段、按头还是按组，结果逐位相同，差别都被最后那次舍入抹掉了。fp32下误差都在 $10^{-9}$ 量级，彼此相当。



## 测速

测速脚本`bench_attention.py`把每种写法录进CUDA Graph，连续调用50次取平均，避开上一章那个CPU开销的坑。k和v从更大的缓存里切出来，和引擎里一样。先看decode，fp16：

```
float16
      L      上限   PyTorch      SDPA    一个头      一组      分段  分段一组
    128    0.41us    24.3us    16.8us    12.8us    20.1us    12.9us    20.2us
    512    1.65us    33.9us    44.0us    43.1us    56.7us    20.0us    31.3us
   2048    6.58us    81.9us   128.6us   134.2us   219.7us    20.8us    30.9us
   8192    26.3us   289.7us   546.5us   864.7us    1.21ms    44.2us    78.3us
  32768   105.3us    1.28ms    2.14ms    3.43ms    4.83ms   292.3us   219.3us
```

“上限”是把k和v各读一遍、按每秒239GB算的时间。不分段的两种写法，缓存一长就慢得不像样：32768个键时，一个block一个头要3.43毫秒，是上限的30多倍，比PyTorch原来的写法还慢。一个block要依次走完32768个键，每个键都要等一次`warp_sum`，再多的带宽也用不上。按组分以后只有3个block，更慢。分段以后，同样是32768个键，按头分292.3微秒，按组分219.3微秒，比PyTorch快了五六倍。block够多了，少读两遍k和v的好处才显出来。fp32下，按组分段在32768个键时是256.2微秒，上限210.6微秒，到了八成：

```
float32
      L      上限   PyTorch      SDPA    一个头      一组      分段  分段一组
    128    0.82us    30.4us    68.4us    23.9us    37.9us    24.2us    38.1us
    512    3.29us    37.1us   142.7us    58.1us    80.7us    20.2us    30.3us
   2048    13.2us   116.6us   323.2us   130.6us   208.7us    21.1us    30.0us
   8192    52.6us   476.2us    1.36ms   853.1us    1.18ms    56.7us    77.1us
  32768   210.6us    1.89ms    5.42ms    3.40ms    4.69ms   364.4us   256.2us
```

另一头，缓存短时，结论反过来了。128个键时，按组分要20微秒左右，按头分只要12.8微秒，这时候一共也没几个键，3个block太少，读三遍也不贵。分段要切多细，第四部分在2048个键上试了一遍：

```
四、自己写的参数，fp16，一组共用键值
decode L=2048，每段几个键：
  64          17.8us
  128         21.3us
  256         33.4us
  512         59.6us
  1024       114.7us
  不分段     220.6us
```

段越短越快，每段64个键时只要17.8微秒，那时有96个block；不分段时220.6微秒。只要block不够多，decode的注意力就快不起来。

有意思的是SDPA，在decode时几乎处处比PyTorch原来的写法还慢。第三部分查了它在T4上能用哪些后端：

```
后端                     decode L=2048   prefill T=512
FLASH_ATTENTION                 不支持          不支持
EFFICIENT_ATTENTION            126.0us          47.0us
CUDNN_ATTENTION                 不支持          不支持
MATH                           211.7us         673.0us
```

其中FlashAttention和cuDNN的后端要求sm80以上，T4是sm75，用不了；SDPA实际用的是EFFICIENT_ATTENTION，它按查询来分工，decode时只有一个查询，分不开。PyTorch在T4上没有专门为decode写的注意力。

在prefill时，情形又不一样。这里比较五种写法，T个查询对T个键，带因果掩码，fp32和fp16：

```
二、prefill，T个词元，带因果掩码

float32
      T   PyTorch     第7章      SDPA    一个头      一组
    128    55.6us    51.0us    32.5us   104.0us   103.8us
    512   569.0us   360.3us   174.9us   418.3us   365.4us
   2048    8.09ms    4.66ms    1.89ms    3.15ms    2.79ms

float16
      T   PyTorch     第7章      SDPA    一个头      一组
    128    40.0us    31.9us    13.6us    90.4us   105.0us
    512   437.2us   179.7us    53.9us   423.8us   370.1us
   2048    6.48ms    1.88ms   479.2us    3.01ms    2.72ms
```

“第7章”是PyTorch原来的写法，只把softmax换成了第7章的kernel，也就是上一章引擎里的样子。2048个词元时，fp32下自己写的2.79毫秒，比第7章的4.66毫秒快，比PyTorch原来的8.09毫秒快得多；fp16下却是2.72毫秒，比第7章的1.88毫秒慢。第7章的写法里，两次矩阵乘法用的是cuBLAS，fp16下有Tensor Core；我们的写法只用了CUDA核心，fp16和fp32一样快。算一算：2048个词元、9个头、因果掩码下一半的分数，两次矩阵乘法一共约48亿次运算，2.72毫秒合每秒1.8万亿次，只有fp32峰值的两成多。SDPA用的EFFICIENT_ATTENTION有Tensor Core，fp16下479.2微秒，不到我们的五分之一。词元少时更糟，128个词元只要算18个或6个block，GPU几乎是空的，自己写的写法比谁都慢。prefill时，一个block几个查询影响不大：

```
prefill T=2048，一个block几个查询：
  32          2.88ms
  64          2.74ms
  128         2.75ms
```



## 接回引擎

先核对整个引擎：

```
生成60个词元；logits是decode第一步的，和PyTorch原来的写法比
精度     写法          和CPU fp32相同  和PyTorch相同  logits最大差
float32  PyTorch原来的           60            60     0.000e+00
float32  自己写的EXACT           60            60     1.621e-05
float32  自己写的默认            60            60     1.478e-05
float16  PyTorch原来的           60            60     0.000e+00
float16  自己写的EXACT           60            60     3.125e-02
float16  自己写的默认            33            33     3.125e-02
```

在fp32下全部相同。fp16下这一次反了过来：`EXACT`的写法60个词元全同，默认的写法在第34个词元分了叉。前几章说过，fp16下在哪里分叉几乎是运气，这一次运气落在了另一边。

再看一步decode，缓存里有128个词元：

```
PyTorch原来的：每步启动 1420 个kernel
注意力分三步：每步启动 633 个kernel
一个注意力kernel：每步启动 513 个kernel

交替量5轮（每轮每种写法各量30次取中位数）；每格是一个一个发 / CUDA Graph
轮             PyTorch原来的          注意力分三步      一个注意力kernel
1          36.68ms    7.66ms     21.47ms    2.82ms     14.12ms    2.90ms
2          37.78ms    5.00ms     21.72ms    2.82ms     14.07ms    2.90ms
3          54.15ms    8.32ms     21.70ms    2.82ms     19.41ms    2.91ms
4          37.48ms    5.01ms     21.57ms    2.81ms     13.95ms    2.91ms
5          37.16ms    6.68ms     21.59ms    2.82ms     14.16ms    2.91ms
中位数     37.48ms    6.68ms     21.59ms    2.82ms     14.12ms    2.91ms
```

每步少了120个kernel，每层4个：两次复制键值、两次矩阵乘法、一次softmax，合成了一个。一个一个发的时候，一步从21.59毫秒降到了14.12毫秒，CPU这边每层少调用了好几个PyTorch的操作，省下的比GPU上的多得多。可是录进CUDA Graph，一步反而从2.82毫秒变成了2.91毫秒。原因就在测速里：引擎默认按组分、每段256个键，缓存只有128个词元时，只有3个block，一次要20微秒左右，比原来的写法慢；按头分只要12.8微秒。缓存短时应该按头分，长时应该按组分、分段，第11章把整个引擎接起来时，按缓存的长度自动选。fp32也是一样：

```
交替量5轮（每轮每种写法各量30次取中位数）；每格是一个一个发 / CUDA Graph
轮             PyTorch原来的          注意力分三步      一个注意力kernel
1          32.37ms    7.05ms     22.08ms    3.78ms     14.28ms    3.85ms
2          45.88ms    6.85ms     21.87ms    3.78ms     14.59ms    3.85ms
3          32.76ms    5.45ms     21.86ms    3.78ms     21.47ms    3.85ms
4          32.92ms    5.45ms     21.99ms    3.78ms     14.92ms    3.85ms
5          33.29ms    5.45ms     22.37ms    3.78ms     14.42ms    3.85ms
中位数     32.92ms    5.45ms     21.99ms    3.78ms     14.59ms    3.85ms
```

最后是一次prefill，PyTorch原来的写法，注意力分三步，一个注意力kernel：

```
  词元数   PyTorch原来的    注意力分三步一个注意力kernel
     128         34.47ms         21.45ms         15.32ms
     512         34.96ms         21.63ms         24.25ms
    1024         78.75ms         39.65ms         52.88ms
  词元数   PyTorch原来的    注意力分三步一个注意力kernel
     128         32.82ms         22.66ms         17.54ms
     512         67.89ms         58.96ms         58.16ms
    1024        169.00ms        135.14ms        121.33ms
```

在128个词元时，两种精度都快了5毫秒以上，那是CPU少发了kernel；词元多了，GPU上的差别就显出来了，fp16下自己写的慢了，fp32下快了，和测速的结论一致。



## 本章小结

注意力在decode和prefill时是两个不同的问题。decode时，一个查询读整个KV缓存，用在线softmax，每个键只读一遍、分数不用存；要快，就要有足够多的block一起读，所以把长的缓存分成段，各段的结果再按在线softmax的办法合起来。GQA让三个查询头共用一次读取，但只有在block足够多时才划算；缓存短时，一个block一个头更快。32768个键时，按组分段的写法比PyTorch快五六倍，fp32下到了带宽上限的八成。

在prefill时，FlashAttention的做法是分块加在线softmax，分数从不写回显存，因果掩码下整块看不见的键直接跳过。我们只用CUDA核心写，fp32下比原来的写法快，fp16下比不过用Tensor Core的cuBLAS和SDPA。T4是sm75，PyTorch的FlashAttention后端用不了，SDPA在decode时还不如分三步的写法。

接回引擎，每步少了120个kernel，一个一个发时快了7毫秒多；录进CUDA Graph，短缓存下反而慢了一点，要按缓存长度选分工。到这里，CUDA这部分的算子都写完了，下一章把它们放在一起，看整个引擎到底快了多少，慢在哪里。
