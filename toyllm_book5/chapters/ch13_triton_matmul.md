# Triton的矩阵乘法和注意力

![cover](../aigc/ch13.webp)

上一章用Triton重写的，都是把数据读一遍、写一遍的算子，编译器几乎包办了一切。这一章轮到矩阵乘法和注意力。它们占了一步decode的大部分时间，写法也更讲究：同一份数据怎样反复使用，一块取多大，要不要分段，这些决定编译器替不了我们。

这一章先写decode时的矩阵乘向量，再写prefill时的矩阵乘矩阵，看Triton能不能用上T4的Tensor Core；然后写注意力，decode和prefill各一个版本；最后把整个引擎的kernel都换成Triton写的，和全用CUDA的比一比。

本章的代码在`code/book/ch13/`下面，新的kernel都在`triton_matmul.py`里，上一章的`triton_kernels.py`原样保留。



## 矩阵乘向量

第8章的结论是，矩阵乘向量的时间几乎全花在读矩阵上，关键是一个warp沿着一行往前读，每次读16字节。Triton版一个程序算输出的`BR`行，每次读`BC`列：

```python
@triton.jit
def gemv_kernel(x, w, out, K, BR: tl.constexpr, BC: tl.constexpr):
    r = tl.program_id(0) * BR + tl.arange(0, BR)       # 输出的BR行
    acc = tl.zeros((BR, BC), dtype=tl.float32)
    for k in range(0, K, BC):                          # 一次BC列
        c = k + tl.arange(0, BC)
        wt = tl.load(w + r[:, None] * K + c[None, :]).to(tl.float32)
        xt = tl.load(x + c).to(tl.float32)
        acc += wt * xt[None, :]                        # 先各加各的
    y = tl.sum(acc, axis=1)                            # 最后每行加成一个数
    tl.store(out + r, y.to(x.dtype.element_ty))
```

累加的方法值得看一眼。`acc`是`BR`乘`BC`的一块，循环里每个位置各加各的，不求和，等整行走完了，才用`tl.sum`把每行加成一个数。如果在循环里就求和，每走64列都要在线程之间交换一次数据。第8章的CUDA版也是这样做的：每个线程先各自累加，最后才在warp里归约一次。

速度用第8章的办法量，准备很多份权重轮流用，保证L2是冷的。这里的形状是第11章合并以后的五个，fp16下是：

```
形状                cuBLAS          CUDA版        Triton版
qkv            7.26us  152     5.84us  189     5.91us  187
o              5.41us  123     4.32us  154     4.54us  146
gate_up        17.6us  201     15.5us  228     15.6us  227
down           9.18us  193     8.29us  213     8.58us  206
lm_head       235.4us  241    223.3us  254    223.1us  254
一步合计       1.42ms          1.24ms          1.26ms
读269.0MB权重，按每秒239GB算最快1.13ms
```

一步decode的线性层加起来，cuBLAS要1.42毫秒，CUDA版1.24毫秒，Triton版1.26毫秒，后两者可以算是一样快，离1.13毫秒的上限都只差一成。瓶颈是显存带宽，两边都已经很接近它，自然分不出高下。顺便看一眼合并的效果：第8章里，合并前的形状加起来要1.43毫秒，合并以后同一个CUDA kernel只要1.24毫秒，小矩阵太小的毛病确实治好了。

块取多大，用几个warp，影响却不小。下面是一次读64列时的几种组合：

| BR | warp | `qkv` | `gate_up` | `lm_head` |
|---|---|---|---|---|
| 1 | 1 | 6.52us | 16.5us | 222.2us |
| 1 | 4 | 7.75us | 21.0us | 499.9us |
| 1 | 8 | 12.8us | 36.8us | 838.1us |
| 4 | 1 | 6.66us | 19.0us | 266.5us |
| 4 | 4 | 5.74us | 15.6us | 221.0us |
| 8 | 1 | 6.80us | 18.0us | 265.6us |
| 8 | 4 | 6.35us | 16.2us | 222.3us |
| 8 | 8 | 5.81us | 15.8us | 221.7us |

规律大致是：每个warp分到一两行时最快。行数比warp少，比如1行分给8个warp，每个线程只分到零碎的几个数，慢了将近四倍；1个warp要管4行、8行，也慢了一到两成。引擎里取8行、4个warp，不是每个形状上最快的，但都差得不多。编译器决定的是一块之内怎样分线程，块本身取得不合适，它也救不回来。



## 矩阵乘矩阵：一行`tl.dot`

第9章的CUDA版，两级分块和Tensor Core分块各写了一个kernel，光是kernel就有73行。Triton把“一小块乘一小块”做成了一个函数`tl.dot`：

```python
@triton.jit
def gemm_kernel(a, w, out, M, N, K, BM: tl.constexpr, BN: tl.constexpr,
                BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    mask = m[:, None] < M                              # 最后一块可能不满
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        at = tl.load(a + m[:, None] * K + k[None, :], mask=mask, other=0.0)
        wt = tl.load(w + n[:, None] * K + k[None, :])
        acc += tl.dot(at, tl.trans(wt))                # (BM, BK)乘(BK, BN)
    o = out + m[:, None] * N + n[None, :]
    tl.store(o, acc.to(a.dtype.element_ty), mask=mask)
```

一个程序算输出的`BM`乘`BN`的一块。每次循环从两个矩阵里各读一小块，`tl.trans`把权重转置过来，`tl.dot`乘出来，累加到`acc`里。最外层的分块还是由我们来做，和第9章的第一级分块一模一样；块里的事情，包括数据放在寄存器还是共享内存、每个线程算哪几个、用不用Tensor Core，都交给`tl.dot`。



## `tl.dot`没有用上Tensor Core

写起来这么短，跑起来怎么样？先不量时间，像上一章那样打开PTX，看`tl.dot`编译成了什么。`dot.py`的第一部分数了三类指令：

```
  float16  Tensor Core 0 条，浮点乘加 256 条，共享内存读写 122 条
  float32  Tensor Core 0 条，浮点乘加 256 条，共享内存读写 114 条
```

不论fp16还是fp32，Tensor Core的指令都是0条，全是普通的浮点乘加。Triton目前只给sm80（A100那一代）以后的GPU生成Tensor Core指令，T4是sm75，硬件里有Tensor Core，编译器却不会用，只好退回到CUDA核心。

那么在CUDA核心上，它能有多快？这就要看块的大小了。`dot.py`的第二部分用2048的方阵，把`BM`、`BN`、`BK`和warp的个数逐个组合试了一遍，单位是TFLOPS：

```
BM x BN       BK16,4w   BK16,8w   BK32,4w   BK32,8w   BK64,4w   BK64,8w
16 x 16          0.35      0.39      0.43      0.23      0.42      0.24
32 x 32          0.75      0.41      0.79      0.44      0.74      0.42
32 x 64          0.88      0.70      0.87      0.77      0.80      0.69
64 x 64          1.59      0.90      1.05      0.87      0.13      0.83
128 x 64         0.48      1.65      0.07      1.20      0.08      0.13
```

画成图更清楚，颜色是每次乘几列，浅色是8个warp：

<img src="../images/ch13/dot.png" alt="dot" width="680" />

同一段代码，只是换了几个数字，最慢的0.07，最快的1.65，差了二十多倍。块小的时候，数据重复使用的次数少，从显存读得多；块变大，速度就上去了。可是大到一定程度又突然掉下来，64乘64的块，`BK`从32加到64，就从1.05跌到0.13。很可能是一个程序要同时放在寄存器里的数太多，放不下的被编译器挪到了显存里，来回搬动比计算还慢。这时把warp加到8个，寄存器多了一倍，速度就回来了一些。



## 让autotune来挑

这么多组合，靠人一个一个试太麻烦，而且换一张卡、换一种形状，最好的组合就不一样。Triton提供了`triton.autotune`：给它一串候选的配置，第一次遇到新的形状时，它把每一种都编译、试跑一遍，记下最快的，以后一直用它。

```python
# 让Triton自己挑：第一次遇到新的(M, N, K)时，每种配置都编译、试跑一遍，
# 记下最快的一种，以后一直用它
CONFIGS = [triton.Config({"BM": bm, "BN": bn, "BK": bk}, num_warps=nw)
           for bm, bn in ((32, 32), (32, 64), (64, 64))
           for bk in (32, 64) for nw in (4, 8)]
gemm_tuned_kernel = triton.autotune(configs=CONFIGS,
                                    key=["M", "N", "K"])(gemm_kernel)
```

参数`key`列出哪几个参数变了要重新挑，这里是三个维度的大小。用autotune的结果，和cuBLAS、第9章的CUDA版比，单位还是TFLOPS：

```
                   cuBLAS   CUDA版   Triton  挑一次用了
float16 1024        34.66    15.72     1.20       1.8s
float16 2048        42.79    17.33     0.96       4.1s
float32 1024         5.89     3.50     1.52       7.1s
float32 2048         6.31     3.40     1.45       3.1s
```

先看fp32。这时谁都用不上Tensor Core，比的是CUDA核心上的分块。Triton版1.5左右，第9章手写的两级分块3.4到3.5，快了一倍多，cuBLAS有6左右。手写的那一版，每个线程在寄存器里算4乘4的一小块，数据怎样重复使用是精心安排过的；`tl.dot`在没有Tensor Core时的写法只是一条退路，看来没有下这么大的功夫。再看fp16，差距就悬殊了：Triton版1点左右，我们用Tensor Core的CUDA版17，cuBLAS超过40。

另外，autotune四次都挑中了64乘64、`BK`取32，可是前面那张表里，`BK`取16时更快，有1.59。它没有挑，是因为候选的名单里根本没有16。autotune只会在给它的配置里挑，名单还是要人来列，这也是我们写它之前就得有个大概判断的地方。

所以这一章在prefill上的结论和第9章一样：线性层继续交给cuBLAS，引擎里的`"gemm"`仍然放在`PYTORCH_OPS`里。换成A100以后的GPU，`tl.dot`会用上Tensor Core，结论就会不同，这里没有这样的卡，没法量。



## 注意力，decode

第10章和第11章试出来，fp16下最好的分法是一个block算一个头、一段64个键，算完再由另一个kernel把各段合起来。Triton版直接照这个分法写，一段正好是一块，连循环都不需要：

```python
@triton.jit
def attn_part_kernel(q, k, v, part, Lp, L, S, ks, vs, group, scale,
                     LEN_IN_MEM: tl.constexpr, LOW: tl.constexpr,
                     BL: tl.constexpr, DIM: tl.constexpr):
    h, seg = tl.program_id(0), tl.program_id(1)        # 第几个头，第几段
    if LEN_IN_MEM:
        n = tl.load(Lp)                                # 长度从显存里读
    else:
        n = L
    d = tl.arange(0, DIM)
    j = seg * BL + tl.arange(0, BL)                    # 这一段的键
    see = j < n
    addr = j[:, None] * DIM + d[None, :]
    g = h // group                                     # 共用第几组键值
    qt = tl.load(q + h * DIM + d).to(tl.float32) * scale
    kt = tl.load(k + g * ks + addr, mask=see[:, None], other=0.0)
    z = tl.sum(kt.to(tl.float32) * qt[None, :], axis=1)         # (BL,)
    z = tl.where(see, z, LOW)
    m = tl.max(z, axis=0)
    p = tl.where(see, tl.exp(z - m), 0.0)
    vt = tl.load(v + g * vs + addr, mask=see[:, None], other=0.0)
    o = tl.sum(vt.to(tl.float32) * p[:, None], axis=0)          # (DIM,)
    dst = part + (h * S + seg) * (DIM + 2)
    tl.store(dst, m)
    tl.store(dst + 1, tl.sum(p, axis=0))
    tl.store(dst + 2 + d, o)
```

从`qt`往下读，几乎就是注意力的公式：读键，和查询做内积得到分数，减去最大值求指数，读值，加权求和。最后把这一段的最大值、指数的和、加权和写进`part`。中间有几处值得留意：

* **两个方向的求和：** 键和值都是64个键乘64维的一块。算分数时沿着维度那个方向求和，每个键得到一个数；算输出时沿着键的方向求和，每一维得到一个数。CUDA版里，这两步的线程安排完全不同，这里只是`axis=1`和`axis=0`的区别。
* **长度从哪里来：** 录进CUDA Graph时，缓存的长度要从显存里读，和第11章一样。`LEN_IN_MEM`是编译期常量，编译时就知道走哪一支，另一支根本不会出现在编译结果里，所以这个`if`没有代价。
* **看不见的键：** 超出长度的键，分数换成一个很小的数，概率强制为0。整段都超出时，指数的和是0，合并的时候就不起作用。

合并的kernel把各段读进来，统一到同一个最大值，再加起来，思路和第10章的一样：

```python
@triton.jit
def attn_merge_kernel(part, out, S, LOW: tl.constexpr, BS: tl.constexpr,
                      DIM: tl.constexpr):
    h = tl.program_id(0)
    d = tl.arange(0, DIM)
    i = tl.arange(0, BS)                               # 各段一次读进来
    ok = i < S
    src = part + (h * S + i) * (DIM + 2)
    m = tl.load(src, mask=ok, other=LOW)
    s = tl.load(src + 1, mask=ok, other=0.0)
    o = tl.load(src[:, None] + 2 + d[None, :], mask=ok[:, None], other=0.0)
    f = tl.exp(m - tl.max(m, axis=0))                  # 统一到同一个最大值
    y = tl.sum(o * f[:, None], axis=0) / tl.sum(s * f, axis=0)
    tl.store(out + h * DIM + d, y.to(out.dtype.element_ty))
```

速度怎么样？CUDA版也取同样的分法，一个头、每段64个键，“上限”是把键和值各读一遍的时间，fp16下是：

```
      L      上限   PyTorch      SDPA    CUDA版  Triton版
    128    0.41us    19.1us    13.1us    7.45us    3.55us
    512    1.65us    67.1us    92.0us    19.5us    11.4us
   2048    6.58us   172.5us   325.9us    35.7us    14.8us
   8192    26.3us   338.9us   899.9us    55.2us    30.8us
```

从128到8192个键，Triton版每一行都比CUDA版快。不过这张表不能看得太细：同样的CUDA kernel、同样2048个键，第11章量到的是14.2微秒，这里却是35.7微秒，几微秒到几十微秒的测量，两次之间差一倍以上并不少见。能确定的是，Triton版不比手写的慢，而且两者都远远快过PyTorch原来的写法和SDPA。到底快了多少，要放进引擎里看。



## 注意力，prefill

到了prefill，查询也有很多个，用第10章的FlashAttention：一个程序算一个头的`BQ`个查询，一块一块地走过所有的键，边走边做在线softmax：

```python
@triton.jit
def attn_prefill_kernel(q, k, v, out, T, L, ks, vs, group, scale,
                        LOW: tl.constexpr, BQ: tl.constexpr,
                        BL: tl.constexpr, DIM: tl.constexpr):
    h = tl.program_id(0)
    t = tl.program_id(1) * BQ + tl.arange(0, BQ)       # 这一块查询
    d = tl.arange(0, DIM)
    row = t[:, None] < T
    qa = (h * T + t[:, None]) * DIM + d[None, :]
    qt = tl.load(q + qa, mask=row, other=0.0).to(tl.float32) * scale
    see = L - T + t + 1                                # 各能看到几个键
    end = tl.minimum(L, L - T + (tl.program_id(1) + 1) * BQ)
    g = h // group
    m = tl.full((BQ,), LOW, tl.float32)
    s = tl.zeros((BQ,), tl.float32)
    o = tl.zeros((BQ, DIM), tl.float32)
    for start in range(0, end, BL):                    # 看不见的键不用算
        j = start + tl.arange(0, BL)
        addr = j[:, None] * DIM + d[None, :]
        kt = tl.load(k + g * ks + addr, mask=j[:, None] < L, other=0.0)
        vt = tl.load(v + g * vs + addr, mask=j[:, None] < L, other=0.0)
        z = tl.dot(qt, tl.trans(kt.to(tl.float32)))             # (BQ, BL)
        z = tl.where(j[None, :] < see[:, None], z, LOW)
        m_new = tl.maximum(m, tl.max(z, axis=1))
        p = tl.exp(z - m_new[:, None])                 # 看不见的是0
        f = tl.exp(m - m_new)
        s = s * f + tl.sum(p, axis=1)
        o = o * f[:, None] + tl.dot(p, vt.to(tl.float32))       # (BQ, 64)
        m = m_new
    y = o / s[:, None]
    tl.store(out + qa, y.to(q.dtype.element_ty), mask=row)
```

第10章的CUDA版，为了把键和值放进共享内存、让每个线程守着一个查询，写了五十多行。这里分数是一次`tl.dot`，加权求和又是一次`tl.dot`，中间的在线softmax和上一章的几乎相同，只是从一行变成了`BQ`行。因果掩码也很自然：循环只走到这一块查询能看到的最后一个键，对角线上的那几块，再用`tl.where`遮掉各自看不见的键。

可惜它也要靠`tl.dot`，在T4上用不了Tensor Core。fp16下是：

```
      T   PyTorch      SDPA    CUDA版  Triton版
    128    39.7us    13.9us   107.2us    32.3us
    512   425.5us    47.1us   416.7us   325.9us
   2048    6.48ms   413.5us    2.68ms    4.39ms
```

提示词短的时候，Triton版比CUDA版快得多，128个词元时是32.3微秒对107.2微秒。长到2048个词元，计算成了瓶颈，Triton版要4.39毫秒，比CUDA版的2.68毫秒慢，SDPA用上了Tensor Core，只要0.41毫秒，快了十倍。fp32下也是短的快、长的慢：

```
      T   PyTorch      SDPA    CUDA版  Triton版
    128    46.3us    27.6us   104.0us    28.0us
    512   533.1us   179.4us   406.7us   315.0us
   2048    8.07ms    1.88ms    2.78ms    3.91ms
```



## 核对

用第0层真实的输入核对，办法和前几章一样，以fp64为准比平均误差。fp16下是：

```
Triton版                  总数     ≠PyTorch   PyTorch    CUDA版    Triton
qkv，1个词元               960            3  1.36e-04  1.36e-04  1.36e-04
o，1个词元                 576            0  5.50e-06  5.50e-06  5.50e-06
gate_up，1个词元         3,072            5  3.19e-05  3.19e-05  3.19e-05
down，1个词元              576            0  1.18e-04  1.18e-04  1.18e-04
lm_head，1个词元        49,152           13  2.14e-03  2.14e-03  2.14e-03
qkv，128个词元         122,880          114  1.21e-04  1.21e-04  1.21e-04
o，128个词元            73,728          138  5.75e-06  5.75e-06  5.75e-06
gate_up，128个词元     393,216        1,858  4.47e-05  4.47e-05  4.47e-05
down，128个词元         73,728       26,288  2.39e-04  1.76e-04  1.76e-04
lm_head，128个词元   6,291,456       52,160  9.95e-04  9.95e-04  9.95e-04
qkv，9个词元             8,640           14  1.21e-04  1.21e-04  1.21e-04
注意力，128个词元       73,728       35,426  3.24e-06  1.67e-06  1.67e-06
注意力，1个词元            576          303  4.09e-06  1.73e-06  1.73e-06
```

两种自己写的，误差处处相同，注意力比PyTorch原来的写法准一倍，因为中间的分数和概率没有舍入成fp16，这在第10章见过。把长度放进显存的那种写法，和直接传长度的逐位相同。fp32下，decode时的矩阵乘向量，Triton版的误差比CUDA版还略小一点；prefill时的矩阵乘矩阵，两者的误差一样，比cuBLAS大一倍左右，也和第9章看到的一致。



## 全用Triton的引擎

现在把`TRITON_OPS`全部打开。一步decode里，除了取嵌入和写缓存这两个PyTorch自己的操作，其余的kernel都是Triton写的。先看生成的文字：

```
精度     写法              和CPU fp32相同  和PyTorch相同  logits最大差
float32  PyTorch原来的                60            60     0.000e+00
float32  全用CUDA                     60            60     1.526e-05
float32  全用Triton                   60            60     2.098e-05
float32  Triton，CUDA Graph           60            60             -
float16  PyTorch原来的                60            60     0.000e+00
float16  全用CUDA                     60            60     2.344e-02
float16  全用Triton                   60            60     3.906e-02
float16  Triton，CUDA Graph           60            60             -
```

四种写法都是60个词元全部相同。再看一步decode的时间，`step.py`交替着量四种写法，各取5轮的中位数，缓存里有128个词元时是：

| 写法 | 每步kernel（fp16） | fp16一个一个发 | fp16 CUDA Graph | fp32一个一个发 | fp32 CUDA Graph |
|---|---|---|---|---|---|
| PyTorch原来的 | 1,420 | 39.02ms | 7.08ms | 33.27ms | 5.46ms |
| 全用CUDA | 363 | 11.96ms | 2.43ms | 12.08ms | 3.40ms |
| 第12章，部分用Triton | 363 | 19.32ms | 2.31ms | 19.02ms | 3.28ms |
| 全用Triton | 393 | 20.59ms | 1.98ms | 20.23ms | 2.99ms |

在CUDA Graph里，全用Triton的引擎是最快的，fp16下1.98毫秒，第一次低于2毫秒，比全用CUDA快了将近两成。五轮量下来，每一轮都在1.98到2.01毫秒之间，很稳；倒是PyTorch那一行这次抖动很大，五轮从5.01到9.37毫秒都有，不必当真。和第12章的相比，这次换掉的是矩阵乘向量和注意力，矩阵乘向量两边一样快，所以省下的0.33毫秒，主要来自注意力，30层，平均每层11微秒。这里面有一部分是分法的功劳：全用CUDA的引擎，缓存短于256个词元时注意力不分段，第11章已经说过那不是最好的选择。Triton版一开始就用了更好的分法，虽然因此每层多了一个合并的kernel，还是划算。

缓存里有1024个词元时，fp16下从2.49毫秒降到2.13毫秒，fp32下从3.50毫秒降到3.19毫秒，也是一样的趋势。

一个一个发的时候，全用Triton要20毫秒左右，比全用CUDA慢了8毫秒多，原因上一章说过，是CPU启动Triton的kernel更贵。有意思的是，从第12章到这一章，Triton的kernel从151个增加到332个，时间却只多了1毫秒多。这说明多出来的开销，并不是每个kernel平均分摊的，究竟花在哪里，这里没有查清。

最后量真正的生成速度。从9个词元的提示词开始，生成201个词元，fp16下是：

```
写法                  prefill      每个词元     每秒词元   上限的几倍
PyTorch原来的          54.83ms    29.312ms          34        25.6
CUDA                   13.17ms    10.235ms          98         8.9
Triton                 18.63ms    17.443ms          57        15.2
CUDA，CUDA Graph       63.46ms     2.466ms         405         2.2
Triton，CUDA Graph     85.81ms     2.257ms         443         2.0
```

不用CUDA Graph，Triton版每秒只有57个词元，比CUDA版的98个少得多；用上CUDA Graph，每秒443个，是最快的，比第1章的写法快了13倍，离第3章算出的上限还有2倍。fp32下也是同样的次序，每秒310个：

```
写法                  prefill      每个词元     每秒词元   上限的几倍
PyTorch原来的          34.57ms    28.887ms          35        12.6
CUDA                   14.25ms    11.786ms          85         5.1
Triton                 19.56ms    18.346ms          55         8.0
CUDA，CUDA Graph       51.38ms     3.520ms         284         1.5
Triton，CUDA Graph     87.89ms     3.222ms         310         1.4
```



## 少写了多少代码

这一章的三类算子，两边各有多少行，数法和上一章一样，CUDA版只数引擎里用得上的kernel：

```
                 CUDA kernel    CUDA调用  Triton kernel  Triton调用
gemv                      20          45             11           7
gemm                      73          67             14          13
attention                126          86             71          21
合计                     219         198             96          41
```

合起来，kernel从219行变成96行，调用的部分从198行变成41行。加上上一章的，整个引擎的kernel和调用代码，从800多行变成不到300行。省得最多的是矩阵乘矩阵，73行变成14行，可是它偏偏也是在T4上慢得最厉害的一个。注意力从126行变成71行，省得没那么多，因为分块、分段、掩码、在线softmax，这些算法上的东西一样都少不了。



## 别人怎么写

在Triton的官方教程里，有一篇就是FlashAttention，结构和这一章的prefill版本一样，循环里两次`tl.dot`夹一个在线softmax，另外还写了反向传播，也会按GPU的型号选择不同的块大小。

注意力的变种很多：滑动窗口、ALiBi、各种掩码，每一种都手写一个kernel太费事。PyTorch的FlexAttention（arXiv:2412.05496）换了一个办法：用户只写一个小函数，说明每个分数要怎样修改、哪些位置要遮掉，PyTorch把它填进一个事先写好的Triton模板，编译出融合的kernel。这一章的kernel里，可以变的也就是那一两行，其余的骨架都是固定的，这正是模板行得通的原因。



## 本章小结

用Triton写矩阵乘向量和注意力的decode，代码不到CUDA版的一半，速度不输手写的。全用Triton的引擎，录进CUDA Graph，fp16下一步decode只要1.98毫秒，每秒生成443个词元，是到目前为止最快的一版。

矩阵乘矩阵是另一回事。`tl.dot`写起来只有一行，但在T4上用不了Tensor Core，最快也只有1.65TFLOPS，cuBLAS有42.79。用更高层的工具，就要接受它的边界：编译器不支持的硬件功能，写得再好也用不上，而CUDA C++里还可以自己动手。

块的大小仍然是要由人来定的。同一段代码，块取得好不好，能差二十多倍。autotune可以替我们试，但只在我们给的名单里试。

到这里，每个kernel都是我们亲手写的，只是写法从线程换成了块。下一章再往后退一步，一个kernel也不写，只给第1章的引擎加一句`torch.compile`，看PyTorch的编译器自己会写出什么样的kernel，又会把哪些算子融合在一起。
