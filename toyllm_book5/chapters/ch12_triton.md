# Triton入门

![cover](../aigc/ch12.webp)

> IBM PC 5150（1981）：确立了开放标准与模块化扩展插槽的个人电脑生态，为独立显卡的诞生铺平了道路。

第二部分用CUDA C++把引擎里的算子写了一遍。每写一个，都要先决定哪个线程算哪个数，再操心相邻线程读的数据相不相邻、线程之间怎样通过共享内存合作。这些决定很多都有固定的套路，既然是套路，就可以交给编译器。

这样的编译器里，用得最多的是Triton。它用Python的语法写kernel，由编译器负责线程那一层的事情，现在很多训练和推理框架里的自定义kernel都是用它写的。这一章用Triton把SiLU、RoPE、RMSNorm和softmax再写一遍，和CUDA版逐个比：代码少了多少，速度差多少，编译器到底替我们做了什么。矩阵乘法和注意力留到下一章。

本章的代码在`code/book/ch12/`下面，Triton写的kernel都在`triton_kernels.py`里。



## 从线程到块

写CUDA的kernel，写的是**一个线程**做什么：算出自己的编号，读一个数，算完写回去。Triton的kernel，写的是**一个程序**（program）做什么，一个程序处理的不是一个数，而是一整块数。

<img src="../images/ch12/grain.png" alt="grain" width="662" />

图里同样是16个数。CUDA的代码里，每个线程用`blockIdx`和`threadIdx`算出自己管哪一个；Triton的代码里，程序0管前8个，程序1管后8个，变量`i`本身就是8个编号组成的向量，读、算、写都是对整个向量做的。至于一块里的8个数由几个线程算、每个线程算哪几个，代码里没有写，由编译器决定。一个程序最后对应一个CUDA的block，但写代码的人不需要知道它里面的样子。

下面是第一个Triton kernel，和第4章的第一个CUDA kernel做同样的事，算SiLU：

```python
@triton.jit
def silu_kernel(x, out, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < n                                  # 多出来的元素不读也不写
    v = tl.load(x + i, mask=mask, other=0.0)
    tl.store(out + i, v / (1.0 + tl.exp(-v)), mask=mask)
```

逐行看一遍：

* **装饰器：** `@triton.jit`表示这个函数不是普通的Python函数，第一次调用时会被编译成GPU代码。函数体只是借用了Python的语法，里面能用的只有四则运算、循环和`tl`（即`triton.language`）里的函数。
* **编号：** `tl.program_id(0)`是第几个程序，相当于CUDA的`blockIdx.x`；`tl.arange(0, BLOCK)`是0到`BLOCK - 1`的向量。两者合起来，就是这个程序负责的那一块数的编号。
* **掩码：** 最后一块可能不满，`mask`标出哪些编号是有效的，无效的位置不读也不写。这相当于CUDA版里的`if (i < n)`。
* **编译期常量：** `BLOCK`标了`tl.constexpr`，编译时就要知道它的值，因为编译器要靠它安排线程和寄存器。它必须是2的幂。

启动的写法也不一样，方括号里是程序的个数，圆括号里是参数：

```python
def silu(x, block=1024, num_warps=4):
    x = x.contiguous()
    out, n = torch.empty_like(x), x.numel()
    silu_kernel[(triton.cdiv(n, block),)](x, out, n, BLOCK=block,
                                          num_warps=num_warps)
    return out
```

参数`num_warps`是每个程序用几个warp，这是少数留给我们决定的硬件细节，编译器按它把一块数分给各个线程。输入输出直接传PyTorch的张量，kernel里拿到的是它们的地址，精度也由编译器从张量上读出来，不用像CUDA版那样为每种精度写一个分支。

为了看清谁处理哪个数，`first_triton.py`让每个程序把自己的编号写下来，和第4章的`whoami`一样。接着它把`silu`和PyTorch比，再量编译的时间：

```
triton 3.8.0
一、10个数，每块4个，启动3个程序
第几个数         0  1  2  3  4  5  6  7  8  9
程序             0  0  0  0  1  1  1  1  2  2
块里的位置       0  1  2  3  0  1  2  3  0  1

二、silu，1,000,003个数，和F.silu不同的有346,659个，最多差7.15e-07

三、调用一次要多久（含编译，等GPU算完）
silu，每块512个，第一次          54.02ms
silu，每块512个，第二次           0.20ms
silu，每块256个，第一次          45.99ms
silu_mul，fp32，第一次           60.22ms
silu_mul，fp16，第一次           61.68ms
silu_mul，fp16，第二次            0.24ms
```

一共10个数，每块4个，启动了3个程序，最后一个程序只有两个有效的数。`silu`的结果和PyTorch有三分之一不同，最多差 $7 \times 10^{-7}$ ，原因到后面打开汇编时再看。

编译一个kernel只要五六十毫秒，而第4章用`load_inline`编译几个很小的CUDA kernel，用了一分半钟，主要花在PyTorch的头文件上，Triton不需要它们。所以Triton可以在运行时才编译，换一个块大小、换一种精度，都当场再编译一份，同样的情况下次直接用编译好的。



## 二维的块：RoPE

一块数不一定是一维的。RoPE要处理很多行，每行32对，一个程序就拿一个头的16行，合起来是16乘32的一块：

```python
@triton.jit
def rope_kernel(x, cos, sin, out, T, sh, st, BT: tl.constexpr,
                HALF: tl.constexpr):
    h = tl.program_id(0)                          # 一个程序算一个头的BT行
    t = tl.program_id(1) * BT + tl.arange(0, BT)
    j = tl.arange(0, HALF)
    t, j = t[:, None], j[None, :]                 # 合起来是(BT, HALF)的一块
    mask = t < T
    xa = x + h * sh + t * st + j                  # 前32维的地址
    a = tl.load(xa, mask=mask, other=0.0)
    b = tl.load(xa + HALF, mask=mask, other=0.0)
    c = tl.load(cos + t * 2 * HALF + j, mask=mask, other=0.0).to(tl.float32)
    s = tl.load(sin + t * 2 * HALF + j, mask=mask, other=0.0).to(tl.float32)
    a32, b32 = a.to(tl.float32), b.to(tl.float32)
    o = out + (h * T + t) * 2 * HALF + j
    tl.store(o, (a32 * c - b32 * s).to(a.dtype), mask=mask)
    tl.store(o + HALF, (b32 * c + a32 * s).to(a.dtype), mask=mask)
```

关键在中间那一行：`t[:, None]`和`j[None, :]`，和NumPy、PyTorch的广播一样，一个是列，一个是行，加在一起就成了一张二维的地址表。`sh`和`st`是输入在头和词元两个方向上的步长，转置过来的视图也能直接读。旋转的那两行，就是第5章的公式，几乎原样写了出来。



## 归约只要一行：RMSNorm

第6章为了把576个数加成一个，写了三种分工，用到了共享内存、`__syncthreads()`和warp里的shuffle。在Triton里，归约是一个函数：

```python
@triton.jit
def rms_norm_kernel(x, w, out, D, inv_D, eps, BLOCK: tl.constexpr):
    r = tl.program_id(0)                          # 一个程序算一行
    i = tl.arange(0, BLOCK)
    mask = i < D
    v = tl.load(x + r * D + i, mask=mask, other=0.0)
    v32 = v.to(tl.float32)
    scale = tl.rsqrt(tl.sum(v32 * v32, axis=0) * inv_D + eps)
    n = (v32 * scale).to(v.dtype).to(tl.float32)  # 和transformers一样舍入
    g = tl.load(w + i, mask=mask, other=0.0).to(tl.float32)
    tl.store(out + r * D + i, (n * g).to(v.dtype), mask=mask)
```

一个程序算一行，求平方和就是`tl.sum(v32 * v32, axis=0)`，和PyTorch的写法没有两样。576不是2的幂，所以块取1024，多出来的位置用掩码盖住，读进来的是0，不影响求和。线程之间怎样交换、在哪里同步，代码里完全看不到。



## softmax：一块装得下，和装不下

有了`tl.sum`和`tl.max`，softmax也很短。把一整行分数放进一块，读一遍，剩下的都在寄存器里做：

```python
# 整行放进一块：读一遍，剩下的都在寄存器里做
@triton.jit
def softmax_kernel(x, out, T, L, scale, LOW: tl.constexpr,
                   BLOCK: tl.constexpr):
    r = tl.program_id(0)
    see = L - T + r % T + 1                       # 因果掩码：能看到几个键
    i = tl.arange(0, BLOCK)
    v = tl.load(x + r * L + i, mask=i < see, other=0.0)
    z = tl.where(i < see, v.to(tl.float32) * scale, LOW)
    e = tl.exp(z - tl.max(z, axis=0))
    e = tl.where(i < see, e, 0.0)
    p = e / tl.sum(e, axis=0)
    tl.store(out + r * L + i, p.to(v.dtype), mask=i < L)
```

第7章的CUDA版，三遍的写法要把一行读三次，因为寄存器放不下。这里只读一次，代价是块的大小要跟着一行的长度走，长度每跨过一个2的幂就要重新编译一份，行越长占的寄存器也越多。

另一种写法把一行分成很多块，用循环一块一块地走，也就是第7章的在线softmax：

```python
@triton.jit
def softmax_online_kernel(x, out, T, L, scale, LOW: tl.constexpr,
                          BLOCK: tl.constexpr):
    r = tl.program_id(0)
    see = L - T + r % T + 1
    m = tl.full((BLOCK,), LOW, tl.float32)
    s = tl.zeros((BLOCK,), tl.float32)
    for start in range(0, see, BLOCK):
        i = start + tl.arange(0, BLOCK)
        v = tl.load(x + r * L + i, mask=i < see, other=0.0)
        z = tl.where(i < see, v.to(tl.float32) * scale, LOW)
        m_new = tl.maximum(m, z)
        e = tl.where(i < see, tl.exp(z - m_new), 0.0)
        s = s * tl.exp(m - m_new) + e
        m = m_new
    top = tl.max(m, axis=0)
    total = tl.sum(s * tl.exp(m - top), axis=0)
    for start in range(0, L, BLOCK):
        i = start + tl.arange(0, BLOCK)
        v = tl.load(x + r * L + i, mask=i < see, other=0.0)
        e = tl.exp(v.to(tl.float32) * scale - top) / total
        p = tl.where(i < see, e, 0.0)
        tl.store(out + r * L + i, p.to(v.dtype), mask=i < L)
```

这里的`m`和`s`都是长度为`BLOCK`的向量，块里每个位置各记各的最大值和指数和，循环走完再用`tl.max`和`tl.sum`合起来。第7章的CUDA版，是每个线程各记各的，思路完全一样，只是“线程”换成了“块里的位置”。



## 少写了多少代码

数一数两边的代码。`count_lines.py`把每个算子分成两部分：kernel本身，和从Python调用它要写的那些代码，空行和注释不算：

```
                 CUDA kernel    CUDA调用  Triton kernel  Triton调用
silu                       7          13              6           6
silu_mul                  11          33              9           6
silu_mul_cat              11          25             10           7
rope                      27          43             17           9
rms_norm                  25          44             11           8
add_rms_norm              24          32             14           8
softmax                   61          31             23          11
合计                     166         221             90          55
```

合起来，CUDA版387行，Triton版145行。kernel本身少了将近一半，省得最多的是有归约的RMSNorm和softmax，像SiLU这样逐元素的几乎没有少。softmax的CUDA版里还带着三遍的写法，所以那一行对CUDA不太公平。差得更多的是调用的部分，221行对55行：CUDA版要声明C++函数、检查参数、按精度分派，Triton都不用。



## 在CPU上调试

写CUDA kernel时，出了错很难查，一个kernel里同时有几万个线程，也没法在普通的机器上跑。Triton有一个解释模式，设一个环境变量`TRITON_INTERPRET=1`，kernel就不编译了，由Python在CPU上一个程序接一个程序地执行，不需要显卡，还可以直接在kernel里`print`：

```python
@triton.jit
def peek_kernel(x, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, mask=i < n, other=0.0)
    print("i =", i)
    print("v =", v)
```

输入是6个数，每块4个，启动两个程序，`debug_cpu.py`打印出来的是：

```
i = [0 1 2 3]
v = [ 0. 10. 20. 30.]
i = [4 5 6 7]
v = [40. 50.  0.  0.]
```

第二个程序的编号6和7超出了范围，被掩码盖住，读到的是0。掩码写错、下标算错，这样一看就清楚了。这个脚本还把这一章的kernel都在CPU上和PyTorch核对了一遍，差别都在舍入的范围以内。要注意的是，解释模式只能查对错：它用NumPy来算，速度没有意义，最后一位的舍入也和GPU上不一定相同。



## 核对

回到GPU上，`check_triton.py`把Triton版和PyTorch、CUDA版一起比。三列误差依次是PyTorch、CUDA版、Triton版，以fp64的结果为准。fp16下是：

| 算子 | 总数 | 和PyTorch不同 | 和CUDA版不同 | PyTorch误差 | CUDA版误差 | Triton版误差 |
|---|---|---|---|---|---|---|
| `silu_mul`，1行 | 1,536 | 412 | 0 | 7.48e-05 | 5.77e-05 | 5.77e-05 |
| `silu_mul_cat`，1行 | 1,536 | 412 | 0 | 7.48e-05 | 5.77e-05 | 5.77e-05 |
| `silu_mul`，128行 | 196,608 | 51,920 | 10 | 7.59e-05 | 5.57e-05 | 5.57e-05 |
| `silu_mul_cat`，128行 | 196,608 | 51,920 | 10 | 7.59e-05 | 5.57e-05 | 5.57e-05 |
| `rope`，1个词元 | 576 | 145 | 0 | 1.81e-04 | 1.41e-04 | 1.41e-04 |
| `rope`，128个词元 | 73,728 | 16,500 | 0 | 1.82e-04 | 1.39e-04 | 1.39e-04 |
| `rms_norm`，1行 | 576 | 0 | 0 | 1.97e-04 | 1.97e-04 | 1.97e-04 |
| `add_rms_norm`，1行 | 576 | 0 | 0 | 1.82e-04 | 1.82e-04 | 1.82e-04 |
| `rms_norm`，128行 | 73,728 | 2 | 0 | 1.91e-04 | 1.91e-04 | 1.91e-04 |
| `add_rms_norm`，128行 | 73,728 | 3 | 4 | 1.91e-04 | 1.91e-04 | 1.91e-04 |
| softmax整行一块，(1, 129) | 1,161 | 1 | 1 | 1.41e-06 | 1.41e-06 | 1.41e-06 |
| softmax在线，(1, 129) | 1,161 | 1 | 1 | 1.41e-06 | 1.41e-06 | 1.41e-06 |
| softmax整行一块，(128, 128) | 147,456 | 3 | 5 | 1.36e-06 | 1.36e-06 | 1.36e-06 |
| softmax在线，(128, 128) | 147,456 | 5 | 7 | 1.36e-06 | 1.36e-06 | 1.36e-06 |

在fp16下，Triton版和CUDA版几乎处处相同，19万多个数里最多差十来个，误差也一样。中间都是用fp32算的，那一点点差别，在最后舍入成fp16时基本都消失了。fp32没有这一步，差别就露出来了：

| 算子 | 总数 | 和PyTorch不同 | 和CUDA版不同 | PyTorch误差 | CUDA版误差 | Triton版误差 |
|---|---|---|---|---|---|---|
| `silu_mul`，1行 | 1,536 | 477 | 477 | 1.22e-08 | 1.22e-08 | 1.48e-08 |
| `silu_mul_cat`，1行 | 1,536 | 477 | 477 | 1.22e-08 | 1.22e-08 | 1.48e-08 |
| `silu_mul`，128行 | 196,608 | 61,343 | 61,343 | 1.24e-08 | 1.24e-08 | 1.44e-08 |
| `silu_mul_cat`，128行 | 196,608 | 61,343 | 61,343 | 1.24e-08 | 1.24e-08 | 1.44e-08 |
| `rope`，1个词元 | 576 | 141 | 86 | 2.22e-08 | 1.94e-08 | 1.84e-08 |
| `rope`，128个词元 | 73,728 | 18,450 | 10,774 | 2.40e-08 | 2.06e-08 | 1.92e-08 |
| `rms_norm`，1行 | 576 | 0 | 0 | 3.28e-08 | 3.28e-08 | 3.28e-08 |
| `add_rms_norm`，1行 | 576 | 483 | 483 | 2.65e-08 | 2.65e-08 | 5.17e-08 |
| `rms_norm`，128行 | 73,728 | 13,315 | 11,285 | 3.63e-08 | 3.45e-08 | 3.50e-08 |
| `add_rms_norm`，128行 | 73,728 | 15,487 | 10,149 | 4.03e-08 | 3.79e-08 | 3.63e-08 |
| softmax整行一块，(1, 129) | 1,161 | 822 | 780 | 4.18e-10 | 4.52e-10 | 5.83e-10 |
| softmax在线，(1, 129) | 1,161 | 822 | 780 | 4.18e-10 | 4.52e-10 | 5.83e-10 |
| softmax整行一块，(128, 128) | 147,456 | 49,076 | 47,724 | 4.40e-10 | 4.41e-10 | 5.20e-10 |
| softmax在线，(128, 128) | 147,456 | 49,109 | 49,372 | 4.40e-10 | 4.41e-10 | 5.18e-10 |

不相同的数多了很多，`silu_mul`有三成。误差也略大一点，1.48e-08对1.22e-08，还是fp32该有的水平。`add_rms_norm`只有1行的那一次，576个数里有483个不同，误差也大了一倍，这是因为整行共用一个缩放系数，这个系数的最后一位差了一点，整行就跟着一起变。



## 编译器替我们做了什么

编译的结果是PTX，也就是GPU的汇编，都存在Triton的缓存目录里。`ptx.py`打开它们，数一数里面各类指令有几条：

| kernel | 总数 | 全局load | 16字节的 | shuffle | 共享内存 | 同步 | FMA | 近似exp | 近似除法 |
|---|---|---|---|---|---|---|---|---|---|
| `rms_norm_kernel` | 100 | 4 | 4 | 7 | 2 | 1 | 5 | 0 | 0 |
| `softmax_online_kernel` | 160 | 4 | 0 | 14 | 4 | 3 | 5 | 8 | 2 |
| `silu_mul_kernel` | 84 | 4 | 4 | 0 | 0 | 0 | 0 | 8 | 8 |
| `rope_swapped_kernel` | 78 | 4 | 4 | 0 | 0 | 0 | 8 | 0 | 0 |
| `softmax_kernel` | 74 | 1 | 0 | 12 | 4 | 3 | 0 | 1 | 1 |
| `rope_kernel` | 78 | 4 | 4 | 0 | 0 | 0 | 8 | 0 | 0 |
| `silu_kernel` | 63 | 2 | 2 | 0 | 0 | 0 | 0 | 8 | 8 |

从这张表里可以看出三件事。

**第一，它会合并访存，还会一次读16字节。** `silu`的两条全局load都是16字节的。下面是其中的一段，`%tid.x`就是CUDA的`threadIdx.x`：

```
  mov.u32  %r18, %ctaid.x;
  shl.b32  %r19, %r18, 10;
  ld.param.b32  %r20, [silu_kernel_param_2];
  mov.u32  %r21, %tid.x;
  shl.b32  %r22, %r21, 2;
  and.b32  %r23, %r22, 508;
  or.b32  %r24, %r23, %r19;
  or.b32  %r25, %r24, 512;
  setp.lt.s32  %p1, %r24, %r20;
  setp.lt.s32  %p2, %r25, %r20;
  mul.wide.s32  %rd7, %r24, 4;
  @%p1 ld.global.v4.b32 { %r1, %r2, %r3, %r4 }, [ %rd1 + 0 ];
```

每个线程先把自己的编号乘4，再从那里一次读4个相邻的fp32。这正是第8章用`float4`手工做的事，除此以外，这一章涉及的那几个CUDA kernel，都是一个线程一次读一个数。1024个数分给4个warp，每个线程8个，所以还有第二条load，读512个数以后的那4个。

**第二，归约还是那一套。** `rms_norm`里有7条shuffle、2条共享内存的读写和1次同步，和第6章、第7章手写的是同样的零件：warp内部用shuffle，warp之间用共享内存。一行`tl.sum`，编译出来就是它们。

**第三，它偏爱快而不那么准的指令。** 在`silu`里，指数用的是`ex2.approx`，除法用的是`div.full`，都是近似的指令，比标准的`expf`和除法快，最后一两位可能不准。前面fp32下，`silu_mul`和PyTorch的差别就来自这里。

表里还有一处值得注意：两个softmax的load，没有一条是16字节的。编译器要一次读4个数，得先确定这4个数要么都有效、要么都无效。`silu`的掩码是`i < n`，Triton发现这次传进来的`n`是16的倍数，就专门编译了一份，掩码的边界一定落在4的倍数上。softmax的边界是因果掩码，每一行都不一样，编译器没有把握，只好一个一个地读。



## 写反了顺序会怎样

合并访存这件事，还可以做一个更直接的实验。第5章把RoPE的线程和数据的对应关系写反，让相邻的线程去读不同的行，慢了二十多倍。Triton版也写反一次，只改一行，把块从16乘32变成32乘16，先走遍各行，再走下一对：

```python
    t, j = t[None, :], j[:, None]                 # 只有这一行不同
```

两种写法各量一次，“先对”是正常的顺序，“先行”是反过来的，旁边是CUDA版：

```
             CUDA，合并 CUDA，不合并 Triton，先对 Triton，先行
float32         463.9us      11.82ms      347.9us      350.1us
float16         236.8us       8.13ms      172.8us      174.6us
```

写反以后，CUDA版慢了二十五到三十多倍，Triton版几乎一点没变。前面那张指令表里，`rope_kernel`和`rope_swapped_kernel`的各项数字也完全相同。编译器看得到整块的地址是怎样算出来的，知道哪个方向上地址是连续的，于是不管代码里哪一维写在前面，都让每个线程沿着连续的方向去读。CUDA的编译器做不到这一点，因为线程和数据怎样对应，已经被程序员写死了。



## 速度

现在比速度。PyTorch原来的写法、第二部分的CUDA版、Triton版，都用CUDA Graph量GPU上的时间，fp16下是：

```
silu_mul 1x1536           6.04us    2.67us    2.88us
silu_mul 128x1536         5.95us    5.71us    3.46us
silu_mul 16777216        700.6us   546.6us   415.5us
rope 9x1x64               12.6us    2.71us    2.05us
rope 9x128x64             16.3us    3.23us    3.01us
rope 9x16384x64           1.11ms   257.1us   171.9us
rms_norm 1x576            18.4us    3.96us    2.73us
rms_norm 128x576          20.8us    4.62us    2.68us
rms_norm 16384x576        1.48ms   329.5us   155.6us
softmax 9x1x129           10.3us    3.28us    2.87us
softmax 9x128x128         24.6us    14.9us    8.24us
softmax 9x2048x2048       5.59ms   792.7us   531.8us
```

有点意外，除了最小的`silu_mul`，Triton版都比手写的CUDA更快，数据量大的时候快得尤其多：RMSNorm在16384行时要155.6微秒，CUDA版要329.5微秒。这时RMSNorm读写38MB左右，除以时间是每秒240多GB，已经到了第2章量到的显存带宽。

这并不说明Triton比CUDA快。Triton能生成的指令，CUDA都能写出来。差别在于，我们这几个kernel的CUDA版，都是一个线程一次读一个数，fp16下一次只读2个字节；Triton自动用了16字节的读写。同样的优化可以手工加到CUDA版里，只是每个kernel都要改一遍，还要处理对齐和边界。Triton把这种优化变成了默认。fp32下，一个数有4个字节，差距就小得多，最大的那次`silu_mul`和softmax，反而是CUDA版快一点：

```
silu_mul 1x1536           7.13us    3.89us    4.51us
silu_mul 128x1536         13.2us    11.1us    6.96us
silu_mul 16777216         1.38ms   786.8us   842.0us
rope 9x1x64               11.1us    2.75us    2.64us
rope 9x128x64             14.9us    2.96us    2.70us
rope 9x16384x64           1.83ms   488.2us   353.9us
rms_norm 1x576            12.0us    4.51us    2.65us
rms_norm 128x576          15.0us    4.61us    3.32us
rms_norm 16384x576        1.13ms   377.4us   321.6us
softmax 9x1x129           4.56us    3.31us    2.74us
softmax 9x128x128         17.4us    14.1us    7.96us
softmax 9x2048x2048       5.50ms    1.04ms    1.12ms
```

再看softmax的两种写法。decode时9行，一行从128到8192个分数，fp16下是：

```
      L    CUDA版  整行一块   在线256  在线1024
    128    2.93us    2.01us    2.10us    2.35us
    512    3.12us    2.06us    2.44us    2.37us
   2048    5.32us    2.58us    4.40us    2.96us
   8192    15.0us    4.55us    12.5us    6.21us
```

一行放得进一块时，整行一块总是最快的，8192个分数也只要4.55微秒，在线写法每块256个要12.5微秒。块越大，一个程序里同时进行的读写就越多，在线写法把块从256加到1024，也快了一倍。至于每个程序用几个warp，脚本在RMSNorm上从1试到8，差别都不大，用默认的4就好。



## 接回引擎

引擎的`model.py`里多了一个集合`TRITON_OPS`，列在里面的算子走Triton，其余的还是CUDA版。默认全部打开，矩阵乘向量和注意力还没有Triton版，暂时不变。先看生成的文字，还是60个词元：

```
精度     写法              和CPU fp32相同  和PyTorch相同  logits最大差
float32  PyTorch原来的                60            60     0.000e+00
float32  全用CUDA                     60            60     1.526e-05
float32  部分用Triton                 60            60     1.526e-05
float32  Triton，CUDA Graph           60            60             -
float16  PyTorch原来的                60            60     0.000e+00
float16  全用CUDA                     60            60     2.344e-02
float16  部分用Triton                 60            60     3.442e-02
float16  Triton，CUDA Graph           60            60             -
```

不管用哪种写法，60个词元全部相同，录进CUDA Graph也没有问题，Triton的kernel可以和CUDA的kernel、PyTorch自己的kernel录在同一张图里。再看一步decode要多久，每一格是一个一个发的时间，和录进CUDA Graph的时间，fp16下是：

```
轮             PyTorch原来的              全用CUDA          部分用Triton
1          39.27ms    8.68ms     12.33ms    2.63ms     19.51ms    2.52ms
2          53.01ms    9.50ms     12.15ms    2.65ms     19.81ms    2.50ms
3          39.60ms    5.82ms     12.53ms    2.62ms     19.84ms    2.56ms
4          40.16ms    5.67ms     12.17ms    2.63ms     19.88ms    2.51ms
5          39.19ms    5.70ms     12.35ms    2.66ms     19.48ms    2.76ms
中位数     39.60ms    5.82ms     12.33ms    2.63ms     19.81ms    2.52ms
```

先看CUDA Graph。换上Triton，从2.63毫秒降到2.52毫秒，363个kernel里换了151个，快了一点。这台机器比上一章那次稍慢，同样是全用CUDA，上一章是2.42毫秒，所以只在同一张表里比。fp32从3.60毫秒降到3.44毫秒，也是一样。

一个一个发的时候却反过来了，从12.33毫秒变成19.81毫秒，慢了7毫秒多。kernel的个数没有变，GPU上也没有变慢，多出来的都是CPU的时间。测速脚本的最后一部分单独量了CPU发一次要多久：

```
                         PyTorch    CUDA版  Triton版
silu_mul 1x1536           17.5us    15.8us    29.4us
rope 9x1x64               69.5us    17.2us    35.0us
rms_norm 1x576            95.2us    16.6us    30.3us
```

同样一个kernel，Triton要多花十几微秒。CUDA版从Python进到C++以后，剩下的事都在C++里做；Triton每次启动，都要在Python里检查每个参数的类型、算出该用哪一份编译好的版本，再去启动。不过，151次乘以十几微秒，只有2到3毫秒，解释不了全部的7毫秒多。在引擎里，各种kernel交替着启动，每次可能比单独连着发同一个更慢，这只是猜测，这里没有再追究。

好在这笔开销和GPU无关，录进CUDA Graph就没有了。所以实际使用时，Triton的kernel常常和CUDA Graph搭配，或者一个kernel里合并进尽量多的计算，让启动的次数少一些。



## 别人怎么用

最好的入门材料是Triton的官方教程，从向量加法、融合的softmax、矩阵乘法一直讲到FlashAttention，每一篇都是一个能直接运行的脚本，这一章的写法和它大体相同。

想看实际项目里的样子，可以读Liger Kernel（arXiv:2410.10989）。它是LinkedIn开源的一组Triton kernel，用来加速大模型的训练，里面有RMSNorm、RoPE、SwiGLU，正好都是我们写过的，还多了反向传播。它最有名的是把最后的线性层和交叉熵合成一个kernel，不用把巨大的logits整个存下来，省的主要是显存。这和上一章的算子融合是同一个想法。



## 本章小结

这一章用Triton把写过的kernel又写了一遍。Triton把写kernel的单位从一个线程换成了一块数据。块由我们来分，块里的线程由编译器来分。同样七个算子，代码从387行变成145行，归约从几十行变成一次函数调用，还能在CPU上一个程序一个程序地检查。

编译器替我们做的，是第二部分反复手工做的那些事：让相邻的线程读相邻的数据，一次读16字节，用shuffle和共享内存做归约。它做得很稳，RoPE的顺序写反了，也照样跑得一样快。在fp16下，Triton版大多比我们手写的CUDA版更快，因为手写时没有给每个kernel都做向量化。

它也有代价。为了快，它用了近似的指数和除法，fp32下和PyTorch不再逐位相同；CPU启动一次要多花十几微秒，一个一个发时，一步decode慢了7毫秒多，要靠CUDA Graph来消掉。另外，块怎样分、哪些计算放进一个kernel、一行放不放得进一块，这些决定仍然是我们的，编译器不会替我们想。

这一章的算子，数据都是读一遍、写一遍就完了。下一章轮到矩阵乘法和注意力，同一份数据要反复使用，块怎样分就重要得多，还要看Triton能不能用好T4上的Tensor Core。
