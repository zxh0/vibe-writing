# 归约：RMSNorm

![cover](../aigc/ch06.webp)

> IBM 701 / 704（1952-1954年）：IBM 第一代商用大型机，704 上诞生了人类历史上第一个高级编程语言 **Fortran**（至今科学计算与 HPC 的基石）。

前两章的算子都是逐元素的：每个输出只依赖少数几个输入，线程之间各干各的，互不往来。RMSNorm不一样。它要先把一行576个数的平方加起来，得到一个数，再用这个数去缩放整行。把很多个数合成一个数，叫**归约**（Reduction），求和、求最大值都是归约。一个线程做归约，只能从头加到尾，又慢又占不满GPU；要快，就得让很多线程一起加，而一起加，线程之间就要交换中间结果、互相等待。这一章第一次碰到线程之间的合作。

本章的代码在`code/book/ch06/`下面。三种RMSNorm的kernel都在`rmsnorm.cu`里，前两章的`silu_mul.cu`和`rope.cu`原样保留。`model.py`里的`rms_norm`也换成了自己写的。



## RMSNorm算的是什么

归一化这一步，是把一行 $D=576$ 个数 $\mathbf{x}$ 除以它们的均方根，再逐个乘上权重 $\mathbf{w}$ ：

$$
r = \frac{1}{\sqrt{\frac{1}{D}\sum_{i=1}^{D} x_i^2 + \epsilon}}, \qquad y_i = w_i \cdot (x_i \cdot r)
$$

其中 $\epsilon = 10^{-5}$ ，防止除以零。第1章的写法和`transformers`一样，先把输入升到fp32，算完再降回模型的精度：

```python
def rms_norm(x, w, eps):
    """(T, 576) -> (T, 576)。和transformers一样，先升到fp32算，再降回来。"""
    if USE_KERNELS and x.is_cuda:
        return kernels.rms_norm(x, w, eps, kind=RMS_KIND)
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return w * x.to(dtype)
```

前两行判断是新加的，先不管。后面几行在GPU上是一串kernel：升精度、平方、求平均、加 $\epsilon$ 、开方取倒数、相乘、降精度、乘权重。第3章量过，fp16下一次RMSNorm要8个kernel、将近19微秒，几乎全是固定开销。每步decode要做61次RMSNorm，每层两次，最后还有一次。

写成一个kernel，后半段 $y_i = w_i \cdot (x_i \cdot r)$ 是逐元素的，和前两章没有区别。难的是前半段的 $\sum x_i^2$ 。下面用三种分工来做它，三种算的东西完全一样，舍入也都照`transformers`的顺序：`x * r`先舍入成模型的精度，再乘权重，再舍入一次。



## 一个线程一行

最直接的写法，是让一个线程负责一整行，自己从第0个数加到第575个：

```cuda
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
```

这和在CPU上写没有任何区别，而它的问题也正在这里。decode时只有一行，于是只有一个线程在干活，T4的40个SM、两千多个核心，只用上了一个。这个线程要依次读576个数、做576次乘加，每一次加法都要等上一次的结果，一点并行都没有。行数多的时候，线程是多了，可是相邻的线程读的是相邻的行，地址相差576个数，又碰上了上一章的不合并访存。



## 一个block一行：共享内存和`__syncthreads()`

第二种写法让一个block负责一行，比如256个线程。求和分三步：

```cuda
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
```

第一步，每个线程从自己的编号开始，每隔256个数取一个，加起来。576个数，前64个线程各加3个，其余各加2个。相邻的线程读相邻的地址，访存是合并的。

第二步，把256个部分和加成一个。每个线程把自己的部分和写进**共享内存**（Shared Memory）。共享内存是每个SM上的一小块高速存储，第2章量过，T4上每个SM有64KiB，同一个block的线程都能读写，比显存快得多，但出了这个block就看不见了。`extern __shared__`声明的数组，大小在启动kernel时由三重尖括号里的第三个数指定，这里是每个线程一个float。然后两两相加：第一轮，前128个线程各把后128个线程的部分和加到自己的格子里；第二轮，前64个线程加后64个；如此每轮减半，8轮以后，总和就在第0格里。这叫**树形归约**（Tree Reduction）。下图是8个线程时的样子，格子里写的是这一格已经加进来了哪几个线程的部分和：

<img src="../images/ch06/tree.png" alt="tree" width="711" />


每一轮之后都要调用`__syncthreads()`。它让block里的所有线程在这里等齐，最慢的那个线程到了，大家才一起往下走。没有它，第二轮的线程可能在第一轮的加法还没做完时就去读，读到的是旧的值。共享内存的读写，加上`__syncthreads()`的等待，是block内线程合作的两件基本工具。

第三步，所有线程都读第0格的总和，算出 $r$ ，再各自写一部分输出。



## 一个warp一行：warp shuffle

第三种写法更进一步：只用一个warp的32个线程负责一行，一个block里放好几个warp，处理好几行。warp是GPU真正一起执行的单位，同一个warp里的32个线程，可以不经过共享内存，直接读别的线程寄存器里的值：

```cuda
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
```

其中的`__shfl_xor_sync(mask, v, offset)`让每个线程拿到编号和自己相差`offset`（按位异或）的那个线程手里的`v`。第一轮`offset`是16，第0个线程和第16个交换、第1个和第17个交换，各自相加；第二轮是8，第三轮是4……5轮以后，32个线程手里都是同一个总和。这种交换的方式像蝴蝶的翅膀，叫**蝶形归约**（Butterfly Reduction）。下图同样只画了8个线程，蓝色的线是从别的线程拿来的值：

<img src="../images/ch06/butterfly.png" alt="butterfly" width="661" />


和共享内存的版本比，这里没有共享内存，没有`__syncthreads()`，一个warp里的线程本来就是一起执行的，不需要互相等待。代价是一行只有32个线程，每个线程要加18个数。第一个参数`0xffffffff`说的是32个线程都参与交换；所以`row >= rows`时要整个warp一起退出，不能只退一部分。



## 核对：求和的顺序

三种kernel求和的顺序各不相同：第一种从头加到尾，第二种先分256组再两两相加，第三种先分32组再蝶形相加。PyTorch的求平均又是另一种顺序。浮点数的加法不满足结合律，顺序一变，最后一位就可能不同，所以这一章不再追求和PyTorch逐位相同，而是以fp64算出的结果为准，比误差的大小。`check_rmsnorm.py`用的是真实的输入：把提示词喂进模型，取第0层第一个RMSNorm的输入和权重。fp32下：

```
float32，(1, 576)，一共576个数
算法            和PyTorch不同    平均误差    最大误差
PyTorch                     0    1.02e-09    4.12e-08
一个线程一行              576    1.49e-08    3.99e-07
一个block一行             531    1.35e-09    1.84e-08
一个warp一行              531    1.35e-09    1.84e-08

float32，(128, 576)，一共73,728个数
算法            和PyTorch不同    平均误差    最大误差
PyTorch                     0    1.33e-09    6.57e-08
一个线程一行           73,728    1.26e-08    4.67e-07
一个block一行          15,735    1.08e-09    5.84e-08
一个warp一行            7,965    1.37e-09    6.57e-08
```

几乎每个数都和PyTorch不同，但误差都在 $10^{-9}$ 到 $10^{-8}$ 的量级。两种并行的写法和PyTorch差不多准；一个线程从头加到尾的写法，误差大了十倍。这是顺序求和的老毛病：加到后面，累加的和越来越大，每次加上一个小数，舍入掉的部分也越来越多；树形或蝶形的求和，每次相加的两个数大小相近，误差小得多。并行的写法不只更快，也更准。

换成fp16，情况又不一样：

```
float16，(1, 576)，一共576个数
算法            和PyTorch不同    平均误差    最大误差
PyTorch                     0    5.65e-06    1.61e-04
一个线程一行                0    5.65e-06    1.61e-04
一个block一行               0    5.65e-06    1.61e-04
一个warp一行                0    5.65e-06    1.61e-04

float16，(128, 576)，一共73,728个数
算法            和PyTorch不同    平均误差    最大误差
PyTorch                     0    5.85e-06    4.85e-04
一个线程一行               90    5.85e-06    4.85e-04
一个block一行               0    5.85e-06    4.85e-04
一个warp一行                0    5.85e-06    4.85e-04
```

两种并行的写法，结果和PyTorch完全一样。中间的求和仍然在fp32下做，顺序不同带来的那点差别，远小于最后舍入成fp16时丢掉的精度，舍入一下就看不出来了。顺序求和的版本误差大一些，在128行里有90个数舍入到了不同的fp16值。



## 测速：三种分工

测速脚本`bench_rmsnorm.py`的第一部分，把PyTorch和三种kernel放在不同的行数下比较，从decode时的1行，到prefill常见的128行、1024行，再到16384行。每一格是耗时和达到的带宽：

```
float32
行数             PyTorch    一个线程一行   一个block一行    一个warp一行
1            24.2us    0     88.9us    0     6.35us    1     10.9us    1
128          30.3us   20    366.9us    2     6.45us   92     9.83us   60
1024         79.3us   60    402.1us   12     26.0us  182     17.8us  266
16384        1.12ms   67     2.77ms   27    387.2us  195    424.9us  178

float16
行数             PyTorch    一个线程一行   一个block一行    一个warp一行
1            15.6us    0     48.9us    0     2.86us    1     5.24us    1
128          19.2us   15    223.7us    1     3.37us   88     5.43us   55
1024         65.0us   36    512.3us    5     15.6us  152     6.04us  391
16384        1.48ms   26     1.67ms   23    331.9us  114    176.3us  214
```

一个线程一行的版本最慢，1行时比PyTorch的一串kernel还慢，16384行时也是最慢的。行多的时候，两种并行的写法都比PyTorch快得多，PyTorch的fp16甚至比fp32还慢，又是精度转换的kernel在作怪。fp16、1024行时，一个warp一行的版本达到了每秒391GB，超过了显存的带宽，因为这个数组只有2.4MB，反复跑的时候一直在L2里，这是第3章说过的那个陷阱。

对decode来说，要紧的是第一行：只有一行时，一个block一行的版本最快，fp32下6.35微秒，fp16下2.86微秒。一行只有576个数，一个warp一行时，32个线程每个要加18个数，256个线程的block每个只要加两三个，并行的程度更高。行多的时候，GPU上同时有很多行在算，每一行用多少个线程就没那么要紧了，两种写法互有胜负。

### 一个block放多少个线程

一个block一行的版本，线程数可以从32选到1024。第二部分在1行和16384行上各试了一遍：

```
二、一个block一行，每个block的线程数（fp32）
线程数               1行         16384行
32           9.80us    1    474.5us  159
64           4.75us    1    355.7us  212
128          3.88us    2    341.2us  221
256          3.30us    2    378.9us  199
512          3.28us    2    547.3us  138
1024         3.61us    2     1.10ms   69
```

只有1行时，线程从32加到256，时间从9.80微秒降到3.30微秒，再往上就不变了：576个数，256个线程每个加两三个，已经足够并行，更多的线程只是闲着，树形归约的轮数还多了。16384行时，128个线程最好，到了1024个线程，慢了三倍多：一行只有576个数，1024个线程里有将近一半在第一步无事可做，树形归约却要10轮，每轮都要全体等齐。

细心的读者会发现，同样是fp32、1行、256个线程，这里量到3.30微秒，第一部分却是6.35微秒。两次测量只是先后不同，GPU的频率在这段时间里可能变了。这么短的时间，测量的误差可以达到两倍，比较的时候只看同一张表里相邻的数，才比较可靠。

第三部分试的是一个warp一行时，一个block放几个warp：

```
三、一个warp一行，每个block放几个warp（fp32，16384行）
   1个warp    349.2us  216
   2个warp    424.8us  178
   4个warp    425.5us  177
   8个warp    420.8us  179
  16个warp    431.4us  175
  32个warp    428.9us  176
```

一个block只放1个warp时最快，2个以上都慢了两成左右。一般认为一个block多放几个warp，SM上同时活跃的线程更多，应该更快才对，这个结果的原因，我现在还说不清，这里只记下这个现象。引擎里不受影响：decode只有一行，用的是一个block一行的版本。



## 接回引擎

接回引擎时，`model.py`里的`rms_norm`在GPU上调用`kernels.rms_norm`，用哪种kernel由`RMS_KIND`决定。`check_engine.py`和上一章一样，三种写法各生成60个词元：

```
生成60个词元；logits是prefill最后一个位置，和PyTorch原来的写法比
精度     写法          和CPU fp32相同  和PyTorch相同  logits最大差
float32  PyTorch原来的           60            60     0.000e+00
float32  自己写的EXACT           60            60     2.003e-05
float32  自己写的默认            60            60     1.621e-05
float16  PyTorch原来的           60            60     0.000e+00
float16  自己写的EXACT           60            60     4.688e-02
float16  自己写的默认            60            60     4.297e-02
```

所有写法生成的60个词元都相同。和上一章不同的是，`EXACT`的写法也不再和PyTorch逐位相同了，fp32下logits差了2.0e-05，fp16下差了0.047：`EXACT`只管得了`silu_mul`和`rope`，RMSNorm的求和顺序变了，这个差别经过30层传到了最后。从这一章起，引擎和PyTorch只能做到“很接近”，核对的办法也随之变成：单个kernel和fp64比误差，整个引擎看生成的词元和logits的差。

最后看一步decode。`step.py`这一次比较三种写法：PyTorch原来的，自己写的、RMSNorm一个warp一行，以及自己写的、RMSNorm一个block一行。第4章怀疑过测量的先后顺序会影响结果，所以每一轮都轮换先后顺序。fp16的结果是：

```
PyTorch原来的：每步启动 1420 个kernel
一行一个warp：每步启动 723 个kernel
一行一个block：每步启动 723 个kernel

交替量5轮（每轮每种写法各量30次取中位数）；每格是一个一个发 / CUDA Graph
轮             PyTorch原来的          一行一个warp         一行一个block
1          47.62ms    9.39ms     24.94ms    3.78ms     24.89ms    3.30ms
2          36.56ms    5.03ms     24.59ms    3.61ms     24.90ms    3.30ms
3          36.61ms    5.03ms     33.75ms    3.61ms     24.87ms    3.30ms
4          49.13ms    8.05ms     24.69ms    3.61ms     25.07ms    3.30ms
5          36.74ms    5.02ms     25.13ms    3.61ms     25.37ms    3.30ms
中位数     36.74ms    5.03ms     24.94ms    3.61ms     24.90ms    3.30ms
```

每步的kernel从1,420个降到了723个，少了将近一半：61次RMSNorm，每次从8个kernel变成1个，又少了427个。一个一个发的时候，一步从36.74毫秒降到了25毫秒左右，快了将近三分之一；在CUDA Graph里，从5.03毫秒降到了3.30毫秒，block版比warp版快了0.3毫秒，和`bench_rmsnorm.py`在1行上量到的一致。fp32也是一样：

```
交替量5轮（每轮每种写法各量30次取中位数）；每格是一个一个发 / CUDA Graph
轮             PyTorch原来的          一行一个warp         一行一个block
1          43.01ms    7.65ms     30.05ms    4.38ms     23.23ms    4.09ms
2          31.76ms    5.46ms     23.82ms    4.38ms     22.69ms    4.09ms
3          31.63ms    5.46ms     23.23ms    4.38ms     22.87ms    4.09ms
4          32.86ms    5.46ms     31.47ms    4.38ms     31.12ms    4.09ms
5          32.37ms    5.47ms     23.32ms    4.39ms     22.90ms    4.09ms
中位数     32.37ms    5.46ms     23.82ms    4.38ms     22.90ms    4.09ms
```

所以从下一章起，引擎的RMSNorm改用一个block一行的版本。



## 本章小结

这一章第一次让线程合作。把576个数加成一个数，一个线程从头加到尾，又慢又不准；一个block一行，先各自加一部分，再在共享内存里两两相加，每轮之后用`__syncthreads()`等齐；一个warp一行，用`__shfl_xor_sync`直接交换寄存器里的值，不需要共享内存，也不需要等待。decode只有一行时，256个线程的block最快；一个block放多少个线程，太少不够并行，太多反而拖慢。求和的顺序一变，结果就不再和PyTorch逐位相同，fp32下差在最后一位，fp16下舍入以后又看不出来了。

换上RMSNorm以后，`silu_mul`、RoPE、RMSNorm这三个小算子都是自己写的了。每步decode从1,420个kernel降到723个，一个一个发时从37毫秒左右降到25毫秒，CUDA Graph里从5.03毫秒降到3.30毫秒。第3章算的上限是1.14毫秒，剩下的差距，主要在注意力的那一串小kernel，以及线性层本身。下一章写Softmax，它也是一个归约，而且要归约两次：先求最大值，再求和。
