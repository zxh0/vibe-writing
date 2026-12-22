# Softmax

![cover](../aigc/ch07.webp)

> Atlas 计算机（1962年）：超级计算机的先驱，首创了虚拟内存（Virtual Memory）和分页机制，以及硬件中断与流水线。

上一章的RMSNorm做一次归约：把一行的平方加起来。注意力里的softmax要做两次：先求一行的最大值，再求指数的和，然后才能写出概率。两次归约，最直接的写法就要把一行读三遍。这一章先把三遍的写法写出来，弄清楚那个“先减最大值”是为了什么，再把它改成**在线softmax**（Online Softmax）：一遍同时求出最大值和指数和，一行只读两遍。在线softmax是第10章FlashAttention的基础，原理在这里讲清楚。

本章的代码在`code/book/ch07/`下面。softmax的kernel在`softmax.cu`里，前几章的kernel原样保留。`model.py`把注意力里缩放、掩码、softmax这几步抽成了一个函数`softmax`，在GPU上调用自己写的kernel。另外，按上一章的结论，RMSNorm从这一章起用一个block一行的版本。



## 注意力里的softmax

注意力先用查询和每一个键做内积，得到一行分数，乘上 $1/\sqrt{d}$ ，再用softmax变成概率：

$$
p_j = \frac{e^{x_j}}{\sum_{k=1}^{L} e^{x_k}}
$$

其中 $L$ 是键的个数，也就是到目前为止的词元数。decode时每个头只有一个查询，9个头就是9行，每行 $L$ 个分数；prefill时有 $T$ 个查询，还要加因果掩码：第 $i$ 个查询只看得见它自己和它之前的键，后面的分数换成 $-\infty$ ，概率就成了0。这一章把这几步从`attention`里抽了出来：

```python
def softmax(scores, scale):
    """注意力分数(9, T, L) -> 概率(9, T, L)：先乘scale，T > 1时加因果掩码，
    再在fp32下做softmax。d = 64时scale是1/8，乘1/8和除以8的结果逐位相同。"""
    if ours("softmax", scores):
        return kernels.softmax(scores, scale, kind=SOFTMAX_KIND)
    T, L = scores.shape[1:]
    scores = scores * scale
    if T > 1:
        mask = torch.ones(T, L, dtype=torch.bool, device=scores.device)
        mask = mask.triu(L - T + 1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.softmax(scores.float(), dim=-1).to(scores.dtype)
```

开头的判断和前几章不一样了。前几章写的是`USE_KERNELS and x.is_cuda`，只有一个总开关，自己写的kernel要么全用，要么全不用。现在kernel多了，想知道softmax单独省了多少时间，就要让前三个kernel照常用自己写的，只把softmax换回PyTorch的写法。所以`model.py`里加了一个集合`PYTORCH_OPS`，名字列在里面的算子仍然走PyTorch，再把几个条件收进一个小函数`ours`：

```python
def ours(name, x):
    """这一次的name要不要用自己写的kernel。"""
    return USE_KERNELS and name not in PYTORCH_OPS and x.is_cuda
```

集合默认是空的，这时`ours`和原来的判断完全一样。`silu_mul`、`rope`和`rms_norm`里的判断，也都换成了它，后面的章节一直这样用。

函数`softmax`的后面几行就是原来的写法：乘上缩放系数，prefill时建一个上三角的掩码、把被遮住的分数填成 $-\infty$ ，升到fp32做softmax，再降回原来的精度。这里把原来的“除以8”换成了“乘1/8”，两者都是2的幂，结果逐位相同，在CPU上核对过，整个引擎的logits和第1章一模一样。在GPU上，这几行在decode时是几个kernel，prefill时更多。自己写的kernel把它们合成一个：读分数，乘缩放系数，按位置判断要不要遮，在fp32下做softmax，写出概率。



## 为什么要先减最大值

按定义算softmax，要对每个分数求指数。指数增长得极快：fp32能表示的最大的数大约是 $3.4 \times 10^{38}$ ，而 $e^{89}$ 就已经超过它了。分数只要到了90左右，指数就成了无穷大，分子分母都是无穷大，相除得到NaN。

办法是先找出这一行的最大值 $m$ ，每个分数都减去它再求指数：

$$
p_j = \frac{e^{x_j - m}}{\sum_{k=1}^{L} e^{x_k - m}}
$$

分子分母同乘了 $e^{-m}$ ，结果不变；但现在所有的指数都不超过 $e^0 = 1$ ，再也不会溢出。这种写法常被叫作safe softmax（安全的softmax）。代价是多了一次归约：要先求出最大值。后面的在线softmax，就是想办法把多出来的这一遍读省掉。`check_softmax.py`的第一部分拿几行4个数的分数，比较减和不减最大值的结果：

| 分数 | 减最大值 | 不减 |
|---|---|---|
| 1, 2, 3, 4 | 0.0321 0.0871 0.237 0.644 | 0.0321 0.0871 0.237 0.644 |
| 10, 20, 30, 40 | 9.36e-14 2.06e-09 4.54e-05 1 | 9.36e-14 2.06e-09 4.54e-05 1 |
| 80, 85, 90, 95 | 3.04e-07 4.51e-05 0.00669 0.993 | 0 0 nan nan |
| 100, 200, 300, 400 | 0 0 3.78e-44 1 | nan nan nan nan |

分数不大时，两种写法一样。到了80到95这一行，不减最大值的写法里， $e^{90}$ 和 $e^{95}$ 溢出成了无穷大，分母也是无穷大，前两个概率被除成了0，后两个成了NaN；到了几百，全部是NaN。减了最大值的写法始终正常。

真实的模型里，分数通常不会这么大：后面会看到，第0层的分数乘上 $1/8$ 以后，最大也只有9左右。但这不能保证，fp16能表示的最大的数只有65504，比fp32小得多，注意力的实现里没有不减最大值的。



## 三遍的写法

自己写的kernel让一个block处理一行。三遍的写法是：第一遍求最大值，第二遍求指数和，第三遍写出概率：

```c++
template <typename T>
__global__ void softmax_three_kernel(const T* x, T* out, int T_, int L,
                                     float scale) {
    const T* xr = x + (int64_t)blockIdx.x * L;    // 这个block负责的那一行
    T* o = out + (int64_t)blockIdx.x * L;
    int n = L - T_ + blockIdx.x % T_ + 1;         // 这一行看得见几个键
    int tid = threadIdx.x;

    float m = -INFINITY, s = 0.0f;
    for (int j = tid; j < n; j += blockDim.x)     // 第一遍：最大值
        m = fmaxf(m, to_f(xr[j]) * scale);
    m = block_max(m);
    for (int j = tid; j < n; j += blockDim.x)     // 第二遍：指数和
        s += expf(to_f(xr[j]) * scale - m);
    s = block_sum(s);
    for (int j = tid; j < L; j += blockDim.x)     // 第三遍：写出概率
        o[j] = from_f<T>(j < n ? expf(to_f(xr[j]) * scale - m) / s : 0.0f);
}
```

开头的`xr`和`o`指向这个block负责的那一行，`n`是这一行看得见的键的个数，decode时就是 $L$ ，prefill时第 $i$ 个查询是 $L-T+i+1$ 。前两遍只读看得见的部分，最后一遍把看不见的位置写成0。这就是因果掩码，它不需要单独建一个掩码数组，在kernel里比较一下下标就够了。上一节那张表里“不减”的一列，是另一个kernel算的，它跳过第一遍，直接拿分数求指数，只用来演示溢出。

两次归约用的是两个新的函数，`block_max`和`block_sum`。上一章的block归约，每个线程在共享内存里占一格，两两相加要很多轮；这一次换一种做法，把上一章的两种方法组合起来：

```c++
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
```

先在每个warp内部用warp shuffle求出这32个线程的最大值，再由每个warp的第0个线程把结果写进共享内存，一个block最多1024个线程，也就最多32个warp，`buf`有32格就够了。然后每个warp都把`buf`里的这些值再用warp shuffle归约一遍，于是所有线程都拿到了整个block的最大值，不必再由谁广播一次。只需要两次`__syncthreads()`：一次等所有warp写完`buf`，一次是为了下一次调用时，不会有线程提前改写还在被读的`buf`。`block_sum`一模一样，只是把求最大值换成加法。



## 在线softmax

三遍的写法里，求最大值的那一遍只是为了让后面的指数不溢出。能不能在一遍里同时求出最大值和指数和？可以，只要允许“边走边改”：读到第 $j$ 个数时，手里有到目前为止的最大值 $m$ 和以它为基准的指数和 $s$ 。新的数 $x$ 如果比 $m$ 大，基准就要换成 $x$ ，已经加起来的那些 $e^{x_k - m}$ 都要变成 $e^{x_k - x}$ ，也就是整体乘上 $e^{m - x}$ ：

$$
m' = \max(m, x), \qquad s' = s \cdot e^{m - m'} + e^{x - m'}
$$

最后得到的 $m$ 就是整行的最大值， $s$ 就是以它为基准的指数和，和两遍分别求出来的一样。这就是在线softmax：

```c++
template <typename T>
__global__ void softmax_online_kernel(const T* x, T* out, int T_, int L,
                                      float scale) {
    const T* xr = x + (int64_t)blockIdx.x * L;    // 这个block负责的那一行
    T* o = out + (int64_t)blockIdx.x * L;
    int n = L - T_ + blockIdx.x % T_ + 1;         // 这一行看得见几个键
    int tid = threadIdx.x;

    float m = -INFINITY, s = 0.0f;
    for (int j = tid; j < n; j += blockDim.x) {   // 第一遍：最大值和指数和
        float v = to_f(xr[j]) * scale;
        if (v > m) {
            s *= expf(m - v);
            m = v;
        }
        s += expf(v - m);
    }
    float M = block_max(m);                       // 整行的最大值
    s = block_sum(s == 0.0f ? 0.0f : s * expf(m - M));
    for (int j = tid; j < L; j += blockDim.x)     // 第二遍：写出概率
        o[j] = from_f<T>(j < n ? expf(to_f(xr[j]) * scale - M) / s : 0.0f);
}
```

开头几行和三遍的写法相同，不同的是第一遍：最大值和指数和一起求。每个线程先在自己负责的那些数上走一遍，得到自己的 $m$ 和 $s$ 。然后合起来：用`block_max`求出整行的最大值 $M$ ，每个线程把自己的 $s$ 按同样的道理换算到新的基准上，乘以 $e^{m - M}$ ，再用`block_sum`加起来。一个线程如果一个数都没有分到，它的 $m$ 还是 $-\infty$ ， $s$ 是0，直接记作0。最后一遍和三遍的写法一样，写出概率。这样一行只读两遍。

“边走边改”的关键在于：一个局部的结果，可以在知道更多信息以后，用一个乘法改正过来。第10章会把这个想法再推一步：注意力的输出也可以这样边走边改，于是连分数和概率都不必写进显存，这就是FlashAttention。下图把这三种做法放在一起，每一条箭头是把一行读一遍：

<img src="../images/ch07/passes.png" alt="passes" width="891" />




## 核对

核对脚本`check_softmax.py`的第二部分用真实的注意力分数：把提示词喂进模型，记下第0层softmax的输入，prefill时是(9, 128, 128)，接着decode一步是(9, 1, 129)。以fp64算出的结果为准，fp32下：

```
float32，prefill，(9, 128, 128)，分数（乘scale以后）最大9.2
算法      和PyTorch不同    平均误差    最大误差  每行之和离1最远
PyTorch               0    4.08e-10    8.56e-08        1.42e-07
三遍             22,410    4.11e-10    1.01e-07        1.47e-07
在线             22,410    4.11e-10    1.01e-07        1.47e-07

float32，decode，(9, 1, 129)，分数（乘scale以后）最大8.5
算法      和PyTorch不同    平均误差    最大误差  每行之和离1最远
PyTorch               0    4.34e-10    1.42e-08        7.27e-08
三遍                451    4.17e-10    1.42e-08        6.60e-08
在线                451    4.17e-10    1.42e-08        6.60e-08
```

两种写法的结果和PyTorch都有不少数不同，求和的顺序不一样，这在上一章已经见过了。误差都在 $10^{-10}$ 的量级，和PyTorch不相上下；每一行的概率加起来，离1最远也只差 $10^{-7}$ 左右，是fp32本身的精度。三遍和在线两种写法，误差几乎一样。fp16下：

```
float16，prefill，(9, 128, 128)，分数（乘scale以后）最大9.2
算法      和PyTorch不同    平均误差    最大误差  每行之和离1最远
PyTorch               0    1.38e-06    2.42e-04        2.75e-04
三遍                  7    1.38e-06    2.42e-04        2.75e-04
在线                  7    1.38e-06    2.42e-04        2.75e-04

float16，decode，(9, 1, 129)，分数（乘scale以后）最大8.5
算法      和PyTorch不同    平均误差    最大误差  每行之和离1最远
PyTorch               0    1.38e-06    8.69e-05        9.64e-05
三遍                  0    1.38e-06    8.69e-05        9.64e-05
在线                  0    1.38e-06    8.69e-05        9.64e-05
```

这一次，decode时和PyTorch完全一样，prefill时只有7个数不同，fp16的舍入又一次把fp32里的差别抹掉了。



## 测速

测速脚本`bench_softmax.py`比较PyTorch原来的写法和两种kernel。PyTorch一栏包括了被合进kernel的那几步：乘缩放系数、建掩码、填 $-\infty$ 、升降精度。先看prefill，fp32下：

```
二、prefill，float32（每格：耗时和GB/s）
形状                     PyTorch            三遍            在线
(9, 128, 128)        16.1us   73     12.5us   95     12.8us   92
(9, 512, 512)       338.4us   56     73.0us  258     81.8us  231
(9, 2048, 2048)      5.48ms   55     1.04ms  291     1.05ms  288
```

形状大的时候，自己写的kernel快了4到5倍。PyTorch那一串kernel，每一个都要把整个分数数组读一遍、写一遍，掩码还要单独建一个(T, L)的数组；合成一个kernel，只读一遍分数、写一遍概率。最大的那一行，达到的“带宽”超过了显存的上限，因为这里的字节数是按读写整个数组算的，而因果掩码让每一行只需读看得见的那一部分，平均只有一半左右。

奇怪的是，在线的写法并不比三遍的快，甚至还慢一点。一行最多2048个数，fp32下8KB，第一遍读进来以后，后面几遍基本都能在缓存里找到，多读一遍几乎不花时间；而在线的写法每个数要多做一些计算，最大值变大时还要多算一次指数。省下一遍读的好处，要在数据大到缓存装不下时才显出来。decode时的情况又不一样：

```
一、decode，float32（每格：耗时和GB/s）
形状                     PyTorch            三遍            在线
(9, 1, 129)          6.30us    1     3.94us    2     4.08us    2
(9, 1, 512)          8.51us    4     4.73us    8     4.94us    7
(9, 1, 2048)         20.0us    7     9.38us   16     9.93us   15
(9, 1, 8192)         16.2us   36     29.1us   20     31.4us   19
(9, 1, 32768)        40.4us   58    168.3us   14    137.1us   17
```

在 $L$ 不大时，自己写的kernel比PyTorch快，但快得有限，时间都是固定开销的量级。可是 $L$ 到了8192，自己写的反而比PyTorch慢，到了32768，慢了三四倍。原因在于一行一个block：decode时只有9行，于是只有9个block，T4的40个SM里只有9个在干活，每个block里的256个线程，要把32768个数读三遍或两遍。这时在线的写法少读一遍，就比三遍的快了两成多。PyTorch的softmax kernel对长的行有专门的处理，这里不深究。

让 $L$ 很长的decode，正是长上下文推理的情形。一行一个block的分工在这里不够用了，要把一行拆给好几个block去算，最后再把它们的结果合起来，而合起来的办法，正是在线softmax的那个换算。这件事留到第10章写注意力时再做。

一个block放多少个线程，也和行的长短有关。第三部分在decode $L=2048$ 和prefill $T=2048$ 上，试了在线写法的各种线程数：

```
三、在线softmax，每个block的线程数（fp16）
线程数     decode L=2048  prefill T=2048
32           34.9us    2     1.11ms  136
64           15.8us    5    800.2us  189
128          11.3us    7    727.4us  208
256          7.34us   10    768.3us  197
512          5.49us   13    956.5us  158
1024         5.06us   15     1.46ms  103
```

在decode时只有9行，线程越多越好，1024个线程时最快；prefill有一万八千多行，GPU上同时有足够多的block，每行的线程多了，反而要花更多时间在归约和等待上，128个线程最好。引擎用的是256个线程：decode时 $L$ 只有一两百，更多的线程也没活可干。和上一章一样，同一个配置在两部分量到的时间不完全相同，decode $L=2048$ 、256个线程，第一部分是5.03微秒，这里是7.34微秒，这么短的时间，测量的误差就是这么大。



## 接回引擎

接回引擎，`check_engine.py`照旧比较三种写法生成的60个词元：

```
生成60个词元；logits是prefill最后一个位置，和PyTorch原来的写法比
精度     写法          和CPU fp32相同  和PyTorch相同  logits最大差
float32  PyTorch原来的           60            60     0.000e+00
float32  自己写的EXACT           60            60     1.621e-05
float32  自己写的默认            60            60     1.764e-05
float16  PyTorch原来的           60            60     0.000e+00
float16  自己写的EXACT           60            60     3.125e-02
float16  自己写的默认            60            60     5.078e-02
```

全部相同，logits和PyTorch原来的写法差在fp32的 $10^{-5}$ 、fp16的 $10^{-2}$ 量级，和上一章差不多。`step.py`比较三种写法：PyTorch原来的；前三个kernel，softmax仍走PyTorch；再加上自己写的softmax。fp16的结果是：

```
PyTorch原来的：每步启动 1420 个kernel
前三个kernel：每步启动 723 个kernel
加上softmax：每步启动 633 个kernel

交替量5轮（每轮每种写法各量30次取中位数）；每格是一个一个发 / CUDA Graph
轮             PyTorch原来的          前三个kernel           加上softmax
1          36.70ms    7.14ms     25.05ms    3.29ms     22.46ms    3.06ms
2          52.27ms    6.46ms     25.52ms    3.30ms     31.35ms    3.07ms
3          39.93ms    5.03ms     27.58ms    3.30ms     24.89ms    3.07ms
4          40.69ms    5.04ms     28.76ms    3.30ms     25.11ms    3.07ms
5          50.76ms    8.49ms     28.83ms    3.29ms     34.14ms    3.06ms
中位数     40.69ms    6.46ms     27.58ms    3.30ms     25.11ms    3.07ms
```

每层的softmax从几个kernel变成一个，每步少了90个kernel。CUDA Graph里，一步从3.30毫秒降到3.07毫秒，每一轮都很稳。其余几列这一次波动比较大：PyTorch的CUDA Graph，平稳的第3、第4轮是5.03毫秒左右，有几轮却到了7、8毫秒；一个一个发的时候，看比较平稳的第1、第3、第4轮，加上softmax以后快了3毫秒左右。fp32的结果是：

```
交替量5轮（每轮每种写法各量30次取中位数）；每格是一个一个发 / CUDA Graph
轮             PyTorch原来的          前三个kernel           加上softmax
1          33.58ms    8.88ms     24.87ms    4.09ms     24.07ms    4.03ms
2          39.47ms    5.46ms     24.48ms    4.09ms     23.38ms    4.03ms
3          33.04ms    5.46ms     24.41ms    4.09ms     29.58ms    4.03ms
4          33.77ms    5.46ms     24.04ms    4.09ms     23.19ms    4.03ms
5          32.98ms    5.46ms     24.87ms    4.09ms     24.25ms    4.03ms
中位数     33.58ms    5.46ms     24.48ms    4.09ms     24.07ms    4.03ms
```

在fp32下，CUDA Graph里只快了0.06毫秒，比fp16少得多：fp16时PyTorch的写法要在fp16和fp32之间来回转换，多出来的那几个kernel，fp32下本来就没有那么费时。

到这里，第3章那张表上的小算子，除了注意力本身的矩阵乘法，都换成了自己写的。一步decode在CUDA Graph里从5.03毫秒降到了3.07毫秒，一个一个发时从40毫秒左右降到了25毫秒左右。剩下的大头是线性层，下一章开始写矩阵乘向量。



## 本章小结

这一章的softmax要做两次归约，最大值和指数和。先减最大值是为了不溢出：fp32下分数到了90左右，指数就成了无穷大，结果全是NaN。三遍的写法依次求最大值、求指数和、写出概率；在线softmax边走边改，最大值变大时把已经加起来的和乘上 $e^{m - m'}$ ，一遍就求出两者，一行只读两遍。block内的归约，先在warp里用shuffle，再经共享内存在warp之间合并。

和PyTorch比，合成一个kernel在prefill时快了4到5倍，因果掩码也只是一次下标比较。在线的写法省下的那一遍读，在行不长时被缓存抵消了；decode时行很长，一行一个block只用得上9个SM，自己写的反而比PyTorch慢。要解决这个问题，得把一行拆给多个block，再用在线softmax的换算把结果合起来，这是第10章的事。每步decode又少了90个kernel，CUDA Graph里降到了3.07毫秒。
