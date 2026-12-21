# 矩阵乘向量：decode的主角

![cover](../aigc/ch08.webp)

> IBM System/360（1964年）：首次提出“**指令集架构（ISA）与硬件实现分离**”的概念，同一套软件可以跑在不同性能的机器上。

前四章换掉的都是小算子，它们的毛病是kernel太多，每个kernel的固定开销加起来比真正的计算还多。从这一章开始，要换的是真正花时间的算子。第3章算过，一步decode要读的273MB里，几乎全是线性层的权重，按带宽算最快的1.145毫秒，线性层占了绝大部分。到上一章为止，这些线性层都是PyTorch调用NVIDIA的cuBLAS库来算的，第3章也看到它们离上限不远。这一章自己写，看能不能追上cuBLAS。

在decode时，一次只喂一个词元，线性层的输入是一个向量，乘的是一个矩阵，输出又是一个向量。这叫**矩阵乘向量**（GEMV，General Matrix-Vector multiplication）。它的算术强度只有1，第3章说过，它的速度完全取决于读权重的快慢，所以这一章的主题仍然是访存：怎样让每一个字节都读得最快。

本章的代码在`code/book/ch08/`下面。新的kernel在`gemv.cu`里，`model.py`里的`linear`和`lm_head`在只有一个词元时换成了自己写的。prefill时一次喂很多词元，那是矩阵乘矩阵，下一章再写。



## 线性层就是矩阵乘向量

一个线性层把 $d_\mathrm{in}$ 维的向量 $\mathbf{x}$ 变成 $d_\mathrm{out}$ 维的向量 $\mathbf{y}$ ：

$$
\mathbf{y} = \mathbf{W}\mathbf{x}, \qquad y_r = \sum_{i=1}^{d_\mathrm{in}} W_{r,i}\, x_i
$$

权重 $\mathbf{W}$ 有 $d_\mathrm{out}$ 行、 $d_\mathrm{in}$ 列，在文件里按行存放，同一行的 $d_\mathrm{in}$ 个数在内存里是连续的。输出的每一个数，是权重的一行和输入向量的内积。SmolLM2-135M的每一层有7个线性层：q和o是576乘576，k和v是192乘576，gate和up是1536乘576，down是576乘1536；最后还有一个`lm_head`，49152乘576，和嵌入共用同一个矩阵。

在`model.py`里，`linear`只多了一个判断：

```python
def linear(x, w):
    """(T, in) -> (T, out)。权重按(out, in)存放，所以是x乘w的转置。"""
    if ours("linear", x) and x.shape[0] == 1:
        return kernels.gemv(x, w, kind=GEMV_KIND)
    return F.linear(x, w)
```

只有一个词元时用自己写的`gemv`，否则仍然交给`F.linear`。`lm_head`也是一样。

每个输出是一次内积，一行有几百到一千多个数，这是一个归约，正是前两章练过的东西。问题在于怎样把这些内积分给线程。下面三种分工，算的东西完全一样，区别只在线程和数据的对应关系：

<img src="../images/ch08/gemv.png" alt="gemv" width="781" />



## 一个线程算一个输出

最直接的分工，是一个线程算一个输出，也就是负责权重的一行，自己从头加到尾：

```cuda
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
```

输出有几百到几万个，线程是够多的。可是看一看第一次读：线程0读第0行的第0个数，线程1读第1行的第0个数，相邻两个线程读的地址相差一整行，576个数。这正是第5章的不合并访存，一个warp的32个线程，要取回32个扇区，每个扇区只用上一个数。再加上一个线程要依次加完一整行，并行的程度也有限。



## 一个warp算一个输出

把一行交给一个warp：32个线程从第 $0,1,\ldots,31$ 个数开始，每隔32个数取一个，各自累加，最后用第6章的`warp_sum`把32个部分和加起来：

```cuda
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
```

现在一个warp第一次读的，是同一行相邻的32个数，访存是合并的。这和第6章一个warp算一行RMSNorm是一样的结构，只是每个数要先和输入向量的对应项相乘。输入向量 $\mathbf{x}$ 只有几百个数，每一行都要用一遍，它一直待在缓存里，真正从显存里读的几乎只有权重。



## 向量化读取：一次读16字节

合并访存解决了“取回的数据有没有浪费”的问题，但还有一个问题：读的指令太多了。fp16下，一个线程每次只读2个字节，一个warp一次64字节，576个数要读18次。每一次读，从发出请求到数据回来，要等几百个时钟周期；同时在路上的请求不够多，显存的带宽就填不满。

在GPU上，一条读指令最多可以读16字节，也就是128位。把权重当成`float4`的数组来读，一次就读进16字节，fp32下是4个数，fp16下是8个数，再把这16字节拆开来用：

```cuda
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
```

这里的`float4`是CUDA自带的类型，4个float，正好16字节，这里只是借用它的大小。读进来以后，用`reinterpret_cast`把它看成 $N$ 个`T`，`N`在fp32下是4，fp16下是8。`#pragma unroll`让编译器把里面的小循环展开。这样做有两个前提：每一行的字节数要是16的倍数，地址要按16字节对齐。SmolLM2的576和1536都满足，PyTorch分配的张量也都是对齐的，从Python调用时会先检查一遍。



## 核对

核对脚本`check_gemv.py`用的是真实的数据：把提示词喂进模型，再decode一步，记下第0层各个线性层的输入，权重也是第0层的，外加`lm_head`。以fp64算出的结果为准，fp32下q的结果是：

```
float32，q，(576, 576)乘向量
算法                和PyTorch不同    平均误差    最大误差
PyTorch（cuBLAS）               0    4.68e-08    4.27e-07
一个线程一个输出              525    2.22e-07    2.03e-06
一个warp一个输出                0    4.68e-08    4.27e-07
一个warp、向量化              359    4.11e-08    4.06e-07
```

一个线程从头加到尾的写法，误差比别的大了四五倍，这在第6章就见过：顺序求和，加到后面，每次舍入掉的都多。有意思的是第二种写法，一个warp一个输出，和cuBLAS一个数都不差，k和down也是如此。这说明cuBLAS在这几个形状上用的，很可能也是一个warp一行、每隔32个数取一个、最后蝶形相加的做法，求和的顺序和我们一模一样。到了gate和`lm_head`，两者又不同了，cuBLAS会按形状挑不同的kernel。向量化的写法每个线程先把相邻的几个数加在一起，顺序又不一样，误差和cuBLAS不相上下。fp16下的`lm_head`：

```
float16，lm_head，(49152, 576)乘向量
算法                和PyTorch不同    平均误差    最大误差
PyTorch（cuBLAS）               0    1.39e-03    7.78e-03
一个线程一个输出               29    1.39e-03    7.78e-03
一个warp一个输出               18    1.39e-03    7.78e-03
一个warp、向量化               19    1.39e-03    7.78e-03
```

在49152个输出里，只有十几、二十几个和cuBLAS不同，误差完全一样。



## 测速：离带宽上限有多远

量GEMV有一个陷阱，第3章碰到过：同一个权重反复用，从第二次起它就待在L2里，量到的时间比真实的decode乐观。真实的decode里，一个权重读完，要等下一步才再用，中间已经读过两百多MB别的权重，L2里早就没有它了。所以`bench_gemv.py`为每个形状准备好几份同样大小的权重，加起来超过16MB，录进CUDA Graph的每一次调用轮流用下一份，让L2始终是“冷”的。第三部分专门比较了冷热：

```
三、同一个权重反复用（热）和轮流用好几份（冷），fp16
形状              cuBLAS热        cuBLAS冷        向量化热        向量化冷
q              5.11us  130     5.76us  116     2.84us  234     4.52us  147
k              3.38us   66     4.11us   54     2.56us   87     3.10us   72
gate           6.25us  284     10.1us  175     4.30us  412     8.90us  199
down           9.30us  191     9.30us  191     3.78us  469     8.29us  214
lm_head       240.7us  236    255.6us  222    222.1us  255    221.4us  256
```

热的时候，向量化的版本在down上达到了每秒469GB，几乎是显存带宽的两倍，那是从L2里读的；冷的时候，只有214GB。`lm_head`的权重有56MB，比L2大得多，冷热没有区别。下面的数都是冷的。fp16下：

```
一、float16，L2是冷的（每格：耗时和GB/s）
形状                cuBLAS        一个线程        一个warp          向量化
q              5.42us  123    105.5us    6     4.80us  139     4.32us  154
k              3.95us   56     81.7us    3     3.37us   66     2.88us   77
gate           9.97us  178    105.4us   17     9.41us  188     8.82us  201
down           9.22us  192    282.5us    6     8.60us  206     8.29us  214
lm_head       239.4us  237     1.18ms   48    234.3us  242    221.2us  256
一步合计       1.68ms         27.20ms          1.55ms          1.43ms
一步decode的线性层要读269.0MB权重，按每秒239GB算最快1.13ms
```

一个线程一个输出的写法，慢了五倍到二十几倍，不合并访存的代价又一次摆在眼前。一个warp一个输出，就已经和cuBLAS差不多，每个形状都还略快一点；加上向量化读取，每个形状都比cuBLAS快，`lm_head`达到了每秒256GB，比第3章量到的大块拷贝还快，已经到了显存的极限。

最后一行把每个形状按它在一步decode里出现的次数加起来：q和o、k和v、gate和up每层各两次，down一次，30层，再加一次`lm_head`。一步decode的线性层要读269MB权重，按每秒239GB算最快1.13毫秒；cuBLAS要1.68毫秒，自己写的向量化版本1.43毫秒，到了上限的八成左右。fp32下也是一样：

```
一、float32，L2是冷的（每格：耗时和GB/s）
形状                cuBLAS        一个线程        一个warp          向量化
q              10.8us  123    289.9us    5     9.37us  142     9.73us  137
k              7.76us   57    118.2us    4     4.48us   99     4.24us  105
gate           17.6us  202    110.4us   32     15.4us  230     15.0us  236
down           15.4us  231    289.6us   12     14.8us  239     14.8us  240
lm_head       450.7us  252     1.36ms   83    428.0us  265    420.5us  270
一步合计       3.08ms         41.16ms          2.63ms          2.60ms
一步decode的线性层要读537.9MB权重，按每秒239GB算最快2.25ms
```

向量化的版本2.60毫秒，上限2.25毫秒，到了上限的近九成；cuBLAS是3.08毫秒。

离上限还差的那一截，主要在小的形状上。k只有192行，fp16下不到0.3MB，192个warp、48个block，一下子就分完了，T4的40个SM里，每个SM只有一两个block，同时在路上的请求不够多；整个kernel也只要两三微秒，固定开销占了大头。每层有两个这样的小线性层，30层就是60次。要再快，就得把几个线性层合成一个，比如把q、k、v三个合成一个576乘960的矩阵，这留到第11章。

一个block放几个warp，影响不大：

```
二、向量化，一个block放几个warp（fp16，冷）
每block               gate         lm_head
1个warp        10.9us  163    223.3us  254
2个warp        9.84us  180    220.7us  257
4个warp        10.0us  177    220.9us  257
8个warp        10.1us  175    221.5us  256
16个warp       10.5us  169    223.2us  254
32个warp       10.9us  162    229.2us  248
```

在gate上，2到4个warp最好，`lm_head`上几乎没有区别。`kernels.py`默认用4个warp，128个线程。



## 接回引擎

接回引擎，`check_engine.py`这一次改看decode第一步的logits，因为prefill时线性层仍然走cuBLAS：

```
生成60个词元；logits是decode第一步的，和PyTorch原来的写法比
精度     写法          和CPU fp32相同  和PyTorch相同  logits最大差
float32  PyTorch原来的           60            60     0.000e+00
float32  自己写的EXACT           60            60     1.526e-05
float32  自己写的默认            60            60     1.717e-05
float16  PyTorch原来的           60            60     0.000e+00
float16  自己写的EXACT           33            33     1.953e-02
float16  自己写的默认            60            60     3.125e-02
```

在fp32下全部相同，logits差在 $10^{-5}$ 量级。fp16下，默认的写法60个词元全同，`EXACT`的写法却在第34个词元分了叉。这是第4章见过的那个第34个词元，`EXACT`现在只管得了`silu_mul`和`rope`，别的kernel求和的顺序都变了，它和默认写法的差别只剩下那两处舍入，结果却一个跟到了底、一个提前分叉。fp16下生成的词元在哪里分叉，几乎是运气，这一点前面已经说过好几次了。

最后，`step.py`比较三种写法：PyTorch原来的；四个kernel，线性层仍走cuBLAS；再加上自己写的GEMV。fp16的结果是：

```
PyTorch原来的：每步启动 1420 个kernel
线性层用cuBLAS：每步启动 633 个kernel
加上GEMV：每步启动 633 个kernel

交替量5轮（每轮每种写法各量30次取中位数）；每格是一个一个发 / CUDA Graph
轮             PyTorch原来的        线性层用cuBLAS              加上GEMV
1          37.08ms    6.96ms     23.26ms    3.07ms     29.36ms    2.81ms
2          37.39ms    5.04ms     34.38ms    3.09ms     22.01ms    2.81ms
3          36.26ms    5.02ms     22.93ms    3.07ms     22.02ms    2.81ms
4          37.67ms    5.02ms     23.21ms    3.09ms     22.16ms    2.81ms
5          38.00ms    5.03ms     30.14ms    3.08ms     31.75ms    2.81ms
中位数     37.39ms    5.03ms     23.26ms    3.08ms     22.16ms    2.81ms
```

每步的kernel个数没有变，cuBLAS的GEMV本来也是一个kernel。CUDA Graph里，一步从3.08毫秒降到了2.81毫秒，省了0.27毫秒，和`bench_gemv.py`算出来的cuBLAS和向量化版本之差，1.68减1.43，0.25毫秒，几乎一样。事先在单个kernel上算的账，放进引擎也对得上。fp32下：

```
交替量5轮（每轮每种写法各量30次取中位数）；每格是一个一个发 / CUDA Graph
轮             PyTorch原来的        线性层用cuBLAS              加上GEMV
1          32.88ms    7.89ms     23.43ms    4.03ms     22.11ms    3.77ms
2          33.40ms    5.46ms     31.03ms    4.03ms     29.54ms    3.76ms
3          33.38ms    5.46ms     23.55ms    4.04ms     22.47ms    3.77ms
4          33.47ms    5.46ms     23.55ms    4.04ms     22.33ms    3.76ms
5          44.37ms    7.79ms     23.74ms    4.03ms     28.83ms    3.77ms
中位数     33.40ms    5.46ms     23.55ms    4.03ms     22.47ms    3.77ms
```

录进CUDA Graph，一步从4.03毫秒降到3.77毫秒。一个一个发的时候，两种精度都快了1毫秒左右：fp16从23.26毫秒降到22.16毫秒。少的这1毫秒，是GPU上省下的0.27毫秒，还是CPU这边调用的开销本来就不同，这一回分不清楚，不过一个一个发时，GPU上的那点差别本来就被CPU的开销盖住了。

到这里，一步decode在CUDA Graph里是2.81毫秒，其中线性层1.4毫秒左右，已经离上限不远；剩下的一半，是每层十几个kernel的固定开销，以及注意力本身的两次矩阵乘法。



## 本章小结

在decode时，线性层都是矩阵乘向量，算术强度只有1，速度完全取决于读权重。一个线程算一个输出，相邻的线程读相隔一整行的地址，慢了五倍到二十几倍；一个warp算一个输出，合并访存，最后用warp shuffle求和，就和cuBLAS差不多；再让每个线程一次读16字节，每个形状都比cuBLAS快，大的形状达到了显存的极限。核对时，一个warp一个输出的写法在几个形状上和cuBLAS逐位相同，cuBLAS用的很可能也是同样的办法。

测GEMV要让L2保持冷，否则会量到比显存还快的“带宽”。冷的L2下，一步decode的线性层要1.43毫秒，上限是1.13毫秒，cuBLAS是1.68毫秒；放进引擎，CUDA Graph里一步从3.08毫秒降到2.81毫秒，和事先算的账对得上。剩下的差距主要在k、v这样的小矩阵上，要靠把几个线性层合成一个来解决。下一章写prefill时的矩阵乘矩阵，它不再受限于带宽，而是受限于算力。
