# 访存：RoPE

![cover](../aigc/ch05.webp)

> 曼彻斯特宝贝 / 冯·诺依曼架构机（Manchester Baby / EDVAC, 1948-1949年）：确立了“存储程序”架构（指令和数据存在同一个存储器里），统治了此后七十多年的 CPU 设计。

上一章的`silu_mul`，每个输出只用到两个输入里同一位置的数，线程和数据一一对应，怎么写都不会错。这一章的RoPE也是逐元素的，每个输出只依赖很少几个输入，但它要成对地读数据：第 $j$ 个数要和第 $j+32$ 个数配成一对一起转。成对读，就带出了一个问题：线程和数据怎样对应。对应得好，GPU一次就能把一个warp要的数据全部取回来；对应得不好，同样的计算会慢几十倍。这就是**合并访存**（Memory Coalescing），写GPU程序时最要紧的一件事。

本章的代码在`code/book/ch05/`下面。新的kernel在`rope.cu`里，上一章的`silu_mul.cu`原样保留，两个文件共用的头文件和精度转换挪进了`common.cuh`，`kernels.py`把三个文件拼起来一起编译。`model.py`里的`rope`和`silu_mul`都换成了自己写的。



## RoPE是怎样配对的

旋转位置编码（RoPE）在第1章里只是一个函数，这里把它算的东西写清楚。每个头的向量有64维，前32维和后32维一一配对，第 $j$ 维和第 $j+32$ 维是一对，看成平面上的一个点，按一个角度 $\theta_{t,j}$ 旋转：

$$
\begin{aligned}
y_j &= x_j \cos\theta_{t,j} - x_{j+32} \sin\theta_{t,j} \\
y_{j+32} &= x_{j+32} \cos\theta_{t,j} + x_j \sin\theta_{t,j}
\end{aligned}
$$

角度 $\theta_{t,j} = t \cdot \omega_j$ 由词元的位置 $t$ 和这一对的频率 $\omega_j = 100000^{-2j/64}$ 决定。位置不同，转的角度不同，注意力里两个向量做内积时，结果就只和它们的位置差有关。`model.py`在建模型时把所有位置的 $\cos$ 和 $\sin$ 算成两张(2048, 64)的表，后32列和前32列一样，PyTorch的写法是：

```python
def rope(x, cos, sin):
    """(H, T, 64) -> (H, T, 64)：前32维和后32维两两配对旋转。"""
    if USE_KERNELS and x.is_cuda:
        return kernels.rope(x, cos, sin, exact=EXACT)
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin
```

前三行是这一章新加的，先不管。后面两行把后32维取负、和前32维拼成`rotated`，再算`x * cos + rotated * sin`。第1章数过，这两行在GPU上是5个kernel：取负、拼接、两个乘法、一个加法，每个kernel都要把整个数组读一遍、写一遍。合成一个kernel，只需读一遍`x`和两张表，写一遍输出。



## 一个线程转一对

自己写的kernel让一个线程负责一对数，一行64个数正好由32个线程处理，也就是一个warp。第 $g$ 个线程处理第 $g/32$ 行的第 $g \bmod 32$ 对：

```cuda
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
```

输入`x`的形状是(H, T, 64)，但它在内存里不一定是这样排的。引擎里的`q`和`k`由线性层算出来，在内存里是(T, H, 64)，再转置成(H, T, 64)给注意力用，转置不搬数据，只是换了一种看法。所以kernel不假设`x`是连续的，而是用`sh`、`st`两个步长找到第 $h$ 个头、第 $t$ 个位置的那一行，最后一维要求是连续的。输出一律写成连续的(H, T, 64)。 $\cos$ 和 $\sin$ 只读前32列，后32列的值是一样的。

真正的旋转在`rotate`里：

```cuda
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
```

默认的写法就是上面的公式，fp32下算完，最后舍入一次。`exact`为真时，照PyTorch的做法，两个乘积各自舍入成`T`，相加以后再舍入一次，用意和上一章`silu_mul`的`twice`一样：让结果和PyTorch逐位相同，作为最严格的核对。

这里还有一个上一章没碰到的细节。即使是fp32，舍入本身不改变任何值，默认写法也不会和PyTorch逐位相同：`nvcc`默认会把`a * c - b * s`这样的式子编译成一条**FMA**（Fused Multiply-Add，融合乘加）指令，乘法的结果不舍入，直接加上去，最后才舍入一次。这样更快也更准，但和PyTorch分开做的乘法、加法不一样。`__fmul_rn`和`__fadd_rn`是CUDA提供的函数，各自只做一次乘法或加法、按就近舍入，编译器不会把它们合并，于是`exact`的写法在fp32下也和PyTorch一步不差。



## 核对

脚本`check_rope.py`准备了和引擎里一样的输入，(T, 9, 64)的随机数转置成(9, T, 64)，用和`model.py`同样的方法建表，比较五种算法：PyTorch原来的写法，自己写的`exact`和默认两种，不合并访存的版本（下一节讲），以及不读表、在kernel里现算角度的版本（后面讲）。以fp64、用精确的角度算出的结果为准。fp32、decode的形状：

```
float32，(9, 1, 64)，位置从128开始，一共576个数
算法              和PyTorch不同    平均误差    最大误差
PyTorch                       0    2.23e-07    6.75e-06
自己写的，exact               0    2.23e-07    6.75e-06
自己写的，默认              126    2.21e-07    6.75e-06
不合并，exact                 0    2.23e-07    6.75e-06
现算角度                    203    2.20e-07    6.75e-06
```

两个`exact`的版本都和PyTorch一个数不差。默认的写法有两成多的数和PyTorch不同，误差却几乎一样，这是FMA少舍入一次的结果，在fp32下微不足道。fp16、prefill的形状：

```
float16，(9, 128, 64)，位置从0开始，一共73,728个数
算法              和PyTorch不同    平均误差    最大误差
PyTorch                       0    2.02e-04    2.84e-03
自己写的，exact               0    2.02e-04    2.84e-03
自己写的，默认           16,522    1.67e-04    1.69e-03
不合并，exact                 0    2.02e-04    2.84e-03
现算角度                 20,500    1.39e-04    1.07e-03
```

到了fp16，差别就显出来了。默认的写法少舍入了两次，平均误差从2.02e-04降到1.67e-04，最大误差从2.84e-03降到1.69e-03。现算角度的版本更准：表是按模型的精度存的，fp16下 $\cos$ 和 $\sin$ 本身就有误差，现算的角度一直是fp32。



## 合并访存

上面五种算法里，“不合并”的版本算的东西和合并的版本完全一样，结果也逐位相同，区别只在于哪个线程处理哪个数。合并的版本里，第 $g$ 个线程处理第 $g/32$ 行的第 $g \bmod 32$ 对，一个warp的32个线程处理同一行的32对；不合并的版本反过来，第 $g$ 个线程处理第 $g \bmod R$ 行的第 $g/R$ 对， $R$ 是总行数，一个warp的32个线程处理相邻32行的同一对：

```cuda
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
```

两个kernel只差了`row`和`j`那一行。`bench_rope.py`在一个大数组上量这两种写法：9个头，16384个位置，fp32下读写约80MB。时间都用CUDA Graph量，是GPU上的时间：

```
float32，(9, 16384, 64)，读写79.7MB
                                    耗时         带宽
一、线程怎样对应数据
合并：相邻线程读同一行           451.2us      177GB/s
不合并：相邻线程读不同行         11.81ms        7GB/s
```

只是把下标换了一下，慢了26倍。fp16下差得更多，35倍：

```
float16，(9, 16384, 64)，读写39.8MB
                                    耗时         带宽
一、线程怎样对应数据
合并：相邻线程读同一行           231.6us      172GB/s
不合并：相邻线程读不同行          8.07ms        5GB/s
```

原因在于显存是怎样读的。GPU读显存，不是一个字节一个字节地读，而是一块一块地读：最小的单位是32字节，叫一个**扇区**（Sector）。一个warp的32个线程同时发出读请求，硬件先把这32个地址按扇区合并，再去显存里取。合并的版本里，32个线程读同一行相邻的32个fp32数，正好是128字节、4个扇区，取回来的每个字节都有用。不合并的版本里，32个线程读的是32行里的同一个位置，相邻两个地址差了一整行256字节，每个线程的4个字节各落在一个不同的扇区里，取回32个扇区、1024字节，只用上了128字节，八分之七是白搬的。fp16下每个数只有2个字节，只能用上十六分之一，所以更慢。实测比这个八倍、十六倍还要慢不少，说明浪费的不只是带宽，同时在路上的请求太多，也会让显存的效率进一步下降，这里不深究。下图把两种对应方式画在一起，为了画得下，一个warp只画了8个线程：

<img src="../images/ch05/coalesce.png" alt="coalesce" width="781" />


这条规则可以记成一句话：**一个warp里相邻的线程，要读写相邻的地址**。上一章的`silu_mul`天然满足它，所以随手一写就跑满了带宽；这一章要特意安排线程和数据的对应关系才能满足。合并的版本跑到了每秒177GB，比`silu_mul`的248还差一些。这个kernel每个线程要读四个不同的数组，还要做整数除法和取余来算下标，在GPU上都不便宜，第8章讲向量化读取时会回来再看。



## 布局：转置的输入

引擎里的输入是(T, 9, 64)转置过来的视图，同一个头相邻两个位置的行，在内存里隔着9行。这会不会也让访存变差？`bench_rope.py`的第二部分比较了两种输入：连续的(9, T, 64)，以及引擎里那样转置过来的视图。fp32下：

```
二、输入的布局
自己写的，(9, T, 64)连续         461.7us      173GB/s
自己写的，(T, 9, 64)转置         486.9us      164GB/s
PyTorch，(9, T, 64)连续           1.93ms       41GB/s
PyTorch，(T, 9, 64)转置           1.81ms       44GB/s
```

几乎没有区别，转置的只慢了5%左右，fp16下是9%。原因是每一行的64个数在内存里始终是连续的，一个warp读的是一整行，合并访存只关心一个warp内部的地址，行和行之间怎样排列，影响不大。只有最内层那一维的布局，才是要紧的。

顺便看一下PyTorch。同样的数组，它要1.93毫秒，是我们的4倍多，那是5个kernel、5遍读写的代价。



## 读表，还是现算

$\cos$ 和 $\sin$ 的表要从显存里读，每一行要读两张表各32个数。另一种办法是不要表，每个线程按自己的位置和频率现算角度，再算 $\cos$ 和 $\sin$ 。现算要做一次幂运算和一次`sincosf`，都比乘加贵得多，但省下了读表：

```
三、cos和sin：读表还是现算
读表                             460.7us      173GB/s
现算                             383.9us      197GB/s
三、cos和sin：读表还是现算
读表                             232.3us      172GB/s
现算                             334.2us      113GB/s
```

前两行是fp32，后两行是fp16。fp32下现算更快，384微秒对461微秒；fp16下反过来，现算要334微秒，比读表的232微秒慢了不少。两个精度下，现算的时间差不多，330到380微秒，说明它的瓶颈在计算上，每个线程的那几次超越函数，和数据多少关系不大；读表的版本受限于带宽，fp16的数据少了一半，时间也少了一半。fp32下搬数据比计算慢，fp16下计算比搬数据慢，这正是第3章roofline的两条线：同一个kernel，换一种精度，就可能从屋顶的一边跑到另一边。

不过这些都是16384个位置的大数组。decode时只有一个词元，`bench_rope.py`的最后一部分量了引擎里真正的大小，`q`有9个头，`k`有3个头：

```
四、decode：一个词元，q是(9, 1, 64)，k是(3, 1, 64)
                 PyTorch  自己写的      现算
float32 9个头    16.4us    1.64us    2.17us
float32 3个头    9.90us    1.42us    1.79us
float16 9个头    11.3us    1.36us    1.76us
float16 3个头    9.22us    1.30us    1.63us
```

在这个大小上，PyTorch的5个kernel要9到16微秒，自己写的只要1.3到1.6微秒，又是固定开销的那个量级。现算比读表还慢一点，这么小的数据，读表几乎不花时间，现算的那几次超越函数反而成了负担。引擎里用的是读表的版本：decode时它更快，`model.py`里的表也已经现成了。现算版本的好处主要在精度上，fp16下平均误差比PyTorch的写法小了三分之一，这对一个推理引擎来说不算要紧。



## 接回引擎

接回引擎只需一处：`model.py`里的`rope`在GPU上调用`kernels.rope`。上一章的开关`TWICE`改名叫`EXACT`，同时管`silu_mul`和`rope`两个kernel。`check_engine.py`用三种写法各生成60个词元：PyTorch原来的写法，自己写的`EXACT`，以及自己写的默认写法。每种都和CPU上的fp32、和GPU上PyTorch原来的写法各比一次，再看prefill最后一个位置的logits和PyTorch原来的写法最大差多少：

```
生成60个词元；logits是prefill最后一个位置，和PyTorch原来的写法比
精度     写法          和CPU fp32相同  和PyTorch相同  logits最大差
float32  PyTorch原来的           60            60     0.000e+00
float32  自己写的EXACT           60            60     0.000e+00
float32  自己写的默认            60            60     1.621e-05
float16  PyTorch原来的           60            60     0.000e+00
float16  自己写的EXACT           60            60     0.000e+00
float16  自己写的默认            60            60     5.273e-02
```

用`EXACT`的写法，fp32和fp16下都和PyTorch逐位相同，logits的差是0。两个kernel放进30层、一层一层地算下去，一个数都没有变，说明这两个kernel在引擎里的用法也没有问题。默认的写法，fp16下logits最大差了0.05，生成的60个词元却全部相同。上一章只换了`silu_mul`，fp16的默认写法在第34个词元就分了叉，这一章又换了`rope`，反而一路跟到了底。这再一次说明，fp16下生成的词元在哪里分叉，几乎是运气，不能拿来比较哪种写法更准。

每步decode，30层、每层的`q`和`k`各一次RoPE，原来是5个kernel，现在是1个，一共少了240个，加上上一章`silu_mul`的30个，一共少了270个。`step.py`和上一章一样，交替量5轮，fp16的结果是：

```
PyTorch原来的：每步启动 1420 个kernel
自己写的：每步启动 1150 个kernel

交替量5轮（每轮每种写法各量30次取中位数）
轮    PyTorch原来的              自己写的
      一个一个发  CUDA Graph     一个一个发  CUDA Graph
1        37.01ms      9.37ms        33.94ms      4.28ms
2        50.31ms      7.97ms        34.56ms      4.27ms
3        37.25ms      5.03ms        33.94ms      4.26ms
4        37.44ms      5.03ms        34.57ms      4.25ms
5        37.37ms      5.02ms        44.77ms      5.28ms
中位数   37.37ms      5.03ms      34.56ms      4.27ms
```

在CUDA Graph里，一步从5.03毫秒降到4.27毫秒，省了0.76毫秒，差不多是270个kernel、每个两微秒多的固定开销。一个一个发的时候，这一次终于快了：从37.37毫秒降到34.56毫秒，省了2.8毫秒。fp32也是一样的趋势：

```
PyTorch原来的：每步启动 1238 个kernel
自己写的：每步启动 968 个kernel

交替量5轮（每轮每种写法各量30次取中位数）
轮    PyTorch原来的              自己写的
      一个一个发  CUDA Graph     一个一个发  CUDA Graph
1        44.27ms      8.87ms        43.17ms      4.90ms
2        32.99ms      5.46ms        32.19ms      4.74ms
3        33.31ms      5.46ms        30.10ms      4.74ms
4        32.98ms      5.46ms        30.00ms      4.74ms
5        33.61ms      5.46ms        40.95ms      5.19ms
中位数   33.31ms      5.46ms      32.19ms      4.74ms
```

录进CUDA Graph，一步从5.46毫秒降到4.74毫秒。一个一个发的中位数只差了1.1毫秒，因为自己写的那一列有两轮碰上了Colab变慢；看中间几轮比较平稳的，第3、第4轮，差了3毫秒左右，和fp16一样。



## 调用一次要多久

上一章留下了一个问题：只换了`silu_mul`，一个一个发的时候反而慢了1毫秒多，我们猜是调用自己写的C++函数太慢。这一章的`call_cost.py`专门量了一下：每种调用连续做2000次，最后同步一次，除以2000。GPU执行一个小kernel只要两微秒多，比CPU发它快，所以量到的基本是CPU这边的时间。从什么也不做的Python函数开始，一层一层往上加：

```
fp16，decode的大小，每种调用2000次取平均，5遍里取最快的一遍
Python空函数                          0.08us
C++空函数noop                         1.21us
torch.empty_like                      2.91us
g * u（一个PyTorch kernel）           8.05us
F.silu(g) * u（两个）                 17.4us
自己写的silu_mul，直接调              13.4us
自己写的silu_mul，经kernels.py        14.7us
PyTorch的rope（五个kernel）           63.7us
自己写的rope                          16.2us
```

从Python进入一个什么也不做的C++函数，只要1.21微秒；分配一个空的张量，2.91微秒；PyTorch启动一个乘法kernel，8.05微秒。自己写的`silu_mul`，直接调是13.4微秒，经过`kernels.py`那一层Python包装是14.7微秒，比PyTorch的两个kernel加起来的17.4微秒还要少。上一章的猜测错了：调用自己写的kernel并不比PyTorch慢。

那么上一章一个一个发时多出来的那1毫秒多，原因只能在别处，比如测量的顺序：每一轮都是先量PyTorch的写法，再量自己写的。这一章的RoPE省下的时间足够多，把这一点掩盖了。到底是什么原因，现在还说不清楚，第11章把所有kernel接回引擎时，会用profiler把CPU这一边看清楚。

这张表还解释了这一章省下的时间。PyTorch的RoPE是5个kernel，CPU要63.7微秒，自己写的只要16.2微秒，每次省47微秒左右，每步60次，正好是2.8毫秒，和`step.py`在fp16下量到的一致。一个一个发的时候，时间几乎全花在CPU上，少发一个kernel，就少花八微秒左右。



## 本章小结

这一章写了RoPE的kernel，一个线程转一对数，一行64个数由一个warp处理。它学到的最重要的一课是合并访存：GPU读显存以32字节的扇区为单位，一个warp里相邻的线程读相邻的地址，取回来的每个字节都有用；同样的计算，只把线程和数据的对应关系反过来，就慢了二三十倍。只要每一行在内存里是连续的，行和行之间怎样排，影响不大，所以引擎里转置过来的`q`和`k`可以直接用。

核对上，`exact`的写法用`__fmul_rn`和`__fadd_rn`挡住编译器的FMA合并，和PyTorch逐位相同；放进引擎，两个kernel一起，logits和PyTorch一个数不差。默认的写法少舍入几次，fp16下更准。读表还是现算，取决于这个kernel在roofline的哪一边：大数组的fp32下现算更快，fp16下读表更快，decode时读表更快。

每步decode少了270个kernel，CUDA Graph里快了0.7毫秒多，一个一个发时快了将近3毫秒。`call_cost.py`还纠正了上一章的一个猜测：调用自己写的kernel，CPU这边并不比PyTorch的运算慢。下一章换掉RMSNorm，它不再是逐元素的了：576个数要合起来求一个平方和，线程之间第一次需要合作。
