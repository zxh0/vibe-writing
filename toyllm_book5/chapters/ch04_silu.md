# 第一个kernel：SiLU

![cover](../aigc/ch04.webp)

> ENIAC（电子数值积分计算机, 1946年）：第一台通用电子数字计算机，算力较机电时代提升了数千倍，但需要靠物理插线“编程”。

前三章只看不动手：第一章写出了引擎，第二章弄清楚了CPU怎样指挥GPU，第三章给每个算子算出了速度的上限。从这一章开始，我们自己写kernel，一个一个地换掉PyTorch替我们启动的那些。

第一个要换的是`silu_mul`，也就是SwiGLU的后半段：把gate那一路过一遍SiLU，再和up那一路逐个相乘。它是整个模型里最简单的算子：每个输出只依赖两个输入里同一位置的那两个数，元素之间互不相干。正因为简单，写它的时候不用操心算法，可以把注意力全放在CUDA本身上：kernel怎样写，怎样编译，怎样从Python调用，成千上万个线程怎样分工。

本章的代码在`code/book/ch04/`下面。CUDA源码都在`silu_mul.cu`里，`kernels.py`负责把它编译成Python能调用的模块，`model.py`是第一章的引擎，只把`silu_mul`换成了自己写的。



## 写一个kernel，从Python调用它

先不管乘法，只写SiLU本身：

$$
\mathrm{silu}(x) = \frac{x}{1 + e^{-x}}
$$

在CUDA里，一个kernel就是一个前面带`__global__`的C++函数。它在GPU上执行，但不是执行一次，而是同时启动成千上万份，每一份叫一个**线程**（Thread）。每个线程跑的是同一段代码，区别只在于它知道自己是第几个，于是去处理不同的数据。SiLU的kernel，加上从PyTorch调用它的那个函数，一共二十来行：

```cuda
__global__ void silu_kernel(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // 我是第几个线程
    if (i < n) {                                     // 多出来的线程什么也不做
        float v = x[i];
        out[i] = v / (1.0f + expf(-v));
    }
}

torch::Tensor silu(torch::Tensor x, int64_t threads) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "x要在GPU上，且连续");
    TORCH_CHECK(x.scalar_type() == torch::kFloat, "silu只支持fp32");
    auto out = torch::empty_like(x);
    int n = x.numel();
    int blocks = (n + threads - 1) / threads;        // 向上取整
    auto stream = at::cuda::getCurrentCUDAStream();
    silu_kernel<<<blocks, threads, 0, stream>>>(
        x.data_ptr<float>(), out.data_ptr<float>(), n);
    return out;
}
```

先看下面的`silu`函数，它在CPU上执行。参数和返回值都是`torch::Tensor`，也就是C++这一边的PyTorch张量。它先检查输入在GPU上、在内存里是连续的、精度是fp32，再分配一个同样大小的输出，然后用三重尖括号`<<<...>>>`启动kernel。尖括号里的前两个数，说的是要启动多少个线程：线程按**block**（线程块）分组，每个block有`threads`个线程，一共`blocks`个block。元素一共`n`个，每个线程算一个，所以block的个数是`n`除以`threads`、向上取整。第三个数是共享内存的大小，第6章才用到，这里是0；第四个数是stream，用的是PyTorch当前的那条，这样我们的kernel和PyTorch自己的kernel排在同一个队列里，前后顺序不会乱，第3章用过的CUDA Graph也能把它录进去。

再看上面的`silu_kernel`，它在GPU上执行。第一行算出这个线程负责第几个元素：`blockIdx.x`是它所在的block的编号，`blockDim.x`是每个block有多少个线程，`threadIdx.x`是它在block里的编号。这三个变量由CUDA自动提供，每个线程看到的值不同。算出`i`以后，读一个数，算一次SiLU，写回去，就结束了。

写好的C++代码要编译以后才能用。PyTorch自带一个工具`load_inline`，把一段C++源码字符串交给它，它调用NVIDIA的编译器`nvcc`编译，链接上PyTorch的库，再作为一个Python模块加载进来：

```python
SRC = Path(__file__).with_name("silu_mul.cu").read_text()

# load_inline要知道哪些C++函数需要暴露给Python，以及它们的声明
DECL = """
torch::Tensor silu(torch::Tensor x, int64_t threads);
std::vector<torch::Tensor> whoami(int64_t n, int64_t threads);
torch::Tensor silu_mul(torch::Tensor gate, torch::Tensor up, int64_t threads,
                       bool twice);
"""

_module = None
compile_seconds = None


def module():
    global _module, compile_seconds
    if _module is None:
        from torch.utils.cpp_extension import load_inline
        t0 = time.perf_counter()
        _module = load_inline("toyllm_ch04", cpp_sources=DECL,
                              cuda_sources=SRC,
                              functions=["silu", "whoami", "silu_mul"])
        compile_seconds = time.perf_counter() - t0
    return _module
```

除了CUDA源码，`load_inline`还要一份声明，告诉它哪些函数要暴露给Python。编译结果会缓存在`~/.cache/torch_extensions`下面，源码不变，下次就直接加载。`first_kernel.py`第一步就是编译，在T4上的结果是：

```
$ python book/ch04/first_kernel.py
一、load_inline编译并加载，用了 89.3s
```

一分半钟，主要花在编译PyTorch的那些头文件上，我们自己的几十行代码几乎不占时间。每改一次`.cu`文件就要再等这么久，这是用`load_inline`写CUDA最大的不便。第12章开始的Triton也要编译，但它不经过`nvcc`和PyTorch的头文件，快得多。



## grid、block和thread

一次启动的所有block合起来，叫一个**grid**。为什么要分成两级，而不是直接说“启动多少个线程”？因为GPU的硬件就是分两级的。第2章`device_info.py`量到，T4有40个SM，每个SM是一个独立的小处理器。一个block里的线程总是被放到同一个SM上执行，它们可以共享这个SM上的一小块内存，也可以互相等待；不同block之间则互不相干，GPU可以按任意顺序、在任意SM上执行它们。这一章的kernel用不上block内的合作，分成block只是为了把活分给40个SM。

元素个数不一定是每个block线程数的整数倍。`whoami`这个kernel不做计算，只让每个线程把自己的`blockIdx.x`、`threadIdx.x`和算出来的`i`记下来。让它处理10个元素，每个block 4个线程：

```
三、n=10，每个block 4个线程，一共 12 个线程
   blockIdx.x  threadIdx.x       i
            0            0       0    算第0个
            0            1       1    算第1个
            0            2       2    算第2个
            0            3       3    算第3个
            1            0       4    算第4个
            1            1       5    算第5个
            1            2       6    算第6个
            1            3       7    算第7个
            2            0       8    算第8个
            2            1       9    算第9个
            2            2      10    i >= n，什么也不做
            2            3      11    i >= n，什么也不做
```

把10除以4、向上取整，得到3，所以启动了3个block、12个线程。第0个block的4个线程算第0到3个元素，第1个block算第4到7个，第2个block只有前两个线程有活干，后两个线程算出的`i`是10和11，超出了范围。这就是`silu_kernel`里那个`if (i < n)`的用处：没有它，这两个线程会读写数组外面的显存，轻则结果错，重则程序崩溃。这种多出来的线程只出现在最后一个block里，个数比一个block的线程数还少，浪费可以忽略。下图画出了这12个线程和10个元素的对应关系：

<img src="../images/ch04/threads.png" alt="threads" width="812" />




## 和PyTorch核对

写完kernel，第一件事是核对。`first_kernel.py`准备了100多万个随机数，乘上10，让它们分布得开一些，再加上几个特殊的值：正负零，很小的数，很大的正数和负数，正负无穷。自己写的`silu`和PyTorch的`F.silu`各算一遍：

```
二、1,000,012个数，和F.silu逐位相同的有 1,000,012个
   最大绝对误差 0.000e+00
   silu(       0) = 0            F.silu: 0
   silu(      -0) = -0           F.silu: -0
   silu(   1e-30) = 5e-31        F.silu: 5e-31
   silu(      88) = 88           F.silu: 88
   silu(     -88) = -5.32805e-37 F.silu: -5.32805e-37
   silu(     100) = 100          F.silu: 100
   silu(    -100) = -0           F.silu: -0
   silu(     inf) = inf          F.silu: inf
   silu(    -inf) = nan          F.silu: nan
```

全部逐位相同，连特殊值的结果也一样。 $x=-100$ 时， $e^{100}$ 超出了fp32的范围，变成了无穷大，于是结果是负零； $x=-\infty$ 时，分子分母都是无穷大，结果是NaN，PyTorch也一样。逐位相同不是巧合：PyTorch的SiLU kernel用的就是同一个公式，同样是fp32的除法和`expf`，舍入的地方一模一样。后面的算子不会都这么幸运，到了RMSNorm，求和的顺序一变，结果就只能做到“很接近”了。



## 测速：一个block多少个线程

上一章说过，SiLU这样的逐元素算子，强度远低于拐点，速度只取决于搬数据。`bench_silu.py`让1600多万个fp32数过一遍SiLU，读写一共134MB，每个block的线程数从32试到1024，用第3章的`graph_time`量GPU上的时间：

```
一、silu，fp32，16,777,216个数，读写134MB
 每个block   block个数      耗时        带宽
        32     524,288    1.47ms       91GB/s
        64     262,144   541.3us      248GB/s
       128     131,072   539.4us      249GB/s
       256      65,536   538.8us      249GB/s
       512      32,768   540.0us      249GB/s
      1024      16,384   542.5us      247GB/s
```

从64个线程开始，带宽都是每秒248GB左右，和第3章实测的拷贝带宽一样，已经到顶了。这个二十来行的kernel，没做任何优化，就跑满了显存带宽。原因也简单：每个线程读4个字节、写4个字节，相邻的线程读写相邻的地址，正是显存最喜欢的访问方式，下一章会细讲这一点。

只有每个block 32个线程时，时间是别的配置的两倍多，带宽只有每秒91GB。一个SM上同时能驻留的block个数是有上限的，T4这一代是16个，32个线程一个block，一个SM上最多只有512个线程在跑，同时发出去的读请求不够多，填不满显存的带宽；另外，50多万个block，光是排队分配也要时间。具体的机制这里不展开，本书后面的kernel一律用足够大的block，避开这个问题。所以一般就用256个线程一个block，这也是`kernels.py`里的默认值。



## 融合：SiLU和乘法合成一个kernel

引擎里真正要的不是SiLU本身，而是`F.silu(gate) * up`。在PyTorch里，这是两个kernel：第一个读gate、写一个临时的结果，第二个读这个临时结果和up、写最终的输出。中间那个临时结果写到显存里，马上又读回来，完全是白搬的。把两步合成一个kernel，每个线程读gate和up各一个数，算完直接写输出：

```cuda
template <typename T>
__global__ void silu_mul_kernel(const T* gate, const T* up, T* out, int n,
                                bool twice) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = to_f(gate[i]);
        float s = g / (1.0f + expf(-g));
        if (twice) s = to_f(from_f<T>(s));         // 多舍入一次
        out[i] = from_f<T>(s * to_f(up[i]));
    }
}
```

这个kernel用了C++的模板，`T`可以是`float`、`__half`（fp16）或`__nv_bfloat16`（bf16）。不管输入是什么精度，读进来以后都先转成fp32，在fp32下算SiLU和乘法，最后才转回`T`写出去。`twice`这个参数先不管，默认是`false`，下一节再讲它。这种把几个算子合成一个kernel的做法叫**算子融合**（Kernel Fusion），本书后面还会反复用到。

融合能省多少？fp32下，PyTorch的两个kernel一共要读写5遍数组（读gate、写临时结果、读临时结果、读up、写输出），融合以后只要3遍。`bench_silu.py`在三种大小上比较两者：decode时的1536个数，prefill一次喂128个词元时的128乘1536个数，以及1600多万个数。“上限”是读写3遍数组按每秒239GB算的时间，“不同的数”是两者结果不同的元素个数：

```
二、silu_mul：PyTorch两个kernel，对比自己写的一个kernel
大小          精度         PyTorch  自己写的     上限  不同的数
1x1536        float32       3.53us    1.39us   0.08us         0
1x1536        float16       3.34us    1.33us   0.04us       424
128x1536      float32       5.32us    4.10us   9.87us         0
128x1536      float16       4.80us    4.02us   4.94us    52,422
16777216      float32       1.41ms   782.2us  842.4us         0
16777216      float16      691.8us   570.3us  421.2us 4,466,908
```

最大的那一行最能说明问题。fp32下，PyTorch要1.41毫秒，融合以后782微秒，快了1.8倍，比5遍对3遍的1.67倍还多一点。782微秒比按每秒239GB算的上限还快，实际达到了每秒257GB：239是前几章用大块拷贝量出来的数，一读一写；这个kernel读两遍写一遍，读多写少，显存的效率还要高一些。fp16下数据量减半，时间却没有减半，570微秒，只到上限的四分之三。每个线程只读写2个字节，读写的粒度太小了，第8章写矩阵乘向量时，会让一个线程一次读128位，把这一部分补回来。

第一行是decode时的情况，也是引擎里真正发生的情况：只有1536个数，读写不到20KB，上限不到0.1微秒。PyTorch的两个kernel要3.3到3.5微秒，融合以后1.3到1.4微秒。时间几乎全是第2章量过的那份固定开销，每个kernel两微秒上下，和数据多少无关。融合在这里省的不是带宽，而是一个kernel。中间那一行又碰到了第3章的L2缓存：128乘1536的fp32数组，三个加起来2.4MB，比4MiB的L2小，反复跑的时候一直在缓存里，所以实测比按显存带宽算的上限还快。

最后一列值得注意。fp32下两者一个数都不差，fp16下却有四分之一以上的数不同，三种大小都是这个比例。



## 舍入一次，还是两次

不同出在舍入上。PyTorch的`F.silu(g) * u`分两步：SiLU在fp32下算完，要先舍入成fp16，写进那个临时结果；乘法把它读出来，再转成fp32乘，乘完再舍入一次。融合的kernel里没有临时结果，SiLU的结果一直是fp32，只在最后舍入一次。两次舍入和一次舍入，最后一位常常不一样。

为了确认差别只来自舍入，而不是kernel写错了，`silu_mul`多了一个参数`twice`：设成`true`时，SiLU算完先舍入成`T`再转回fp32，也就是上面那行带注释的代码，和PyTorch一步不差。`rounding.py`拿100多万对fp16随机数，用三种算法各算一遍，再以fp64算出的结果为准，看谁更准：

```
一、1,048,576对随机数，fp16，以fp64的结果为准
算法                  平均误差     最大误差   和PyTorch不同
PyTorch，舍入两次     2.946e-04   1.654e-02             0
自己写的，舍入一次        2.241e-04   1.491e-02       272,554
自己写的，舍入两次        2.946e-04   1.654e-02             0
舍入一次比PyTorch更接近fp64的有 272,514个，更远的有 40个
```

舍入两次的版本和PyTorch一个数都不差，说明kernel本身没有问题，差别确实只在舍入上。舍入一次的版本平均误差小了四分之一，在27万多个和PyTorch不同的数里，几乎都是它更准。这在意料之中：舍入一次，是把fp32的结果直接取成最近的fp16，多舍入的那一次通常只会让误差变大。还有40个数反过来，是因为fp32的结果本身也不是精确的，偶尔多舍入一次，恰好把它推得离真正的答案更近了一点。



## 接回引擎

把`model.py`里的`silu_mul`换成自己写的，只改了一处：

```python
def silu_mul(gate, up):
    """(T, 1536) -> (T, 1536)：SwiGLU里门控的那一半。"""
    if USE_KERNELS and gate.is_cuda:
        return kernels.silu_mul(gate, up, twice=TWICE)
    return F.silu(gate) * up
```

模块里多了两个开关：`USE_KERNELS`设成`False`，就退回PyTorch原来的写法，方便在同一个进程里对比；`TWICE`设成`True`，就像PyTorch那样舍入两次。在CPU上，仍然走原来的写法。

在fp32下，生成的60个词元和CPU上的一字不差，prefill的logits相对误差和第1章一样：

```
和CPU上的fp32相比：前60个词元相同（共60个）
prefill最后一个位置的logits，相对误差 6.55e-07
```

换成fp16，默认舍入一次，却只有前33个词元相同，而第1章用PyTorch原来的写法，60个全同：

```
The key to making a program run fast is to make sure that the program is not
running in the background. This is especially true for programs that are
running in the background because the program is not being used by the user.

The first step in making a program run fast is to make sure that the program
is not running in the background

和CPU上的fp32相比：前33个词元相同（共60个）
prefill最后一个位置的logits，相对误差 1.26e-03
```

更准的算法，生成的文字反而更早和fp32分了叉。`rounding.py`的后半段把三种算法分别放进引擎，各生成60个词元：

```
二、fp16生成60个词元，和CPU上的fp32相比
PyTorch，舍入两次  前60个词元相同
自己写的，舍入一次     前33个词元相同
自己写的，舍入两次     前60个词元相同
```

舍入两次的版本和PyTorch完全一样，60个全同，舍入一次的才在第34个词元分叉。这并不说明舍入一次更差。贪婪生成每一步只取分数最高的词元，到了第34个词元，fp32认为接下来是“other programs”，fp16舍入一次的版本认为是“the user”，两个候选的分数大概非常接近，误差稍微一变，就换了一个。fp16加PyTorch的原写法能一路跟到第60个，也是运气好，没碰上这样的地方；prefill的logits误差，舍入一次的1.26e-03也和第1章的1.05e-03是同一个量级。一个元素更准，并不保证几千个运算累积以后、某一个提示词的结果也更准。

所以这两种舍入各有各的用处。舍入两次能和PyTorch逐位相同，是最严格的核对：一旦逐位相同，就可以放心kernel没有写错。舍入一次更准，引擎默认用它。往后的kernel大多做不到逐位相同，到了RMSNorm，求和的顺序一变，就只能比误差的大小了，生成的词元在fp16下早一点、晚一点分叉，都是正常的。



## 一步decode省了多少

每步decode有30层，每层一次`silu_mul`，换上融合的kernel，每步少启动30个kernel。`step.py`在同一个进程里，先数两种写法每步启动多少个kernel，再交替地量5轮：每一轮里，PyTorch原来的写法和自己写的各量一遍平常那样一个一个发的时间，以及整步录进CUDA Graph的时间。第一次跑的时候，两种写法是先后分开量的，Colab的机器时快时慢，结果忽高忽低，没法比；交替着量，两种写法碰上的快慢就差不多了。fp16的结果是：

```
PyTorch原来的：每步启动 1420 个kernel
自己写的：每步启动 1390 个kernel

交替量5轮（每轮每种写法各量30次取中位数）
轮    PyTorch原来的              自己写的
      一个一个发  CUDA Graph     一个一个发  CUDA Graph
1        39.18ms      9.36ms        40.61ms      5.19ms
2        38.85ms      5.01ms        40.25ms      4.94ms
3        40.31ms      5.01ms        56.26ms      8.82ms
4        39.65ms      5.04ms        40.77ms      4.94ms
5        39.09ms      5.01ms        39.72ms      4.94ms
中位数   39.18ms      5.01ms      40.61ms      4.94ms
```

每一轮里都有偶尔的一次慢得多，比如第1轮PyTorch的CUDA Graph和第3轮自己写的两列，取中位数就把它们排除了。在CUDA Graph里，一步从5.01毫秒降到4.94毫秒，省了0.07毫秒，正好是30个kernel、每个两微秒多的固定开销，和`bench_silu.py`在decode大小上量到的一致。fp32也一样，少了30个kernel，CUDA Graph里从5.45降到5.39毫秒：

```
交替量5轮（每轮每种写法各量30次取中位数）
轮    PyTorch原来的              自己写的
      一个一个发  CUDA Graph     一个一个发  CUDA Graph
1        33.97ms      8.87ms        34.80ms      5.43ms
2        34.57ms      5.45ms        35.19ms      5.39ms
3        35.13ms      5.45ms        46.03ms      8.20ms
4        34.23ms      5.45ms        35.63ms      5.38ms
5        35.03ms      5.45ms        35.54ms      5.38ms
中位数   34.57ms      5.45ms      35.54ms      5.39ms
```

可是一个一个发的时候，自己写的反而慢了，fp16从39.18毫秒变成40.61毫秒，fp32从34.57变成35.54毫秒，每一轮都是如此，不是噪声。少发了30个kernel，CPU这边却多花了1到1.4毫秒，摊到每次调用`silu_mul`上，是30到50微秒。按理说少发kernel，CPU应该更省事才对。一个自然的猜测是：从Python进入我们的C++函数，要经过`load_inline`生成的那一层绑定，检查参数，分配输出，这条路径没有PyTorch自己的运算那样精心优化。这个猜测对不对，下一章会专门量一量。

这也提醒了我们：一个kernel在GPU上快了，不等于引擎就快了。只要CPU发kernel的开销还在，decode的时间就主要由CPU决定，GPU上省下的那0.07毫秒，被CPU多出来的1毫秒多完全盖住了。



## 本章小结

这一章写了第一批CUDA kernel。一个kernel是一个`__global__`函数，启动时分成若干个block，每个block若干个线程，每个线程用`blockIdx.x * blockDim.x + threadIdx.x`算出自己负责第几个元素；最后一个block里多出来的线程，靠`if (i < n)`什么也不做。`load_inline`在Colab上把它编译成Python模块，要一分半钟。

自己写的SiLU和PyTorch逐位相同，每个block 64个线程以上，就跑满了显存带宽。把SiLU和乘法融合成一个kernel，少读写两遍数组，大数组上快了1.8倍；在decode的大小上，省下的是一个kernel的固定开销。fp16下，融合的kernel只舍入一次，比PyTorch的两次更准，却因此和PyTorch不再逐位相同，生成的文字也在第34个词元分了叉；加一个舍入两次的选项，就又能逐位相同，这成了核对kernel最严格的办法。

放回引擎以后，每步少了30个kernel，GPU上的时间少了0.07毫秒，可是一个一个发的时候，CPU这边反而多了1毫秒上下。只要CPU的开销还在，单个kernel的快慢就看不出来。下一章换掉RoPE，它的元素之间仍然互不相干，但要成对地读数据，读的方式会决定它的速度。
