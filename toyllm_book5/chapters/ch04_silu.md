# 第一个kernel：SiLU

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
一、load_inline编译并加载，用了 90.8s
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

把10除以4、向上取整，得到3，所以启动了3个block、12个线程。第0个block的4个线程算第0到3个元素，第1个block算第4到7个，第2个block只有前两个线程有活干，后两个线程算出的`i`是10和11，超出了范围。这就是`silu_kernel`里那个`if (i < n)`的用处：没有它，这两个线程会读写数组外面的显存，轻则结果错，重则程序崩溃。这种多出来的线程只出现在最后一个block里，个数比一个block的线程数还少，浪费可以忽略。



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
        32     524,288    1.35ms       99GB/s
        64     262,144   543.1us      247GB/s
       128     131,072   541.6us      248GB/s
       256      65,536   540.9us      248GB/s
       512      32,768   541.8us      248GB/s
      1024      16,384   543.3us      247GB/s
```

从64个线程开始，带宽都是每秒248GB左右，和第3章实测的拷贝带宽一样，已经到顶了。这个二十来行的kernel，没做任何优化，就跑满了显存带宽。原因也简单：每个线程读4个字节、写4个字节，相邻的线程读写相邻的地址，正是显存最喜欢的访问方式，下一章会细讲这一点。

只有每个block 32个线程时，慢了一半多，只有每秒99GB。一个SM上同时能驻留的block个数是有上限的，T4这一代是16个，32个线程一个block，一个SM上最多只有512个线程在跑，同时发出去的读请求不够多，填不满显存的带宽；另外，50多万个block，光是排队分配也要时间。具体的机制这里不展开，本书后面的kernel一律用足够大的block，避开这个问题。所以一般就用256个线程一个block，这也是`kernels.py`里的默认值。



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
1x1536        float32       3.37us    1.50us   0.08us         0
1x1536        float16       3.32us    1.35us   0.04us       405
128x1536      float32       5.27us    4.08us   9.87us         0
128x1536      float16       4.83us    4.06us   4.94us    52,337
16777216      float32       1.42ms   783.1us  842.4us         0
16777216      float16      695.1us   557.1us  421.2us 4,465,359
```

最大的那一行最能说明问题。fp32下，PyTorch要1.42毫秒，融合以后783微秒，快了1.8倍，比5遍对3遍的1.67倍还多一点。783微秒比按每秒239GB算的上限还快，实际达到了每秒257GB：239是前几章用大块拷贝量出来的数，一读一写；这个kernel读两遍写一遍，读多写少，显存的效率还要高一些。fp16下数据量减半，时间却没有减半，557微秒，只到上限的四分之三。每个线程只读写2个字节，读写的粒度太小了，第8章写矩阵乘向量时，会让一个线程一次读128位，把这一部分补回来。

第一行是decode时的情况，也是引擎里真正发生的情况：只有1536个数，读写不到20KB，上限不到0.1微秒。PyTorch的两个kernel要3.3微秒左右，融合以后1.35到1.5微秒。时间几乎全是第2章量过的那份固定开销，每个kernel两微秒上下，和数据多少无关。融合在这里省的不是带宽，而是一个kernel。中间那一行又碰到了第3章的L2缓存：128乘1536的fp32数组，三个加起来2.4MB，比4MiB的L2小，反复跑的时候一直在缓存里，所以实测比按显存带宽算的上限还快。

最后一列值得注意。fp32下两者一个数都不差，fp16下却有四分之一以上的数不同，三种大小的比例都是26%左右。



## 舍入一次，还是两次

<!-- TODO 等rounding.py的T4数据：误差对比、三种算法生成的词元 -->

不同出在舍入上。PyTorch的`F.silu(g) * u`分两步：SiLU在fp32下算完，要先舍入成fp16，写进那个临时结果；乘法把它读出来，再转成fp32乘，乘完再舍入一次。融合的kernel里没有临时结果，SiLU的结果一直是fp32，只在最后舍入一次。两种做法，最后一位常常不一样。

那么哪个更准？融合的kernel把fp32的结果直接舍入到最近的fp16，这已经是fp16能表示的、离fp32结果最近的数了，PyTorch多舍入的那一次只可能让误差变大，不会变小。



## 接回引擎

<!-- TODO 等rounding.py：fp16生成的词元，舍入一次和两次各相同几个 -->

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

换成fp16，却只有前33个词元相同，而第1章用PyTorch原来的写法，60个全同：

```
The key to making a program run fast is to make sure that the program is not
running in the background. This is especially true for programs that are
running in the background because the program is not being used by the user.

The first step in making a program run fast is to make sure that the program
is not running in the background

和CPU上的fp32相比：前33个词元相同（共60个）
prefill最后一个位置的logits，相对误差 1.26e-03
```



## 一步decode省了多少

<!-- TODO 等step.py重跑（交替量5轮）的数据 -->

每步decode有30层，每层一次`silu_mul`，换上融合的kernel，每步少启动30个kernel：fp32从1,238个降到1,208个，fp16从1,420个降到1,390个。



## 本章小结

<!-- TODO 等全部数据到齐再写 -->
