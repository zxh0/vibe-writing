# torch.compile替你写了什么

![cover](../aigc/ch14.webp)

前面十章，我们先用CUDA C++、再用Triton，把引擎里的算子一个个亲手写了一遍，又把相邻的算子融合起来，最后把整步decode录进CUDA Graph。这一章一个kernel也不写，只用PyTorch自带的编译器`torch.compile`，看它能替我们做到哪一步。

这一章先给第1章的引擎接上`torch.compile`，看看要改些什么；然后打开它生成的代码，数一数它融合了哪些算子，和第11章手工融合的对照；最后把手写的和编译出来的放在一起比速度。

本章的代码在`code/book/ch14/`下面。`plain.py`是第1章的引擎，一个字没改；接上编译器的一步decode在`compiled.py`里；第13章的kernel也带了过来，只用来比较。



## `torch.compile`怎样工作

第1章的引擎是这样执行的：Python走到哪一行，PyTorch就启动哪一行的kernel，每个算子都是事先编译好的，互相不知道对方的存在，所以没有机会融合。`torch.compile`换了一种执行方式，大致分三步：

* **取图：** 第一次调用时，Dynamo跟着Python的字节码走一遍，把遇到的张量运算记成一张计算图，同时记下这张图成立的条件，比如输入的形状和精度。以后每次调用先核对条件，条件变了就重新取图、重新编译。
* **化简：** 把图里的复合运算拆成更基本的，例如RMSNorm拆成平方、求平均、开方倒数和乘法。
* **生成代码：** Inductor决定哪些运算可以放进同一个kernel，为每一组生成一份代码，在GPU上生成的正是Triton。矩阵乘法默认不生成代码，仍然调用cuBLAS。

所以它做的事情，和我们在第11章、第12章做的是同一类：融合相邻的算子，用Triton写成一个kernel。区别是这次由程序来做。



## 只加一句

最省事的用法是引擎一个字不改，只加一句`torch.compile(model.forward)`。在Colab的PyTorch上，这一句直接报错，最关键的一行是：

```
RuntimeError: Cannot set version_counter for inference tensor
```

问题出在`forward`上面的装饰器`@torch.inference_mode()`。推理模式下新建的张量不带版本号，编译器分析这张图时却要设置它，于是失败。换成`torch.no_grad()`就绕开了这个问题，它同样不记录梯度，只是省掉的管理工作少一些。

拆掉装饰器以后就能编译了。`as_is.py`生成40个词元，记下每一步的时间，和到这一步为止编译过几张图，fp16下是：

```
步    喂几个  缓存长度   不编译     torch.compile   编译过几张图
1          9         9   30.90ms          43.73s              1
2          1        10   26.52ms          45.63s              2
3          1        11   27.50ms          8.25ms              2
4          1        12   29.40ms          7.73ms              2
5          1        13   27.43ms          7.91ms              2
6          1        14   26.59ms          7.69ms              2
40         1        48   47.01ms          7.87ms              2
最后10步的中位数：不编译 28.02ms，torch.compile 7.94ms
```

第1步喂进9个词元，编译用了44秒；第2步喂进1个，形状变了，又编译了46秒。从第3步起，缓存每步都比上一步长一格，却再也没有重新编译。原来编译器第一次遇到形状变化时，就把会变的长度当成了未知数，生成的代码能适应各种长度。稳定以后每步7.94毫秒，只有不编译时的三成不到，生成的40个词元和不编译时完全相同。只改一个装饰器，就有这样的效果，已经很划算了。

不过这些kernel仍然是CPU一个一个发出去的，要再快，就得像第11章那样录进CUDA Graph。录图的要求更严格：每个地址、每个大小都不能变，“能适应各种长度”的代码也录不进去，因为录下来的只是其中一种长度。

所以`compiled.py`把一步decode改成了静态形状，每一步所有张量的形状都相同，这样就能录图了。改动有三处：每次都把整个缓存交给注意力；当前的位置放在显存里的`pos`，不再是Python的整数；还没写到的键，在注意力里遮掉：

```python
def attention(q, k, v, pos):
    """和plain.attention的decode一样，只是k、v是整个缓存(3, max_len, 64)，
    位置在pos后面的键还没写过，要遮掉。"""
    H, _, d = q.shape
    group = H // k.shape[0]
    k = k.repeat_interleave(group, dim=0)                 # (9, max_len, 64)
    v = v.repeat_interleave(group, dim=0)
    scores = q @ k.transpose(1, 2) / d ** 0.5             # (9, 1, max_len)
    unseen = torch.arange(k.shape[1], device=q.device) > pos
    scores = scores.masked_fill(unseen, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return probs @ v                                      # (9, 1, 64)
```

和第1章的`attention`相比，只多了`unseen`这两行。其余的算子原样用`plain.py`里的，RMSNorm、RoPE、SwiGLU一个都没有动。代价也很明显：不管缓存里实际有多少个词元，每一步都要把整个缓存读一遍、算一遍。第11章录进CUDA Graph的时候，我们自己的kernel从显存里读出真正的长度，只算有用的那一段；用PyTorch的张量运算写不出这样的循环，只能靠掩码。

编译这一步的代码在`Decoder`里：

```python
            for t in (*model.w.values(), model.cos, model.sin,
                      *self.cache.k, *self.cache.v):
                torch._dynamo.mark_static_address(t)
            self.step = torch.compile(step, mode=mode, fullgraph=True)
```

其中`mark_static_address`告诉编译器，权重和缓存的地址一直不变，录CUDA Graph时可以直接用，不必当成每次都可能不同的输入。`fullgraph=True`要求整步都编进一张图，有任何一处编不进去就报错，而不是悄悄断成几段。`mode`是编译的模式，后面测速时会用到三种：默认的只融合；`reduce-overhead`再把整步录进CUDA Graph；`max-autotune`在这个基础上，还会给矩阵乘法准备几种写法，逐个试跑，挑最快的。

至于prefill，这里没有编译，仍然用第1章的引擎，把结果写进同一个缓存。



## 打开生成的代码

编译器把生成的代码存在磁盘上，`show_code.py`把它们找了出来。这个脚本把几个小函数各编译一次，用一步decode时的形状，精度是fp16（最后一个名字太长，中间省略了一段）：

```
silu_mul：1个Triton kernel，0次调用现成的矩阵乘法
  triton_poi_fused_mul_silu_0  18行

rope：1个Triton kernel，0次调用现成的矩阵乘法
  triton_poi_fused_add_cat_mul_neg_slice_0  31行

rms_norm：1个Triton kernel，0次调用现成的矩阵乘法
  triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_0  32行

add + rms_norm：1个Triton kernel，0次调用现成的矩阵乘法
  triton_per_fused__to_copy_add_mean_mul_pow_rsqrt_0  34行

attention：2个Triton kernel，2次调用现成的矩阵乘法
  triton_poi_fused_clone_expand_unsqueeze_0  11行
  triton_per_fused__softmax_..._prepare_softmax_online_1  42行
```

前四个函数，每个都变成了一个kernel，名字也很好认：`fused`后面列出的就是被融合进来的运算。最短的是`silu_mul`，为了排版，这里把函数头折成了两行，其余一字未改：

```python
@triton.jit
def triton_poi_fused_mul_silu_0(in_ptr0, in_ptr1, out_ptr0, xnumel,
                                XBLOCK : tl.constexpr):
    xnumel = 1536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask).to(tl.float32)
    tmp8 = tl.load(in_ptr1 + (x0), xmask).to(tl.float32)
    tmp1 = tmp0.to(tl.float32)
    tmp2 = -tmp1
    tmp3 = libdevice.exp(tmp2)
    tmp4 = tl.full([1], 1.0, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = (tmp1 / tmp5)
    tmp7 = tmp6.to(tl.float32)
    tmp9 = tmp7 * tmp8
    tl.store(out_ptr0 + (x0), tmp9, xmask)
```

把它和第12章我们自己写的放在一起看，几乎是同一段代码：一个程序负责连续的一块，读gate和up，升到fp32，除以 $1 + e^{-x}$ ，相乘，降回fp16写出去。差别只在细节上。元素的个数1536直接写成了常数，因为图就是为这个形状编译的；变量叫`tmp0`到`tmp9`，一步一个，像汇编一样；还有几处多余的类型转换，反正后面的编译器会去掉。中间结果没有舍入成fp16就直接乘上了`up`，和第4章我们选的“只舍入一次”一样。

再看残差加法和紧跟着的RMSNorm。第11章为了把这两步合起来，专门写了一个`add_rms_norm`的kernel；这里只是把两个函数写在一起编译，中间的一段是：

```python
    tmp2 = tmp0 + tmp1
    tmp3 = tmp2.to(tl.float32)
    tmp4 = tmp3 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tmp10 = tl.full([1, 1], 576.0, tl.float32)
    tmp11 = (tmp8 / tmp10)
    tmp12 = tl.full([1, 1], 1e-05, tl.float32)
    tmp13 = tmp11 + tmp12
    tmp14 = libdevice.rsqrt(tmp13)
    tmp15 = tmp3 * tmp14
    tmp16 = tmp15.to(tl.float32)
    tmp17 = tmp9 * tmp16
```

从上往下读，先把残差加起来，平方，求和，除以576，加上1e-5，求开方的倒数，再乘回去，最后乘上权重。读进来的那一块有1024个位置，一行只有576个数，多出来的用`r0_mask`遮掉，这和第12章里块要取2的幂是同一个道理。整个过程里没有一处是我们没见过的。

注意力则变成了两个Triton kernel和两次现成的矩阵乘法。Inductor默认不碰矩阵乘法，所以算分数和加权求和都交给了cuBLAS，它能融合的，是夹在中间的缩放、掩码和softmax。另一个kernel名字里有`clone`和`expand`，做的是把3组键值复制成9份，也就是第1章里的`repeat_interleave`：这个写法要求复制，编译器就老老实实地复制。

有意思的是softmax的kernel名字，末尾是`softmax_online`，正是第7章的在线softmax。编译器里专门有这一条规则：看到softmax，就用一遍归约同时求出最大值和指数和。



## 它融合了哪些算子

单个函数看完了，再看整步decode。`trace_step.py`用profiler按先后记下GPU上的每一个kernel，fp16下，编译以后的一步是：

```
torch.compile：603个
   180  gemvx::kernel
    61  gemv2T_kernel_val
    60  triton_poi_fused_clone_expand_unsqueeze
    60  Memcpy DtoD
    60  triton_per_fused__to_copy_add_mean_mul_pow_rsqrt
    30  triton_poi_fused_add_cat_index_index_copy_mul_neg_slice_transpose_view
    30  triton_poi_fused_index_copy_transpose_view
    30  triton_poi_fused_add_cat_index_mul_neg_slice_transpose_view
    30  triton_per_fused__softmax__to_copy_arange_div_gt_masked_fill_prepare_s
    30  gemvNSP_kernel
    30  triton_poi_fused_mul_silu
     1  triton_per_fused__to_copy_add_index_mean_mul_pow_rsqrt
     1  triton_red_fused_argmax_select
```

表里的`gemvx::kernel`和两个`gemv`开头的都是cuBLAS的矩阵乘向量，一共271次，`triton_`开头的都是编译器生成的，一共272次，还有60次显存里的拷贝。第1章的引擎每步要启动1,420个kernel，现在是603个，不到一半；第11章手工融合的是363个。其中编译后的一步已经包括了取argmax，另外两种没有。摊到一层，是47个、20个和12个，把它们按先后画出来（编译的是默认模式）：

<img src="../images/ch14/fuse.png" alt="fuse" width="774" />

对照第11章的手工融合，编译器做到的有这些：

* **残差加法和RMSNorm：** 和我们一样，合成了一个。第一层开头的RMSNorm，连取嵌入那一步也一起合了进去。
* **RoPE和写缓存：** 键旋转完就要写进缓存，编译器把两步合成了一个kernel，从表里取cos和sin也在里面。这是我们没有想到要做的，第11章里它们是分开的两个。
* **单个算子内部：** RMSNorm的8个、softmax那一串、SwiGLU的2个，各自合成了一个。这正是第4章到第7章的内容。

它没有做到的也有几处：

* **合并线性层：** 第11章把q、k、v三个矩阵拼成一个，gate和up拼成一个，每层的线性层从7次变成4次。这要改变权重存放的方式，编译器只优化计算，不会去动我们的数据。
* **注意力：** 我们把整个注意力写成一个kernel，还让3个查询头共用一份键值；默认模式下，编译器遇到矩阵乘法就停下来，前后只能分开融合，每层仍有5个kernel。
* **多出来的拷贝：** 每层有两次显存里的拷贝，都紧挨在线性层的前面，图里画成了白色。原来的引擎里没有它们，是编译器加上去的，为什么要加，这里没有查清。

规律很清楚：逐元素的运算和归约，编译器融合得又快又好，有的地方比人想得还周到；要换一种算法、换一种数据的摆法，就超出了它的范围。至于矩阵乘法这道坎，后面会看到，换一种模式就能迈过去。



## 核对

编译器重新安排了计算，结果还对吗？`check_engine.py`用四种写法各生成60个词元：

```
精度     写法              和CPU fp32相同  和第1章相同  logits最大差
float32  第1章的引擎                  60           60             -
float32  静态形状，不编译             60           60     1.144e-05
float32  torch.compile                60           60     1.335e-05
float32  reduce-overhead              60           60     1.335e-05
float16  第1章的引擎                  60           60             -
float16  静态形状，不编译             60           60     0.000e+00
float16  torch.compile                60           60     2.344e-02
float16  reduce-overhead              60           60     2.344e-02
```

每一种都和第1章的引擎完全相同。编译以后，logits的差别在fp32下是 $10^{-5}$ ，fp16下是 $10^{-2}$ ，和我们自己写的kernel是同一个量级，来源也一样：求和的顺序变了，中间少舍入了几次。



## 比速度

最后把所有写法放在一起。`speed.py`从9个词元的提示词开始生成201个词元，交替量5轮取中位数。编译的几种都写明了缓存的长度，手写的两种都用CUDA Graph：

| 写法 | fp16每个词元 | 每秒词元 | 上限的几倍 | fp32每个词元 | 每秒词元 | 上限的几倍 |
|---|---|---|---|---|---|---|
| 第1章的引擎 | 31.32ms | 32 | 27.4 | 30.43ms | 33 | 13.3 |
| 默认模式，缓存256 | 10.18ms | 98 | 8.9 | 8.96ms | 112 | 3.9 |
| `reduce-overhead`，缓存256 | 3.20ms | 313 | 2.8 | 4.12ms | 243 | 1.8 |
| `reduce-overhead`，缓存2048 | 4.26ms | 234 | 3.7 | 6.43ms | 155 | 2.8 |
| `max-autotune`，缓存256 | 2.18ms | 459 | 1.9 | 3.04ms | 329 | 1.3 |
| 手写CUDA | 2.53ms | 395 | 2.2 | 3.51ms | 285 | 1.5 |
| 手写Triton | 2.24ms | 446 | 2.0 | 3.25ms | 307 | 1.4 |

先看默认模式。只融合、不录图，每秒从32个提高到98个，和第11章全用CUDA、一个一个发的97个差不多。kernel虽然比我们多，CPU这边却省了：整步编译成了一段连续调用kernel的代码，不必再一个算子一个算子地走PyTorch的流程。前面不固定形状时，每步只要7.94毫秒，这里却是10.18毫秒：不录图的话，静态形状没有好处，反而要多处理整个缓存。

再看`reduce-overhead`，它把整步录进CUDA Graph，fp16下到了每秒313个，不过还比不上手写CUDA的395个。缓存从256加长到2048，又降到了234个。这就是静态形状的代价：无论实际有几个词元，每步都要处理整个缓存。多出来的1792个键，每层的键和值加起来约1.4MB，读一遍、复制成3份写出去、再读一遍，30层一共接近290MB，按每秒239GB算约1.2毫秒，实际多花了1.06毫秒，量级对得上。手写的版本只读真正有词元的那一段，它的缓存一直开的是2048，几乎不受影响。

最让人意外的是`max-autotune`。fp16下每个词元2.18毫秒，每秒459个，比我们最快的手写Triton版还快一点，fp32下也是第一，快了7%左右。不过fp16下的差距只有3%，5轮之间的波动就有这么大，说两者不相上下更稳妥。一个kernel都没写，就追上了我们写了十章的成绩，它是怎么做到的？同样用`trace_step.py`，把模式换成`max-autotune`，看每步启动了哪些kernel。一共364个，里面一次cuBLAS都没有，中间的一层是这样的：

```
triton_per_fused__softmax__to_copy_arange_bmm_clone_div_expand_gt_mask
triton_per_fused_bmm_mm_t_transpose_view
triton_per_fused__to_copy_add_mean_mm_mul_pow_rsqrt
triton_per_fused_mm_t
triton_red_fused_mm_mul_silu_t
triton_per_fused__to_copy_add_mean_mm_mul_pow_rsqrt
triton_per_fused_mm_t
triton_per_fused_index_copy_mm_t_transpose_view
triton_poi_fused_add_cat_index_index_copy_mm_mul_neg_slice_transpose_v
triton_per_fused_add_bmm_cat_clone_expand_index_mm_mul_neg_slice_trans
triton_per_fused__to_copy_arange_bmm_div_gt_masked_fill_prepare_softma
triton_red_fused__softmax__to_copy_arange_bmm_clone_div_expand_gt_mask
```

名字里的`mm`和`bmm`就是矩阵乘法，它们不再单独成为一个kernel，而是和前后的运算融合到了一起：SwiGLU和它后面的线性层，残差加法、RMSNorm和一个线性层，线性层和写缓存，都出现在同一个名字里。kernel的名字以`per`和`red`开头，和前面的RMSNorm一样，表示归约。从名字看，decode时的矩阵乘向量，编译器没有当成矩阵乘法，而是当成了“逐元素相乘，再沿一行求和”的归约，这正是第8章的写法；既然是归约，就可以按归约的规则和邻居融合。

这样一来，每层也是12个kernel，整步364个，和第11章手工融合的363个几乎一样多，融合的地方却不同。我们合并了线性层，它把线性层和前后的算子连在了一起，中间结果不必写回显存再读出来。这些融合逐个手写会很繁琐，对编译器来说只是多套用几次规则。

不过这一项比较的条件对它有利：缓存只开了256。换成2048，它也要多付出上面那一笔，就不一定还能领先了，这里没有量。



## 编译要多久

手写的kernel编译一次，以后换什么形状都能用；`torch.compile`是为眼前这张图编译的，时间花在第一次调用上。`compile_time.py`专门量这个时间：每种模式都从空的缓存目录开始，在新的进程里第一次生成8个词元；编译的结果会存在磁盘上，所以再换一个新的进程跑一次，看用得上缓存时要多久：

```
default           从头编译         47.7s
default           磁盘上有缓存      8.7s
reduce-overhead   从头编译         47.9s
reduce-overhead   磁盘上有缓存      9.8s
max-autotune      从头编译         98.3s
max-autotune      磁盘上有缓存      9.1s
```

从头编译，前两种模式要48秒左右，`max-autotune`要逐个试跑各种写法，用了98秒。有了缓存，三种都在10秒以内，这时kernel不必重新生成，但取图、化简这些步骤仍要再走一遍。

对一个长期运行的服务，启动时等一两分钟不算什么；可是运行途中形状一变，就可能要重新编译，让某个请求白白等上几十秒，这就无法接受了。这也是实际的推理引擎要固定形状、或者只准备几种长度的原因。



## 编译器能做到什么程度

回头看这一路。第4章到第11章，我们从线程写起，自己决定每一次读写；第12章、第13章换成Triton，线程交给了编译器，块仍然由我们决定；这一章连块和融合也交了出去，剩下的只是用PyTorch写清楚要算什么。代码越写越少，速度却没有越来越慢，在这个小模型上，最省事的写法和手写得最快的不相上下。

但这不等于前面的功夫白费了。首先，这个成绩是有条件的：形状要固定，权重和缓存的地址要声明，缓存开长了就要变慢，这些限制只有知道它背后在做什么，才看得明白。其次，编译器的规则是人写的，它会的那些，融合相邻的算子、在线softmax、按16字节读取，都是前面几章的内容。最后，它不会改算法，把几个权重矩阵拼成一个、让几个查询头共用键值、把一行拆给多个block，这样的主意仍要由人来出。

实际的推理引擎也是这样分工的：普通的部分交给编译器，注意力这样的关键算子用手写的kernel。vLLM就支持用`torch.compile`编译模型，注意力则作为一个手写的算子嵌在图里。想了解编译器内部的做法，可以读PyTorch 2的论文（ASPLOS 2024），Dynamo和Inductor的设计都在里面。



## 本章小结

给第1章的引擎接上`torch.compile`，只要去掉推理模式就能编译，KV缓存变长也不用每步重新编译；要录进CUDA Graph，还得把一步decode改成静态形状。默认模式下，每步的kernel从1,420个减到603个，生成的60个词元一个不差。

生成的代码就是Triton，和我们在第12章手写的几乎一样。编译器会融合逐元素的运算和归约，连RoPE和写缓存都能合成一个；但它不会合并权重，默认也不碰矩阵乘法。打开自动调优以后，它把矩阵乘向量当成归约，和前后的运算也融合了起来，每步只剩364个kernel，和第11章手工融合的几乎一样多。

速度上，加上CUDA Graph和自动调优，fp16下每秒459个词元，和手写的Triton版的446个不相上下，是第3章上限的1.9倍。代价是编译要等一两分钟，而且录进CUDA Graph的形状必须固定。

到这里，GPU的部分就结束了。在GPU上，编译器是一个可选项，不用它，也可以一个kernel一个kernel地写、一个一个地发。下一部分换到TPU，那里没有这个选项：程序必须先整个编译，才能执行。
