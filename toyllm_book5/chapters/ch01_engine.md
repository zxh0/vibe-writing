# 一个最小的推理引擎

![cover](../aigc/ch01.webp)

> 巴贝奇分析机（Analytical Engine, 1837年）：现代通用计算机的直系祖先，首次提出运算器、控制器、存储器和输入/输出（打孔卡片）的概念。

用PyTorch写一个大语言模型的推理引擎，现在已经不难了。模型的结构是公开的，权重可以直接下载，矩阵乘法、softmax这些运算PyTorch都有现成的。想让它跑在GPU上，也只要把张量放到`cuda`上。代码几乎不用改，速度就上去了。

可是，速度是怎么上去的？GPU在那几十毫秒里到底做了什么？从代码里完全看不出来。`x.to("cuda")`这一句背后，PyTorch替我们挑好了一千多个kernel，每一个都是别人写好、调好的。我们写的Python代码，只是在按顺序把它们一个一个发给GPU。

这本书要把这一层拆开。办法很朴素：先写一个能跑的引擎，看清楚它在GPU上调用了哪些kernel，再把这些kernel一个一个换成自己写的。每换一个，引擎都照样能跑，生成的文字照样一字不差。先用CUDA C++写，再用Triton写，最后换一种芯片，把同一个模型搬到Google的TPU上，用JAX和Pallas再写一遍。

这一章做的是第一步：写出那个起点引擎，在CPU和GPU上各跑一遍，然后用PyTorch自带的profiler看一看，一次decode到底启动了哪些kernel，各花了多少时间。看完你会发现，GPU在大部分时间里其实什么也没干。这张kernel的清单，就是全书的目录。

这一章的代码在`code/book/ch01/`下面。引擎本身只有一个文件`model.py`，两百行左右，只依赖`torch`、`safetensors`和`tokenizers`三个库。其余几个脚本都是拿它做实验的：`generate.py`生成一段文字，`bench.py`量速度，`trace_decode.py`跑profiler，`check_hf.py`和`transformers`库核对结果。GPU上的数字全部来自Google Colab免费提供的T4，用的是同一目录下的`colab.ipynb`，打开就能跑。



## 一个两百行的引擎

我们要跑的模型是SmolLM2-135M，HuggingFace在2024年发布的一个小模型，约1.35亿个参数。选它的原因很简单：它足够小，一块免费的T4绰绰有余，连笔记本电脑的CPU都能跑；它的结构又和Llama这一类主流的大模型一模一样，在它身上写出来的kernel，换到大模型上道理不变。

这一节先把模型的结构交代清楚，但只讲到写kernel够用为止。每一步为什么要这样算，模型是怎么训练出来的，都不是本书的话题，想深究的话，可以去看toyllm系列的第一本《自己动手写LLM推理引擎》。

### 模型长什么样

一个大语言模型做的事情，可以用一句话说完：给它一串词元（Token），它算出下一个词元是词表里每一个词的可能性。SmolLM2的词表有49152个词，所以它的输出是49152个数，叫作logits，数越大，那个词越可能是下一个。

下载下来的`config.json`里，有决定模型形状的几个数：

| 字段 | 值 | 含义 |
|---|---|---|
| `hidden_size` | 576 | 每个词元用576个数来表示 |
| `num_hidden_layers` | 30 | 一共30层 |
| `num_attention_heads` | 9 | 注意力有9个头，每个头64维 |
| `num_key_value_heads` | 3 | 键和值只有3个头，每3个查询头共用一组 |
| `intermediate_size` | 1536 | 前馈网络中间那一层有1536维 |
| `vocab_size` | 49152 | 词表大小 |

一次前向计算的过程是这样的。先按词元的编号，从一个49152行、576列的**嵌入矩阵**里取出对应的行，每个词元变成一个576维的向量。然后依次穿过30层，每一层都是同样的结构，分成两半：

1. **注意力**：先做一次**RMSNorm**归一化，再用三个矩阵把每个词元变成查询（Q）、键（K）、值（V）三个向量，给Q和K加上位置信息（**RoPE**），然后每个词元用自己的Q去和它前面所有词元的K比较，按比较的结果把它们的V加权平均起来，最后再乘一个矩阵，加回到原来的向量上（**残差连接**）。
2. **前馈网络**：再做一次RMSNorm，用两个矩阵把576维变成两个1536维的向量，一个过一下SiLU函数，和另一个逐元素相乘（这个结构叫**SwiGLU**），再用一个矩阵变回576维，同样加回去。

等30层都走完，最后做一次RMSNorm，再乘以嵌入矩阵的转置，就得到了49152个logits。SmolLM2的输出层和嵌入层共用同一个矩阵，所以文件里没有单独的输出层权重。

下图把整个过程画了出来。每个方框里写的是`model.py`里对应的函数名，下一节会讲到；颜色区分不同的算子，这一章后面的时间线图沿用同一套颜色。连线上标的是张量的形状，T是这一次喂进去的词元数，L是算上这一次、一共已经有多少个词元：

<img src="../images/ch01/model.png" alt="model" width="1341" />

这里只需要记住一件事：在这一长串计算里，**真正的大头是矩阵乘法**。每一层有7个矩阵，Q、K、V、O四个属于注意力，gate、up、down三个属于前馈网络，30层一共210个，再加上输出层那个49152乘576的大矩阵。其余的RMSNorm、RoPE、SiLU、残差连接，都是对几百个数做一点简单的运算。

### 每一步是一个小函数

在`model.py`里，上面的每一步都写成了一个很短的函数，放在文件的开头。比如RMSNorm，就是把向量除以它所有元素平方的均值的平方根，再逐元素乘一个权重：

```python
def rms_norm(x, w, eps):
    """(T, 576) -> (T, 576)。和transformers一样，先升到fp32算，再降回来。"""
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return w * x.to(dtype)
```

先升到fp32再算，是为了和`transformers`保持一致：半精度下直接算平方和，很容易溢出或者丢精度。这一点在后面讲半精度时还会遇到。

至于RoPE，它把每个头的64维分成前后两半，两两配对，按词元所在的位置转一个角度。`cos`和`sin`两张表是在加载模型时按位置预先算好的：

```python
def rope(x, cos, sin):
    """(H, T, 64) -> (H, T, 64)：前32维和后32维两两配对旋转。"""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin
```

注意力是这里面最长的一个函数，也只有十几行。9个查询头共用3组键值，所以先把K和V各复制3份，再算分数、做softmax、加权求和：

```python
def attention(q, k, v):
    """q是(9, T, 64)，k和v是(3, L, 64)，返回(9, T, 64)。

    9个查询头共用3组键值，每组给3个查询头用（GQA）。
    q的最后一个词元在位置L-1，第i个在位置L-T+i，它只能看到位置不超过
    自己的那些键，这就是因果掩码。decode时T=1，什么都不用遮。
    """
    H, T, d = q.shape
    L = k.shape[1]
    group = H // k.shape[0]
    k = k.repeat_interleave(group, dim=0)                 # (9, L, 64)
    v = v.repeat_interleave(group, dim=0)
    scores = q @ k.transpose(1, 2) / d ** 0.5            # (9, T, L)
    if T > 1:
        mask = torch.ones(T, L, dtype=torch.bool, device=q.device)
        mask = mask.triu(L - T + 1)
        scores = scores.masked_fill(mask, float("-inf"))
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return probs @ v                                      # (9, T, 64)
```

有了这些小函数，`Model.forward`就只是按顺序调用它们，30层是一个循环：

```python
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            # 注意力
            h = rms_norm(x, w[p + "input_layernorm.weight"], cfg.eps)
            q = linear(h, w[p + "self_attn.q_proj.weight"])
            k = linear(h, w[p + "self_attn.k_proj.weight"])
            v = linear(h, w[p + "self_attn.v_proj.weight"])
            q = q.view(T, cfg.n_heads, cfg.head_dim).transpose(0, 1)
            k = k.view(T, cfg.n_kv_heads, cfg.head_dim).transpose(0, 1)
            v = v.view(T, cfg.n_kv_heads, cfg.head_dim).transpose(0, 1)
            q, k = rope(q, cos, sin), rope(k, cos, sin)
            k = cache_write(cache.k[i], k, pos)
            v = cache_write(cache.v[i], v, pos)
            o = attention(q, k, v)                        # (9, T, 64)
            o = o.transpose(0, 1).reshape(T, cfg.dim)
            x = add(x, linear(o, w[p + "self_attn.o_proj.weight"]))
            # 前馈网络
            h = rms_norm(x, w[p + "post_attention_layernorm.weight"],
                         cfg.eps)
            g = linear(h, w[p + "mlp.gate_proj.weight"])
            u = linear(h, w[p + "mlp.up_proj.weight"])
            x = add(x, linear(silu_mul(g, u), w[p + "mlp.down_proj.weight"]))
        cache.length = pos + T

        x = rms_norm(x, w["model.norm.weight"], cfg.eps)
        return lm_head(x, w["model.embed_tokens.weight"])
```

为什么不把每一步直接写在`forward`里，非要拆成一个个模块级的函数？有两个原因。一是后面的章节要换掉哪一步，就只换那一个函数，`forward`一个字都不用动。二是这一章后面要用profiler看每一步启动了哪些kernel，拆成函数以后，可以从外面给每个函数贴上标签，`model.py`本身不用为此加一行代码。文件里的`OPS`列表按顺序记着这9个函数的名字，它就是本书要替换的算子清单。

### KV缓存：prefill和decode

生成文字的时候，模型每次只算出一个词元。把它接到输入的末尾，再算下一个。如果每次都把整段输入从头算一遍，大部分计算都是重复的：前面那些词元的K和V，上一轮已经算过了。

所以几乎所有的推理引擎都会把每一层算过的K和V存起来，这就是**KV缓存**。有了它，生成分成两个阶段。第一次把整段提示词一口气喂进去，算出所有词元的K和V存进缓存，这叫**prefill**；之后每次只喂一个新词元，用缓存里的K和V做注意力，这叫**decode**。`generate`函数就是这个过程：

```python
def generate(model, prompt_ids, n):
    """贪婪解码：先把提示词一次喂完（prefill），再一次喂一个（decode）。"""
    cache = model.new_cache()
    ids = torch.tensor(prompt_ids, device=model.device)
    out = []
    for _ in range(n):
        logits = model.forward(ids, cache)
        next_id = int(logits[-1].argmax())
        out.append(next_id)
        ids = torch.tensor([next_id], device=model.device)
    return out
```

在`model.py`里，KV缓存一开始就按最大长度2048分配好，每次只往里面写新的部分。这样做在CPU上看不出什么好处，到了后面会显出用处：GPU上的CUDA Graphs和TPU上的编译，都要求张量的形状固定不变。

在这本书里，decode是主角。prefill一个请求只做一次，decode却要一个词一个词地做几百次，用户感受到的“快不快”，主要就是decode的速度。而decode时每次只喂一个词元，所有矩阵乘法都退化成了矩阵乘一个向量，这一点决定了后面几乎所有kernel的写法。

### 和transformers核对

引擎写完，第一件事是确认它算得对。`transformers`是HuggingFace官方的模型库，SmolLM2就是在它上面训练和发布的，它的输出可以当作标准答案。`check_hf.py`用同一份权重、同一段提示词，让两边各算一遍，先比较prefill得到的logits，再各自贪婪生成60个词元（每次都挑logits最大的那个词），比较生成的文字。在`code/`目录下运行：

```bash
uv run python book/ch01/check_hf.py
```

在我的2019款Intel MacBook Pro上，CPU、fp32，输出如下。第一行是9个词元、每个49152个logits的最大相对误差，第二行是两边生成的60个词元是否相同，后面是生成的文字：

```
prefill的logits，(9, 49152)，相对误差 0.00e+00
贪婪生成60个词元：完全相同
The key to making a program run fast is to make sure that the program is not
running in the background. This is especially true for programs that are
running in the background because the program is not being used by other
programs.

The first step in making a program run fast is to make sure that the program
is not running in the background
```

相对误差是0，也就是说，两边的logits逐位相同，一个比特都不差。这并不奇怪：我们调用的就是PyTorch的同一批运算，顺序也和`transformers`一致。这是本书最严格的一档判据，后面换上自己写的kernel，就很难再做到逐位相同了，到时候要说清楚放宽到多少、为什么。

顺便看一眼模型写了什么。提示词是“让程序跑得快的关键是”，它的回答是：关键是确保这个程序没有在后台运行。一个1.35亿参数的小模型，说出来的话未必有道理，但这句话我们后面会反复见到：每换上一个自己写的kernel，它都得一字不差地再说一遍。



## 搬上GPU

现在把同一个引擎搬上GPU。`Model`的构造函数有`device`和`dtype`两个参数，权重、cos和sin表、KV缓存都会放到指定的设备上，转成指定的精度。代码里没有一处是专门为GPU写的。

我手边没有NVIDIA的显卡，GPU上的数字都来自Google Colab免费提供的T4。T4是NVIDIA在2018年发布的数据中心显卡，16GB显存，谁都能免费用上，这本书里的每个GPU数字，你都可以亲手复现。打开`code/book/ch01/colab.ipynb`，运行时类型选T4 GPU，全部运行，十分钟左右就能跑完这一章的所有实验。

### 同一段文字

脚本`generate.py`先在CPU上用fp32生成60个词元当答案，再在指定的设备和精度上生成一遍，看两者从第几个词元开始不同，再比较一次prefill的logits。T4上fp32的结果是：

```
和CPU上的fp32相比：前60个词元相同（共60个）
prefill最后一个位置的logits，相对误差 6.55e-07
```

生成的60个词元全部相同。logits不再逐位相同，相对误差在 $10^{-7}$ 这个量级，也就是fp32本身的舍入误差：GPU上的矩阵乘法把同样的乘加换了个顺序来做，舍入的地方不一样了。换成fp16，也就是半精度，每个数只占2个字节：

```
和CPU上的fp32相比：前60个词元相同（共60个）
prefill最后一个位置的logits，相对误差 1.05e-03
```

误差大了三个数量级，但生成的60个词元依然一字不差。半精度只有大约3位有效的十进制数字，误差到 $10^{-3}$ 是意料之中的。只要最大的那个logit和第二大的拉得够开，误差就不会改变贪婪解码的选择。

### 速度

速度用`bench.py`来量，它量两件事：prefill一次喂128个词元要多久，decode每喂一个词元要多久。GPU上计时有个陷阱：GPU是异步的，Python这边一行代码执行完了，GPU上的计算可能还没做完，甚至还没开始。所以每次计时前后都要调用`torch.cuda.synchronize()`，等GPU把手上的活干完，再先预热几次，取多次测量的中位数。第二章会细讲这件事。在我的Mac的CPU上，fp32的结果是：

```
设备    精度       权重(MB)  prefill(ms)  decode每步(ms)  每秒词元
cpu     float32       538.1       195.33           34.94      28.6
```

在T4上，fp32、fp16、bf16三种精度各量一遍，每一行依次是权重的大小、prefill的耗时、decode每步的耗时，以及每秒生成多少个词元：

```
设备    精度       权重(MB)  prefill(ms)  decode每步(ms)  每秒词元
cuda    float32       538.1        37.16           26.47      37.8
cuda    float16       269.0        34.44           29.96      33.4
cuda    bfloat16      269.0        49.84           31.36      31.9
```

和Mac比，prefill从195毫秒降到了37毫秒，快了5倍多，但decode只从35毫秒降到26毫秒，连1.5倍都不到。更奇怪的是半精度这两行：权重小了一半，从538MB降到269MB，fp16的decode却比fp32还慢。bf16更慢，这倒可以解释：T4没有原生的bf16，只能模拟着算。但fp16是T4原生支持的，它为什么也没有更快？要回答这些问题，得看看GPU上到底发生了什么。



## 看一次decode

好在PyTorch自带一个profiler，能记下每一次运算在CPU上花了多少时间，启动了哪些kernel，每个kernel在GPU上跑了多久。所谓**kernel**，就是在GPU上执行的一个函数。PyTorch里的每一个运算，比如一次加法、一次矩阵乘法，到了GPU上都至少对应一个kernel：CPU把它发给GPU，GPU上成千上万个线程一起执行它。

### 给每个函数贴标签

不过，profiler看到的是PyTorch的运算和kernel，它并不知道哪些运算属于RMSNorm、哪些属于RoPE。`trace_decode.py`在跑之前，把`model.py`里那9个函数逐个换成一个包了一层的版本：

```python
def label(fn, name):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with record_function(name):
            return fn(*args, **kwargs)
    return wrapped
```

其中的`record_function`就是给一段代码贴一个标签，profiler会把这段代码里发生的所有运算和kernel都记在这个标签下面。替换只有一行：

```python
        setattr(M, name, label(getattr(M, name), name))
```

这一招之所以有效，是因为`forward`里调用`rms_norm`时，是到`model`模块里按名字去找这个函数的，找到的就是包过的版本。这也是上一节把每一步都写成模块级函数的第二个原因。

整个脚本先用128个随机词元做一次prefill，再预热3步，然后在profiler下连着decode 10步，最后按标签汇总，取每步的平均。

### 每个算子

在T4上，fp32的结果如下。每一行是一个算子，依次是每步调用几次、在CPU上花了多少毫秒、它启动的kernel在GPU上一共跑了多少毫秒、每步启动了多少个kernel：

```
cuda，float32，缓存里已有128个词元，decode 10步取平均
每步的墙上时间（含最后的同步） 76.02ms

算子          每步调用  CPU(ms)  GPU(ms)  每步kernel
embedding          1     0.42     0.01          1
rms_norm          61    13.18     1.56        366
linear           210    17.32     3.12        210
rope              60    11.59     1.27        300
cache_write       60     4.37     0.25         60
attention         30    14.10     0.97        180
silu_mul          30     2.41     0.25         60
add               60     3.13     0.21         60
lm_head            1     0.09     0.46          1
```

先看调用次数。30层，每层7个矩阵乘法，`linear`一步调用210次；每层两次RMSNorm，加上最后那一次，是61次；Q和K各做一次RoPE，K和V各写一次缓存，各60次。这些都和上一节的结构对得上。

再看最后一列，问题就出来了。`linear`调用210次，启动了210个kernel，一次一个，这很正常。可是`rms_norm`每次调用启动了6个kernel，`rope`每次5个，`attention`每次6个。翻回去看这几个函数的代码就明白了：每一个PyTorch运算都是一个kernel。RMSNorm里平方、求均值、加上eps、开方取倒数、乘、再乘，正好6个；RoPE里取负、拼接、两次乘、一次加，正好5个。加起来，decode一个词元，要启动1,238个kernel。

再看CPU和GPU两列。CPU这边，每个算子的时间都比GPU那边多出好几倍。PyTorch每启动一个kernel，CPU都要做不少事：Python解释器执行那一行代码，PyTorch检查张量的形状和类型、挑选合适的kernel、分配输出的内存，最后才把kernel交给GPU的驱动。这些事每次都要几微秒到十几微秒。而decode时每个kernel要处理的数据又很少，RoPE处理的只是9乘64个数，GPU一眨眼就做完了，接着就是等CPU把下一个kernel发过来。

### 每个kernel

脚本还按名字汇总了所有kernel，下面是fp32下最费时的几种，依次是每步执行几次、每步一共花了多少微秒、kernel的名字（太长的截掉了）：

```
每步次数  每步时间(us)  kernel
      61        1859.1  void gemv2T_kernel_val<int, int, float, float, floa...
     150        1719.9  std::enable_if<!(false), void>::type internal::gemv...
     181         756.8  void at::native::elementwise_kernel<128, 2, at::nat...
     120         584.6  void at::native::elementwise_kernel<128, 2, at::nat...
      61         504.1  void at::native::reduce_kernel<512, 1, at::native::...
     120         410.3  void at::native::vectorized_elementwise_kernel<4, a...
      60         335.2  void at::native::(anonymous namespace)::CatArrayBat...
```

排在前面的两种带着`gemv`字样，是矩阵乘向量，来自NVIDIA的cuBLAS库，它们加起来占了GPU时间的四成多。这正是上一节说的：decode时每次只喂一个词元，所有的矩阵乘法都变成了矩阵乘向量。剩下的几乎都是`at::native`开头的kernel，这是PyTorch自己的kernel库ATen里的逐元素运算（`elementwise_kernel`）和归约（`reduce_kernel`），`CatArrayBatchedCopy`是RoPE里的那次拼接。它们每一个都只跑几微秒，但数量多，加起来也不少。

### GPU大部分时间在等

把GPU上所有kernel的时间加起来，再和一步的总时间比较，`trace_decode.py`的最后一部分给出了这个比例：

```
GPU真正在算的时间：每步8.10ms，占墙上时间的11%
每步启动kernel 1238个，18种。最费时的15种：
```

这里有个地方要小心：profiler本身会拖慢CPU这边。它要记下每一个运算，这一步的总时间就从`bench.py`量到的26.47毫秒涨到了76毫秒。kernel在GPU上的执行时间不受影响，所以更公平的比法，是拿8.10毫秒去和不开profiler时的26.47毫秒比：GPU真正在算的时间，大约只占三成。剩下的七成时间，GPU都在等CPU发下一个kernel。

把profiler存下的trace画成时间线，看得更清楚。下图是用`plot_timeline.py`画的，取的是10步里耗时居中的那一步。每张图两行：上面一行是CPU，每一段是`model.py`里的一个算子函数；下面一行是GPU，每一段是一个kernel，颜色表示它属于哪个算子。上图是完整的一步，下图放大了其中的第16层：

<img src="../images/ch01/timeline.png" alt="timeline" width="674" />

上图里，CPU那一行从头到尾都是满的，GPU那一行只有稀稀拉拉的细线。放大到一层看，CPU花了2.33毫秒走完这一层的十几个函数，GPU上的41个kernel一共只算了0.25毫秒。每个kernel都在CPU那边对应的函数开始之后才出现，几微秒就算完，然后停下来，等下一个。开着profiler，CPU这边被拖慢了，图上的空隙比平时更夸张，但道理是一样的。有了这个结论，就能回答上一节的问题了。把同样的脚本换成fp16再跑一遍：

```
算子          每步调用  CPU(ms)  GPU(ms)  每步kernel
embedding          1     0.50     0.01          1
rms_norm          61    17.29     2.26        488
linear           210    17.42     2.41        210
rope              60    11.45     1.41        300
cache_write       60     4.23     0.26         60
attention         30    16.17     1.38        240
silu_mul          30     2.35     0.24         60
add               60     3.05     0.22         60
lm_head            1     0.10     0.32          1

GPU真正在算的时间：每步8.51ms，占墙上时间的10%
每步启动kernel 1420个，23种。最费时的15种：
```

和fp32比，`rms_norm`每次调用的kernel从6个变成了8个，`attention`从6个变成了8个。多出来的是精度转换：RMSNorm和softmax都要先把半精度升到fp32再算，算完再降回来，每升一次、降一次都是一个kernel。于是每步的kernel从1,238个涨到了1,420个。另一方面，权重虽然小了一半，`linear`在GPU上也确实从3.12毫秒降到了2.41毫秒，但GPU的计算时间只占三成，省下的这一点，被多出来的182次kernel启动抵消了。

这就是这一章最重要的结论：**在T4上跑这个小模型的decode，瓶颈不在GPU算得慢，而在kernel太多、每个太小，CPU发kernel的速度跟不上。** 每步26.47毫秒发了1,238个kernel，平均每个要花21微秒左右。只要这个问题不解决，kernel本身写得再快也没用。



## 算子清单

把上面的结果按算子整理一下，就是这本书要做的事。下表是fp32下decode一步的情况，最后一列是本书在哪一章换掉它：

| 算子 | 每步调用 | 每次几个kernel | GPU时间(ms) | 换掉它的章节 |
|---|---|---|---|---|
| `linear` | 210 | 1 | 3.12 | 第8章（decode），第9章（prefill） |
| `rms_norm` | 61 | 6 | 1.56 | 第6章 |
| `rope` | 60 | 5 | 1.27 | 第5章 |
| `attention` | 30 | 6 | 0.97 | 第7章（softmax），第10章 |
| `lm_head` | 1 | 1 | 0.46 | 第8章，和`linear`一样是矩阵乘向量 |
| `cache_write` | 60 | 1 | 0.25 | 第10章，和注意力一起 |
| `silu_mul` | 30 | 2 | 0.25 | 第4章 |
| `add` | 60 | 1 | 0.21 | 第11章，和别的算子融合 |
| `embedding` | 1 | 1 | 0.01 | 不换，只是按编号取一行 |

替换的顺序不按耗时，而是从容易到难：先写逐元素的`silu_mul`，学会CUDA最基本的写法；再写RoPE，学访存；然后是要做归约的RMSNorm和softmax；最后才是矩阵乘法和注意力。第11章把它们全部接回引擎，再解决上一节发现的那个大问题：把能合并的kernel合并成一个（这叫**算子融合**），再用CUDA Graphs把一整步decode录下来，一次发给GPU。

最后算一笔账，看看终点在哪里。decode每生成一个词元，模型的每一个权重都要从显存里读一遍。fp16下权重是269MB，`bench.py`最后量了一次大块拷贝，T4上搬数据的速度是：

```
拷贝512MiB，实测搬数据的速度 242GB/s
```

用269MB除以每秒242GB，大约是1.1毫秒。也就是说，只要把权重从显存里读一遍，decode一个词元最快也要1.1毫秒左右，每秒九百个词元上下。而现在是29.96毫秒，慢了约27倍。即使只看GPU真正在算的那8毫秒多，也还有7倍多的差距。这个估算第三章会算得更仔细，它是全书的标尺：每写完一个kernel，都要看看离这条线还有多远。



## 本书的规矩

后面的每一章都遵守同样几条规矩，这里先说清楚。

**一章换一个算子。** 每章把清单上的一项换成自己写的kernel，其余的都不动。换完以后，引擎照样能跑。

**处处对答案。** 每个kernel先单独和PyTorch的同一个运算比，再放回引擎里整体比。判据分几档：fp32下逐位相同，或者相对误差在舍入误差的量级；半精度下放宽到 $10^{-3}$ 左右；最后是端到端，贪婪生成的60个词元和这一章一字不差。每一章都会说清楚用的是哪一档，为什么。

**先预测，再测量。** 测速之前，先根据要读写多少字节、要做多少次运算，估出这个kernel最快能有多快，再看实测离它有多远。只报“比PyTorch快了几倍”，不说离上限多远的数字，不写进这本书。

**同一个算子写三遍。** 逐元素、归约、矩阵乘法、注意力，在CUDA、Triton、Pallas里各写一遍。三遍放在一起，才看得出三种写法各自替你管了什么，又把什么交给了你。

**只用免费的硬件。** GPU全部用Colab免费的T4，TPU全部用Colab免费的v5e。每章都有一个`colab.ipynb`，原始输出存在`code/data/`下面，书里引用的每个数都能在那里找到。



## 路线图

全书分四个部分。

**第一部分：出发。** 就是这一章和接下来的两章，只观察，不写kernel。第二章讲GPU是怎样执行的：主机和设备、异步执行、怎样正确地计时、kernel启动的开销，以及T4的结构。第三章讲速度的上限：什么时候受限于搬数据，什么时候受限于计算，把上面那笔账算清楚。

**第二部分：CUDA。** 用CUDA C++把清单上的算子逐个换掉。PyTorch提供了一个`load_inline`函数，可以把一段CUDA代码当场编译成一个Python能调用的函数。在Colab的T4上，编译一个最简单的kernel要一分钟左右，之后就和调用PyTorch的运算一样方便，不用另外搭任何构建环境。这一部分从逐元素运算写到注意力，最后接回引擎，用算子融合和CUDA Graphs去追那条上限。

**第三部分：Triton。** Triton是OpenAI开源的一种写GPU kernel的语言，长得像Python，现在业界写新算子，很多都用它。我们用Triton把同样的算子再写一遍，和CUDA版比代码量和速度，最后看看`torch.compile`自动生成的Triton代码，它也在替我们做算子融合。

**第四部分：TPU。** 换一种芯片。TPU是Google为神经网络设计的芯片，编程方式和GPU完全不同：它没有成千上万个线程让你去调度，你写的是整个程序，由编译器替你生成kernel。我们用JAX把引擎重写一遍，看编译器做了什么，处理TPU最在意的静态形状，再用Pallas手写几个算子，最后把T4和TPU放在一起对照。



## 本章小结

这一章写了全书的起点：一个两百行的SmolLM2-135M推理引擎，只用PyTorch的基本运算，每一步计算是一个小函数。在CPU上，它和`transformers`的结果逐位相同；搬上T4，fp32和fp16都生成了一字不差的60个词元。

然后用profiler看了一次decode，得到三个发现。第一，decode一个词元要启动1,238个kernel，矩阵乘法只占其中210个，其余都是RMSNorm、RoPE、注意力里那些很小的运算，每个PyTorch运算就是一个kernel。第二，GPU真正在算的时间只占三成左右，其余时间都在等CPU发下一个kernel，所以fp16虽然把权重减了一半，却因为多了精度转换的kernel，反而比fp32慢。第三，按显存带宽估算，decode一个词元最快大约1.1毫秒，而fp16下现在要将近30毫秒，差了二十多倍。

这张算子清单就是全书的目录。下一章先不急着写kernel，而是把GPU的执行方式弄清楚：CPU和GPU怎样配合，kernel的启动为什么这么贵，怎样才能量准一个kernel的时间。
