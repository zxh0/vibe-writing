# 自己动手写LLM算子

Write Toy LLM Kernels for GPU and TPU (from Scratch)

> 写作计划，书名暂定。工作草稿，随讨论随时改。

## 想法

用PyTorch写一个推理引擎，搬上GPU只要几行：把张量放到`cuda`上，换成半精度。引擎快了很多，可是快在哪里，GPU上到底跑了些什么，从代码里完全看不出来。`x.to("cuda")`这一句背后，PyTorch替我们挑好了几百个kernel，每个都是别人写好、调好的。

这本书把这一层拆开。办法还是toyllm系列的老办法：从一个能跑的东西出发，一次换掉一块，每换一块都和原来的答案核对。这一次被换掉的是算子：第一章用PyTorch的基本运算写一个最小的引擎，先列出它在GPU上调用了哪些kernel，再一个一个换成自己写的。先用CUDA C++写，把线程、访存、共享内存、Tensor Core讲清楚；再用Triton写一遍，看现在业界写算子的主流方式。最后换一种芯片：把同一个模型搬到TPU上，用JAX和Pallas再写一遍，看看当编译器替你写kernel的时候，你还能控制什么。

在这里，PyTorch不是障碍，而是现成的正确答案：每个自己写的算子，都和PyTorch自带的那个比结果、比速度。

## 和其他几本书的关系

这本书是toyllm系列的第五本：

* 第一本《自己动手写LLM推理引擎》用PyTorch的张量手写了推理引擎，第十四章搬上了T4。**本书不依赖第一本，也不用它的代码**：第一章从零写一个最小的引擎，没读过第一本的读者也能顺畅读下去。模型的原理只简要交代到写kernel够用为止，想深究的地方指向第一本。
* 第二本《自己动手训练LLM》在T4上训练了一个小模型。它可以作为本书的第二个模型（待定）：自己训练的模型，跑在自己写的kernel上。
* 第四本《自己动手写深度学习框架》的最后一章讲到`torch.compile`就停了，GPU交给了别处。本书正好接上。
* xpu_book1《GPU学习笔记》只回答一个问题：一个巨大的矩阵乘法怎样在GPU上变快。本书的矩阵乘法章节简写，细节指向它。
* xpu_book2《从零设计TPU》讲TPU为什么这样设计。本书第四部分讲TPU怎样用，两本互为表里。

一句话：xpu系列讲芯片，这本书用toyllm的写法，把一个完整的模型一个算子一个算子地落到两种芯片上。

## 写作原则

* **自成一体。** 不依赖第一本的代码，也不要求读过第一本。第一章用PyTorch的基本运算从零写一个最小的引擎，和`transformers`逐位核对，再用profiler列出它在GPU上调用的每一个kernel，这张清单就是全书的目录。
* **一章换一个算子。** 每章把清单上的一项换成自己写的，换完引擎照样能跑，生成的文字照样对。
* **处处对答案。** 每个算子先单独和PyTorch比，再放回引擎里整体比。判据分几档，每章说清楚用哪一档、为什么：fp32下的相对误差；半精度下放宽的误差；最后是端到端，贪心解码生成的文字和第一章一字不差。
* **先预测，再测量。** 测速之前，先用带宽和算力估出理论上限（roofline），再看自己的kernel离它有多远。decode是访存瓶颈，这个上限是能算出来的。只报“快了几倍”不报上限的数字，不写进书里。
* **同一个算子写三遍。** 逐元素、归约、矩阵乘法、注意力，在CUDA、Triton、Pallas里各写一遍。三遍放在一起，才看得出三种编程模型各自管什么、不管什么。
* **对照真实的实现。** 每章结尾看工业界在同一个问题上怎么做：PyTorch的ATen kernel、FlashAttention、vLLM、JAX和XLA。区分文档写明的事实和本书读源码得出的推测。
* **只用免费的硬件。** GPU全部用Colab免费的T4，TPU全部用Colab免费的v5e-1。读者照着书，不花一分钱能复现每一个数。
* **正文用Markdown，配图用drawio。** 风格和toyllm系列前几本一致。

## 硬件：T4和v5e

在Colab的免费层，可选的加速器是T4 GPU和v5e-1 TPU（2026-12-19在Colab的“更改运行时类型”里看到的）。两者放在一起，正好是一组对照。v5e一列已按[Google Cloud的v5e文档](https://docs.cloud.google.com/tpu/docs/v5e)核实（2026-12-22）；T4一列凭记忆写的，**还要回到官方数据核实**：

| | T4 | v5e（单芯片） |
|---|---|---|
| 显存 | 16GB GDDR6 | 16GiB HBM |
| 显存带宽 | 约320GB/s | 819GB/s |
| 低精度算力 | 约65TFLOPS（FP16 Tensor Core） | 197TFLOPS（BF16 MXU） |
| 原生BF16 | 不支持 | 支持 |
| 写kernel的方式 | CUDA C++、Triton | JAX + Pallas |

两个现成的话题：

* **decode的速度上限。** SmolLM2-135M用半精度约270MB，decode每个词元要把权重读一遍，所以T4每秒最多一千多个词元，v5e近三千。全书反复回到这个上限。
* **数据类型。** 模型权重是bf16，T4没有原生bf16，只能用fp16或fp32；v5e上bf16是原生的。一个dtype的选择，背后是两种芯片的设计取舍。

## 技术选择（待定）

* **模型：** SmolLM2-135M（和第一本相同，但本书自己下载、自己加载）。它的几个维度在TPU上会成为话题：隐藏维度576不是128的倍数，head_dim是64，只有MXU边长128的一半。是否加上第二本训练的模型，待定。
* **起点代码（已定）：** 第一章的`code/book/ch01/model.py`，从零写的，只用PyTorch的基本张量运算，约两百行。每一步计算是一个模块级的小函数（`rms_norm`、`linear`、`rope`、`attention`……），profiler可以给它们贴标签，后面的章节要换掉哪一步就只换那一个函数。KV缓存预先分配到最大长度，为后面的CUDA Graphs和TPU的静态形状铺路。分词直接用`tokenizers`库，本书不讲分词。每章在上一章的基础上改，`code/book/chNN/`每章一个自包含的目录。
* **CUDA怎么编译：** 倾向于`torch.utils.cpp_extension.load_inline`，在Colab上即时编译，kernel源码放在`.cu`文件里由Python读入，这样正文引用的是完整的`.cu`。不用单独的构建系统。
* **Triton：** 用Colab自带的版本。T4是sm75，要先确认Triton在它上面哪些功能可用（见PoC）。
* **TPU这边用JAX，不用PyTorch/XLA。** Pallas只有JAX的接口，而且JAX的纯函数和`jit`本身就是“编译器替你写kernel”的最好入口。代价是要用JAX把引擎重写一遍，这一章正好借机对照PyTorch和JAX两种写法。PyTorch/XLA在正文里只提一句。
* **在哪里写代码：** 作者的机器是2019款Intel MacBook Pro，没有CUDA也没有TPU。所有测量都在Colab上做，每部分一个notebook，从公开镜像稀疏克隆代码。本地能做的是正确性：Triton的`TRITON_INTERPRET=1`和Pallas的`interpret=True`都能在CPU上解释执行kernel，适合调试和写测试。CUDA C++在本地没法跑。
* **原始输出（已定）：** 在Colab上跑出的原始输出放在`code/data/chNN_t4/`或`code/data/chNN_v5e/`，和代码分开。正文引用的数字必须来自那里。整个`data/`目录不进版本控制。
* **记号：** 和toyllm第一、二、四本一致，用Goodfellow那一套。全书公式不多。
* **不做的：** 训练和反向传播（第二、四本）、多卡和多芯片（只有单卡单芯片）、量化（可能放进后记）、推理服务的调度和批处理（infra_book）、芯片本身的设计（xpu_book2）。

## 要先用PoC回答的问题

动笔之前，先在Colab上回答几个会改变大纲的问题：

* **P0 环境：** Colab的T4运行时上，`load_inline`编译一个kernel要多久，`nvcc`的版本，Triton能不能在sm75上跑矩阵乘法和`tl.dot`。v5e运行时上，JAX的版本，Pallas的TPU kernel能不能跑起来。
* **P1 起点的速度：** 第一章的引擎在T4上decode每秒多少词元，离带宽上限多远，profiler里kernel launch的开销占多少。这决定第二部分的主线是“比PyTorch快”还是“讲清楚PyTorch为什么已经够快”。
* **P2 TPU上的起点：** JAX版的引擎在v5e上`jit`之后每秒多少词元；KV缓存长度变化时重新编译的代价有多大。
* **P3 本地调试：** `TRITON_INTERPRET=1`和Pallas的`interpret=True`在作者的Intel Mac上能不能用，能覆盖多少测试。
* **P4 配额：** 免费的T4和v5e一次能用多久，高峰时能不能分到。每个实验最好几分钟内跑完。

第一章的T4实测（2026-12-19，`code/data/ch01_t4/`）已经回答了一部分：

* **P0（T4这边）：** Tesla T4，sm75，40个SM；torch 2.14.1，CUDA 13.0，nvcc和ninja都有。`load_inline`编译一个最小的kernel用了59.7秒，结果正确。Triton 3.8.0的逐元素kernel正确；`tl.dot`的矩阵乘法结果正确，但2048×2048的fp16只有1.2TFLOPS，torch是42.5TFLOPS。很可能Triton在sm75上没用Tensor Core（Triton官方支持的是sm80以上），**第三部分的矩阵乘法和注意力章节要重新考虑**，先查清楚原因再定。
* **P1：** decode每步fp32 26.47ms、fp16 29.96ms（fp16反而慢）；每步1,238个kernel（fp16 1,420个），GPU真正在算的时间只占三成左右；fp16权重269MB，实测拷贝带宽242GB/s，上限约1.1ms。主线定为“先解决kernel启动的开销，再追带宽上限”。

## 文档索引

* [outline.md](outline.md)：大纲，分四部分共20章
* [chapters/](chapters/)：目前只有扉页和前言的框子
* research.md（还没写）：同类资料调研，至少要看GPU MODE的讲座、Triton官方教程、Pallas文档、《Programming Massively Parallel Processors》、“How to Scale Your Model”
