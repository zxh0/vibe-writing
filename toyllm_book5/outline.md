# 大纲

> 工作草稿，随讨论随时改。

全书只做一件事：先用PyTorch从零写一个最小的推理引擎，再把它在GPU上调用的kernel，一个一个换成自己写的，再把同一个模型搬到TPU上，用另一种方式再写一遍。

全书分四部分。第一部分写出起点引擎，不写kernel，只观察：它在GPU上调用了哪些算子，GPU是怎样执行它们的，速度的上限在哪里。第二部分用CUDA C++把算子逐个换掉，从逐元素运算一直写到注意力，最后把它们接回引擎。第三部分用Triton把同样的算子再写一遍，并看`torch.compile`自动生成的Triton代码，引出“编译器替你写kernel”这条路。第四部分换到TPU：用JAX重写引擎，看XLA做了什么，处理静态形状和KV缓存，再用Pallas手写算子，最后把T4和v5e放在一起对照。篇幅上，第四部分约占全书三分之一。

每章的结构大致固定：先提出一个问题（清单上的下一个算子，或者上一章暴露的瓶颈），写kernel，单独和PyTorch核对，放回引擎整体核对，先估上限再测速，最后对照工业界的实现。

## 第一部分　出发

### 第1章　一个最小的推理引擎

* 1.1 两百行的引擎：SmolLM2-135M的结构只交代到写kernel够用，每一步计算是一个小函数，和`transformers`逐位核对
* 1.2 跑起来：CPU一遍，T4一遍，fp32生成的文字一字不差，fp16从哪里开始分岔
* 1.3 用`torch.profiler`看一次decode：PyTorch在GPU上到底调用了哪些kernel
* 1.4 算子清单：embedding、RMSNorm、矩阵乘法、RoPE、注意力、SiLU、逐元素乘、残差加，各占多少时间
* 1.5 本书的规矩：一章换一个算子，处处对答案，先预测再测量
* 1.6 路线图：CUDA、Triton、TPU三部分各写什么
* 配图：一次decode的kernel时间线；全书路线图

### 第2章　GPU是怎样执行的

* 2.1 主机和设备：两块内存，数据要搬过去
* 2.2 异步执行：Python一行跑完了，GPU可能还没开始；为什么要`synchronize`
* 2.3 正确地计时：预热、CUDA事件、重复多次取中位数
* 2.4 kernel launch的开销：decode一个词元要启动几百个kernel，每个都有固定成本
* 2.5 T4的结构：SM、warp、寄存器、共享内存、显存，各有多大
* 对照：Nsight Systems看到的时间线
* 配图：主机和设备的时间线；T4的存储层次

### 第3章　速度的上限

* 3.1 算术强度：每读一个字节做几次运算
* 3.2 roofline：带宽和算力两条线，哪条先碰到
* 3.3 prefill和decode：一个是矩阵乘矩阵，一个是矩阵乘向量
* 3.4 算一算：SmolLM2在T4上decode的速度上限
* 3.5 和实测比：第一章的引擎离上限还有多远，差距花在了哪里
* 对照：xpu_book1的roofline章节
* 配图：T4的roofline，标出每个算子的位置

## 第二部分　CUDA

### 第4章　第一个kernel：SiLU

* 4.1 `load_inline`：在Colab上即时编译一个CUDA kernel，从Python调用
* 4.2 grid、block、thread：一个线程算一个元素
* 4.3 下标和越界：最后一个block多出来的线程
* 4.4 和`F.silu`核对，测速，算出它达到了多少显存带宽
* 4.5 融合第一个算子：SiLU和逐元素乘合成一个kernel（SwiGLU的后半段）
* 对照：PyTorch的逐元素kernel（TensorIterator）
* 配图：线程和数据的对应关系

### 第5章　访存：RoPE

* 5.1 RoPE是逐元素的，但要按特定的方式成对读数据
* 5.2 合并访存：一个warp的32个线程读连续的地址
* 5.3 布局的影响：`(T, 9, 64)`和`(9, T, 64)`，同一个kernel，两种速度
* 5.4 cos和sin表：预先算好读进来，还是在kernel里现算
* 对照：vLLM的rotary embedding kernel
* 配图：合并访存和非合并访存

### 第6章　归约：RMSNorm

* 6.1 576个数求平方和：一个线程做不完，多个线程怎样合作
* 6.2 共享内存和`__syncthreads()`：block内的树形归约
* 6.3 warp shuffle：同一个warp内不经过共享内存交换数据
* 6.4 一行一个block，还是一行一个warp
* 6.5 和第1章的RMSNorm核对：fp32和fp16下误差各是多少
* 对照：Apex和PyTorch的`rms_norm`
* 配图：树形归约；warp shuffle

### 第7章　Softmax

* 7.1 两次归约：最大值和求和
* 7.2 数值稳定：为什么要先减最大值
* 7.3 在线softmax：一遍扫完（原理在这里讲清楚，第一本第十二章有更长的推导）
* 7.4 一行很长的时候怎么办
* 对照：PyTorch的softmax kernel
* 配图：三遍、两遍、一遍的softmax

### 第8章　矩阵乘向量：decode的主角

* 8.1 decode时每个线性层都是矩阵乘向量（GEMV）
* 8.2 朴素写法：一个线程算一个输出
* 8.3 一个warp算一个输出：合并访存加warp归约
* 8.4 向量化读取：一次读128位
* 8.5 离带宽上限有多远：GEMV几乎决定了decode的速度
* 对照：cuBLAS的GEMV
* 配图：GEMV的线程分工

### 第9章　矩阵乘矩阵：prefill的主角

* 9.1 prefill时是矩阵乘矩阵（GEMM），算术强度高得多
* 9.2 分块和共享内存：一块数据被反复使用
* 9.3 Tensor Core：T4的WMMA接口，fp16进、fp32累加
* 9.4 和cuBLAS比：自己写的差多少，为什么差（简写，细节指向xpu_book1）
* 对照：xpu_book1；CUTLASS
* 配图：分块矩阵乘法；Tensor Core的一次mma

### 第10章　注意力

* 10.1 decode的注意力：一个查询向量读整个KV缓存
* 10.2 GQA：9个查询头共享3个键值头，怎样少读几遍KV缓存
* 10.3 prefill的注意力：分块加在线softmax，写成kernel
* 10.4 因果掩码：跳过整块
* 10.5 和`F.scaled_dot_product_attention()`核对；T4上它选的是哪个后端
* 对照：FlashAttention、FlashDecoding、vLLM的PagedAttention
* 配图：decode注意力的分工；分块注意力的数据流

### 第11章　接回引擎

* 11.1 把前七章的kernel全部换进引擎：生成的文字和第1章一字不差
* 11.2 端到端测速：比PyTorch快了还是慢了，各算子的时间对比
* 11.3 kernel launch的开销又出现了：融合更多算子（残差加和RMSNorm、QKV三个投影）
* 11.4 CUDA Graphs：把一次decode录下来，一次重放
* 11.5 离第三章算出的上限还有多远
* 对照：vLLM和SGLang怎样用CUDA Graphs
* 配图：替换前后的kernel时间线

## 第三部分　Triton

### 第12章　Triton入门

* 12.1 从线程到块：Triton的编程模型，一个程序处理一块数据
* 12.2 用Triton重写SiLU、RoPE、RMSNorm、softmax
* 12.3 代码量和速度：和第二部分的CUDA版本逐个对比
* 12.4 在CPU上调试：`TRITON_INTERPRET=1`
* 12.5 Triton替你管了什么：线程分工、合并访存、共享内存
* 对照：Triton官方教程；Liger Kernel
* 配图：CUDA和Triton看同一个问题的粒度

### 第13章　Triton的矩阵乘法和注意力

* 13.1 `tl.dot`：Triton里的Tensor Core
* 13.2 GEMV和GEMM各写一遍；autotune挑块大小
* 13.3 用Triton写分块注意力：比第10章的CUDA版短多少
* 13.4 接回引擎：全用Triton的引擎，和全用CUDA的比
* 对照：Triton的FlashAttention教程；FlexAttention
* 配图：autotune搜索的块大小和速度

### 第14章　torch.compile替你写了什么

* 14.1 不改引擎，加一句`torch.compile`
* 14.2 打开Inductor生成的代码：它也是Triton
* 14.3 它融合了哪些算子，和我们第11章手工融合的比
* 14.4 速度对比：手写CUDA、手写Triton、`torch.compile`、PyTorch原样
* 14.5 编译器能做到什么程度：引出第四部分，TPU上几乎全靠编译器
* 对照：第四本最后一章；PyTorch 2的论文
* 配图：同一段代码，编译前后的kernel列表

## 第四部分　TPU

### 第15章　TPU是怎样执行的

* 15.1 在Colab上打开v5e-1：一块芯片，16GB显存
* 15.2 TensorCore、MXU、VPU：TPU上没有成千上万个线程
* 15.3 MXU是128乘128的脉动阵列：为什么维度最好是128的倍数（原理指向xpu_book2）
* 15.4 VMEM和HBM：TPU的存储层次
* 15.5 先编译，再执行：TPU上没有“一个一个发射kernel”这回事
* 15.6 v5e的roofline：和第三章T4的那张放在一起
* 对照：xpu_book2；“How to Scale Your Model”
* 配图：v5e芯片的结构；T4和v5e的roofline对比

### 第16章　用JAX重写引擎

* 16.1 JAX和PyTorch：纯函数、不可变数组、权重是一棵pytree
* 16.2 读safetensors，把第1章的引擎逐个函数改写成JAX
* 16.3 和PyTorch版核对：CPU上先对一遍，再上TPU
* 16.4 `jit`：第一次慢，之后快
* 16.5 bf16：在TPU上不用再纠结fp16
* 对照：PyTorch/XLA为什么不用；MaxText的Llama实现
* 配图：同一个注意力函数的PyTorch写法和JAX写法

### 第17章　XLA替你做了什么

* 17.1 看HLO：`jit`之后的计算图长什么样
* 17.2 算子融合：XLA自动融合了什么，和第11章、第14章的手工融合对比
* 17.3 布局和填充：576维怎样摆进128的倍数
* 17.4 profiler：在TPU上看时间花在哪里
* 对照：XLA的融合规则
* 配图：融合前后的HLO

### 第18章　静态形状和KV缓存

* 18.1 KV缓存每步都在变长：每个新形状都要重新编译一次
* 18.2 预先分配最大长度，用`dynamic_update_slice`写进去
* 18.3 注意力里的掩码：只看有效的那部分
* 18.4 prompt长度怎么办：分桶
* 18.5 把整个decode循环放进`jit`：`lax.while_loop`或`lax.scan`
* 18.6 生成的文字和第1章一字不差，测速，和上限比
* 对照：vLLM在TPU上的做法；JetStream
* 配图：动态形状和静态形状的KV缓存

### 第19章　Pallas：在TPU上手写算子

* 19.1 为什么还要手写：XLA融合不了的地方
* 19.2 Pallas的编程模型：grid和BlockSpec，数据怎样从HBM搬进VMEM
* 19.3 RMSNorm和softmax：和CUDA、Triton各写一遍的版本对照
* 19.4 在CPU上调试：`interpret=True`
* 19.5 矩阵乘法：块大小要对齐MXU，bf16进、fp32累加
* 对照：Pallas官方文档和示例
* 配图：BlockSpec怎样把数组切成块

### 第20章　Pallas写注意力，以及T4和v5e的对照

* 20.1 decode注意力：KV缓存一块一块搬进VMEM
* 20.2 head_dim是64：MXU只用了一半，怎么办
* 20.3 接回JAX引擎，核对，测速
* 20.4 同一个模型在两种芯片上：速度、离上限的距离、写起来的难易
* 20.5 GPU让你写kernel，TPU让你写程序：两种设计取舍
* 对照：JAX里的Pallas FlashAttention和ragged paged attention
* 配图：全书三种写法的对照表；T4和v5e的最终成绩

## 后记

* 自己写的kernel和工业界的距离
* 没讲的：量化、多卡、推理服务、反向传播的kernel
* toyllm系列走到这里

## 附录（待定）

### 附录A　Colab环境速查

在T4和v5e运行时上怎样装环境、怎样从公开镜像取代码、免费配额的注意事项。

### 附录B　同一个算子的三种写法

全书写过的每个算子，CUDA、Triton、Pallas三个版本并排，方便查。
