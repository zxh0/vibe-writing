# 多卡和规模（Scaling）

![cover](../aigc/ch12.png)

到这里，本书的模型都是在一张T4上训出来的。26.7M参数，一张卡绰绰有余：第六章的预训练，参数、梯度和优化器状态加起来不到半个GiB。上一章的LoRA省下了训练时的内存，可那是只训一小部分参数。要从头预训练，或者全量微调，每个参数都得配上梯度和优化器状态。模型再大下去，比如放大到Llama 3.2 1B那样的12.4亿参数，这些东西一张卡就装不下了，只能用很多张卡一起训。

这一章讲多张卡怎么分工。最常用的是**数据并行**（Data Parallelism）：每张卡一份完整的模型，各算一部分数据，再把梯度加起来。它让训练变快，却不省内存，于是有了**ZeRO**（Zero Redundancy Optimizer）：把优化器状态、梯度、连同参数本身切开，分给各张卡。模型再大，一层里的矩阵也要切给几张卡算，这是张量并行；整个模型放不下、又要跨机器，就按层切成几段，这是流水线并行。

我能用的只有Colab的一张T4，所以这一章换个办法：在Mac的CPU上开两个进程，假装是两张卡。速度没有意义，但机制是真的：两个进程真的在通信，梯度真的在加，训出来的参数可以逐位比较。手写的all-reduce和PyTorch的DDP逐位相同，手写的ZeRO和不分片的结果逐位相同，和一个进程比，只差求和顺序带来的舍入误差。最后算几笔账：一个十亿量级的模型要多少内存、训一次要多少卡时，以及第六章留下的那个问题，数据到底给多少才划算。

这一章的代码在`code/book/ch12/`下面。`config.py`、`model.py`、`adamw.py`、`schedule.py`和`export.py`从第六章原样复制。新写的有：`ddp_check.py`核对数据并行；`train_ddp.py`是第六章预训练的数据并行版，`compare_logs.py`比较两次运行的日志；`zero.py`手写ZeRO的第1阶段；`memory.py`、`cost.py`和`chinchilla.py`只做计算，不训练。全部在Mac的CPU上跑，不用Colab。



## 一张卡装不下

先看一个参数在训练时要占多少内存。第六章用的是混合精度：前向和反向在16位里算，参数和AdamW的 $\mathbf{m}$ 、 $\mathbf{v}$ 留在fp32。大模型的训练一般这样记账，出自《ZeRO: Memory Optimizations Toward Training Trillion Parameter Models》（arXiv:1910.02054）：

| 内容                                 | 每个参数 |
| ------------------------------------ | -------- |
| 16位的权重，前向、反向用             | 2字节    |
| 16位的梯度                           | 2字节    |
| fp32的权重副本，更新用               | 4字节    |
| AdamW的 $\mathbf{m}$ 和 $\mathbf{v}$ | 8字节    |
| 合计                                 | 16字节   |

第六章的写法略有不同，权重本身就是fp32，没有另存一份16位的，梯度也是fp32，合计 $4+4+8=16$ 字节，总数一样。按ZeRO的记账，这16字节里，fp32的权重副本加上 $\mathbf{m}$ 、 $\mathbf{v}$ 占了12字节，是16位权重的6倍。

本书的模型26.7M参数，16字节一个，是0.40GiB。换成Llama 3.2 1B的形状，12.4亿参数，就是18.4GiB；T4的显存是16GB，还没算激活值，就已经装不下了。7B的模型要100GiB，最大的单张卡也装不下。`memory.py`算的就是这几个数，下面讲ZeRO时会看到完整的表。

装不下有三种切法，对应这一章后面的三节。数据并行切的是数据，每张卡还是一整份，它不省内存，只是让训练变快，却是另外两种的基础。ZeRO切的是参数、梯度和优化器状态这些“账”，每张卡只记一份。张量并行和流水线并行切的是模型本身的计算。



## 数据并行（DDP）

数据并行的想法很简单：每张卡放一份完整的模型，一步要用的数据分成几份，每张卡算一份，算出的梯度加起来求个平均，大家用同一个平均梯度更新。PyTorch里叫**DistributedDataParallel**，简称DDP，见《PyTorch Distributed: Experiences on Accelerating Data Parallel Training》（arXiv:2006.15704）。



### 各算一半，梯度加起来

为什么各算一半、加起来就行？一步的loss是整批数据上的平均。整批 $2B$ 条序列分成两半，前一半的平均loss是 $L_1$ ，后一半是 $L_2$ ，整批的loss就是 $L = \frac{1}{2}(L_1 + L_2)$ 。梯度是线性的，和的梯度等于梯度的和：

$$
\nabla L = \frac{1}{2}\left(\nabla L_1 + \nabla L_2\right)
$$

所以一张卡算 $\nabla L_1$ ，另一张算 $\nabla L_2$ ，加起来除以2，就是一张卡算整批得到的梯度。这个“大家的张量加起来，结果再发给每个人”的操作，叫**all-reduce**，是多卡训练里最常用的通信。

两张卡从同样的参数出发，拿到同样的平均梯度，用同样的优化器走同样的一步，走完参数还是一样。所以数据并行只需要同步梯度，不需要同步参数，每一步之后各卡的参数自然相同。

脚本`ddp_check.py`用两种写法各训5步，数据是随机生成的词元，只为核对机制。第一种是手写的：每个进程算自己那一半，反向以后，对每个参数的梯度做一次all-reduce，再除以2：

```python
def train_by_hand(rank):
    model = new_model()
    opt = make_opt(model)
    mine = slice(rank * B, (rank + 1) * B)
    for x, y in batches():
        opt.zero_grad()
        model(x[mine], y[mine])[1].backward()
        for p in model.parameters():           # 每个参数一次all-reduce
            dist.all_reduce(p.grad)             # 两个进程的梯度相加
            p.grad /= WORLD                     # 变成平均
        opt.step()
    return model
```

这里的`rank`是进程的编号，0或1，第0号进程取整批的前一半，第1号取后一半。第二种用PyTorch的DDP，把模型包一层，训练循环和一个进程时一模一样，all-reduce藏在反向传播里：

```python
def train_ddp(rank):
    model = DDP(new_model())
    opt = make_opt(model)
    mine = slice(rank * B, (rank + 1) * B)
    for x, y in batches():
        opt.zero_grad()
        model(x[mine], y[mine])[1].backward()  # 反向时DDP已经做完all-reduce
        opt.step()
    return model.module
```

两个进程是用`torch.multiprocessing`开的，通信用gloo，这是PyTorch在CPU上用的通信后端，在GPU上换成NVIDIA的NCCL。最后，0号进程再用一个进程、整批8条序列训一遍，当作参照。在Mac上运行：

```bash
uv run python book/ch12/ddp_check.py
```

二三十秒，打印出三项比较的结果，最后一行是每一步要通信多少数据：

```
2个进程，每个进程每步4条序列，训了5步
手写：两个进程的参数逐位相同：True，7.8秒
DDP： 和手写的逐位相同：True，5.5秒
一个进程、每步8条：和手写的最大相对误差 5.9e-05
每步每个进程发出的梯度：26,747,392个fp32，102 MiB
```

前两行在意料之中：两个进程的参数逐位相同；DDP做的是同样的加法和除法，结果也和手写的逐位相同。

和一个进程比，差了5.9e-05。这不是错误，是求和的顺序不同：一个进程算整批的平均，是8条一起加；两个进程是各加4条，再把两个和加起来。浮点数的加法换个顺序，结果会差在最后一两位上。差别本来只有 $10^{-7}$ 量级，经过AdamW就被放大了：AdamW的一步大致是 $\mathbf{m}/\sqrt{\mathbf{v}}$ ，梯度很小的那些数，分子分母都小，一点舍入误差就能让步子变个样。5步下来，就差到了 $10^{-5}$ 量级。



### 通信量

最后一行是代价：每一步，每个进程都要把一整份梯度发出去，26.7M个fp32，102MiB。实际的all-reduce多半用环形的算法，每张卡只和左右两个邻居通信，不管有多少张卡，每张卡发出和收到的数据量都是梯度大小的两倍左右。

对我们的模型，这点通信不算什么。第六章在T4上一步要3秒多，102MiB走PCIe，几十毫秒就传完了。模型大了就不一样：12.4亿参数的模型，16位的梯度一步是2.5GB，卡和卡之间要有很快的连接，比如NVIDIA的NVLink，通信才不会拖后腿。

另外，DDP还有一个办法把通信藏起来：它不等反向全部算完再通信，而是把梯度攒成一桶一桶，默认每桶25MB，哪一桶的梯度都算好了，就先发出去，和后面的反向一起进行。上面手写的版本比DDP慢，可能就有这个原因：它等反向算完才开始，而且每个参数单独通信一次，一步要发几十次小消息。



### 改训练脚本

有了`ddp_check.py`说明原理，`train_ddp.py`就把第六章的预训练改成数据并行的版本。为了好读，第六章的断点续训、定期生成和对照实验的选项都去掉了，剩下的改动有五处。

第一处在开头。多卡训练通常用`torchrun`启动，几张卡就开几个进程，每个进程跑同一个脚本。`torchrun`在环境变量里告诉每个进程：自己是第几个（`RANK`），一共几个（`WORLD_SIZE`），用本机的第几张卡（`LOCAL_RANK`）。脚本读出它们，连上其他进程：

```python
def setup():
    """返回(rank, world, device)。不是torchrun启动的，就是一个进程。"""
    if "RANK" not in os.environ:
        return 0, 1, "cuda" if torch.cuda.is_available() else "cpu"
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if torch.cuda.is_available():
        local = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
        return rank, world, f"cuda:{local}"
    os.environ.setdefault("GLOO_SOCKET_IFNAME",
                          "lo0" if sys.platform == "darwin" else "lo")
    # CPU上几个进程分着用这台机器的核。
    torch.set_num_threads(max(1, os.cpu_count() // world))
    dist.init_process_group("gloo")
    return rank, world, "cpu"
```

第二处是模型包一层DDP，就是`model = DDP(raw)`这一行；优化器、梯度裁剪、存盘还是对着里面那个原来的模型`raw`。

第三处是取数据。每个进程得拿到不同的数据，否则就是同一批数据算了两遍。我们让所有进程用同一个种子的随机数生成器，抽出整批的起点，每个进程只取自己那一份：

```python
def get_batch(data, B, T, gen, rank, world, device):
    """抽B×world个起点（每个进程抽的都一样），取第rank份的B段。"""
    starts = torch.randint(0, len(data) - T - 1, (B * world,), generator=gen)
    starts = starts[rank * B:(rank + 1) * B].tolist()
    chunk = np.stack([data[s:s + T + 1] for s in starts]).astype(np.int64)
    chunk = torch.from_numpy(chunk).to(device)
    return chunk[:, :-1], chunk[:, 1:]
```

这样一来，两个进程、每个4条，和一个进程、一次8条，用的是完全一样的数据，正好拿来核对。

第四处是梯度累积。第五章讲过，显存装不下一整步的数据时，分几次前向和反向，梯度先攒着，最后再更新。数据并行时，只有最后一次反向之后才需要all-reduce，前几次没必要通信。DDP为此提供了`no_sync()`，在它里面做的反向，梯度只在本地累加：

```python
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for micro in range(args.accum):
            x, y = get_batch(train, args.batch, args.seq, gen, rank, world,
                             device)
            last = micro == args.accum - 1
            # 不是最后一次：梯度只在本地累加，先不通信
            sync = nullcontext() if last or world == 1 else model.no_sync()
            with sync:
                with amp:
                    _, loss = model(x, y)
                scaler.scale(loss / args.accum).backward()
            loss_sum += loss.item()
```

第五处，打印、验证、写日志、存模型，只有0号进程做，否则每行日志会打印两遍，两个进程还会抢着写同一个文件。每个进程算出的loss只是自己那份数据上的，打印之前先all-reduce一次，平均成整批的：

```python
        # 每个进程的loss只是自己那份数据上的，平均一下才是整批的。
        loss = torch.tensor(loss_sum / args.accum, device=device)
        if world > 1:
            dist.all_reduce(loss)
            loss /= world
        done = step + 1
        if not main_proc:               # 0号进程验证时，其他进程在下一次
            continue                    # all-reduce那里等它
```

在0号进程去验证时，其他进程照样往下训，训到下一步的all-reduce，就停在那里等0号进程回来。all-reduce要所有进程都到齐才能做，它同时也是一道关卡，把各个进程拉回同一步。

在Mac上训两次，每次60步、每步2,048个词元。第一次是一个进程，每次前向8条序列；第二次用两个进程，每个4条。Mac上的uv环境里没有`torchrun`这个命令，用`python -m torch.distributed.run`，是同一个东西：

```bash
uv run python book/ch12/train_ddp.py --name ddp1 --batch 8 --seq 128 \
    --accum 2 --steps 60 --warmup 6 --eval-every 20 --eval-batches 4
uv run python -m torch.distributed.run --nproc_per_node 2 \
    book/ch12/train_ddp.py --name ddp2 --batch 4 --seq 128 --accum 2 \
    --steps 60 --warmup 6 --eval-every 20 --eval-batches 4
```

第二条命令开头，`torchrun`会先打几行警告，说Mac上不支持输出重定向、每个进程的线程数默认设成了1，脚本自己会重新设线程数，不用管它们。后面是0号进程打印的：

```
2个进程，设备 cpu，每步 4×128×2×2 = 2,048 个词元
第    0步  验证loss 9.108
第   10步  loss 7.481  梯度范数  0.92  每秒837个词元
第   20步  loss 7.476  梯度范数  0.90  每秒756个词元
第   20步  验证loss 7.429
第   30步  loss 7.199  梯度范数  1.05  每秒747个词元
第   40步  loss 7.197  梯度范数  0.89  每秒746个词元
第   40步  验证loss 7.181
第   50步  loss 7.001  梯度范数  0.80  每秒759个词元
第   60步  loss 6.893  梯度范数  0.93  每秒757个词元
第   60步  验证loss 7.061
纯训练2.7分钟
```

一个进程的那次，打印出的loss、梯度范数和验证loss，保留三位小数时一模一样。`compare_logs.py`把两份日志逐步比较，找出差得最多的一步：

```bash
uv run python book/ch12/compare_logs.py runs/ddp1 runs/ddp2
```

训练loss最多差 $2.9 \times 10^{-6}$ ，验证loss最多差 $3.6 \times 10^{-7}$ ，都是求和顺序带来的舍入误差：

```
loss     比了60步，最大的差在第42步：7.383262 和 7.383259，差 2.9e-06
val_loss 比了4步，最大的差在第40步：7.181333 和 7.181333，差 3.6e-07
纯训练用时：ddp1 183秒，ddp2 162秒
```

最后一行的用时要打个折扣：两个进程分用这台Mac的CPU核，各自的线程少了一半，加起来的算力和一个进程差不多，快的那二十来秒说明不了什么。在真正的多卡机器上，同样的命令把`--nproc_per_node`改成卡数就行，每张卡各算各的，吞吐量才会接近卡数的倍数。



## 分片（ZeRO和FSDP）

数据并行让训练变快，可每张卡上的内存一点没省：8张卡做数据并行，每张卡都存着一整份权重、梯度和优化器状态，8份一模一样。ZeRO的想法是：既然一样，就没必要每张卡都存一整份，切成8份，每张卡只存自己那一份，用到别人那份时再要过来。



### 三个阶段

按切什么，ZeRO分三个阶段，切得越多越省内存。设参数个数是 $\Psi$ （沿用ZeRO论文的记号），卡数是 $n$ ，每张卡要存的字节数是：

$$
\begin{aligned}
\text{数据并行} &: 2\Psi + 2\Psi + 12\Psi = 16\Psi \\
\text{ZeRO-1} &: 2\Psi + 2\Psi + \frac{12\Psi}{n} \\
\text{ZeRO-2} &: 2\Psi + \frac{(2 + 12)\Psi}{n} \\
\text{ZeRO-3} &: \frac{16\Psi}{n}
\end{aligned}
$$

第1阶段只切优化器状态，它占了大头，一切就省下大半。第2阶段再切梯度：每张卡只需要自己负责的那部分参数的平均梯度，all-reduce换成**reduce-scatter**，加起来以后，每张卡只拿回自己那一份。第3阶段连权重也切，每张卡平时只存 $1/n$ 的权重，算到某一层时，先把这一层的权重从各卡收齐（all-gather），算完就扔掉。PyTorch的**FSDP**（Fully Sharded Data Parallel），就是第3阶段的实现，见《PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel》（arXiv:2304.11277）。

省内存不是白省的。第1、2阶段的通信量和数据并行一样：reduce-scatter加上更新后把参数all-gather回来，正好等于一次all-reduce。第3阶段每一层的前向和反向都要先收齐权重，通信量是数据并行的1.5倍。

脚本`memory.py`按这几个公式算。先用ZeRO论文自己的例子核对：75亿参数，64张卡，论文给的是120GB、31.4GB、16.6GB和1.9GB。再算三个模型在8张卡上的情况：

```bash
uv run python book/ch12/memory.py
```

一两秒就算完。模型都建在PyTorch的meta设备上，只有形状，不占内存，数得出参数个数就够了：

```
                        参数  卡数  数据并行    ZeRO-1    ZeRO-2    ZeRO-3
ZeRO论文的例子         7.50B    64    120.00     31.41     16.64      1.88  GB
本书的模型             0.03B     8      0.40      0.14      0.09      0.05  GiB
Llama 3.2 1B的形状     1.24B     8     18.42      6.33      4.32      2.30  GiB
Llama 2 7B的形状       6.74B     8    100.41     34.52     23.53     12.55  GiB
```

论文的四个数都对上了。12.4亿参数的模型，数据并行时每张卡18.4GiB，T4装不下；第1阶段就降到6.3GiB，8张T4就有可能训得动。7B的模型，第3阶段降到12.6GiB，8张24GB的卡也能训。

这些都还没算激活值。激活值跟着batch大小和序列长度走，大模型上往往比参数还多，常用的办法是**激活重计算**（Activation Recomputation）：前向时不存中间结果，反向用到时再算一遍，多花三分之一左右的计算，换来大半的激活内存。



### 手写ZeRO第1阶段

第1阶段最容易手写。每个参数指定一个主人，只有主人存它的 $\mathbf{m}$ 、 $\mathbf{v}$ ，只有主人更新它；更新完，主人把新的参数广播给其他进程。`zero.py`里，分参数的办法是从大到小，每次交给目前管得最少的那个进程，两个进程各管一半左右。训练循环是这样的：

```python
def train(rank, sharded):
    model = new_model()
    params = list(model.parameters())
    owner = owners(params, WORLD)
    mine = [p for p, r in zip(params, owner) if r == rank]
    opt = torch.optim.AdamW(mine if sharded else params, lr=1e-3,
                            foreach=False)
    rows = slice(rank * B, (rank + 1) * B)
    for x, y in batches():
        # 清梯度要清整个模型：分片时opt只认识自己那份参数，
        # opt.zero_grad()清不到别人管的，它们的梯度会一步步累加下去。
        model.zero_grad()
        model(x[rows], y[rows])[1].backward()
        all_reduce_grads(model)
        opt.step()                          # 分片时只更新自己的参数
        if sharded:
            for p, r in zip(params, owner):
                dist.broadcast(p.data, src=r)
    state = sum(s["exp_avg"].numel() + s["exp_avg_sq"].numel()
                for s in opt.state.values())
    return model, state
```

参数`sharded`为假时就是普通的数据并行，每个进程的优化器管全部参数；为真时只管`mine`。为了好懂，梯度还是整个all-reduce，真正的实现用reduce-scatter，每个进程只收自己那份。

注释里那件事是我写的时候踩到的坑。第一版用的是`opt.zero_grad()`，分片以后，结果和不分片的差了好几个百分点。原因是优化器只认识自己那份参数，它的`zero_grad()`只清得到这些参数的梯度；别人管的参数，梯度一步步累加下去，all-reduce出来的就不是这一步的梯度了。改成清整个模型的`model.zero_grad()`，就对上了：

```bash
uv run python book/ch12/zero.py
```

两个进程各训5步，先不分片训一次，再分片训一次，各自比较：

```
参数 26,747,392 个，2个进程各训5步
进程0：优化器状态 53,494,784 → 26,747,904 个数，参数和不分片时逐位相同：True
进程1：优化器状态 53,494,784 → 26,746,880 个数，参数和不分片时逐位相同：True
```

每个进程的优化器状态少了一半，参数和不分片时逐位相同。这一次连舍入误差都没有：分不分片，每个参数都是用同一个平均梯度、同样的运算更新的，只是换了个进程去算。



## 张量并行和流水线并行

第3阶段把权重切开存，可算到某一层时，还是要把这一层收齐，放在一张卡上算。模型大到一层都放不下，或者一层算得太慢，就要把一层里的矩阵切开，这是张量并行；整个模型放不下、又要跨机器，就按层切成几段，这是流水线并行。这里只讲思路，不写代码。

**张量并行**（Tensor Parallelism）把一层里的矩阵切开，出自《Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism》（arXiv:1909.08053）。拿FFN来说，gate和up两个矩阵按列切，每张卡算一部分中间维度；down矩阵按行切，每张卡用自己那部分中间结果，算出一个部分和，最后all-reduce加起来。注意力按头切，正好：我们的模型有8个头，切给2张卡，每张卡算4个。这样切，每层前向只需要两次all-reduce，可是每层都要通信，量又大，只在一台机器内部、卡之间有NVLink时才划算。

**流水线并行**（Pipeline Parallelism）按层切，出自《GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism》（arXiv:1811.06965）。8层的模型切给4张卡，每张卡2层，数据像流水线一样从第1张卡流到第4张。问题是等待：第1张卡算完前向，要等后面几张都算完、反向传回来才有事干。办法是把一批数据切成很多个微批次，前一个微批次交给下一张卡，这张卡马上算下一个。设有 $p$ 张卡、 $m$ 个微批次，空等的时间占

$$
\frac{p - 1}{m + p - 1}
$$

微批次越多，空等越少。流水线只在相邻的卡之间传激活值，通信量小，可以跨机器。

真正训大模型时，几种切法叠在一起用：机器内部做张量并行，机器之间做流水线并行，最外面再套一层数据并行或ZeRO。几千张卡怎么分组，本身就是一门学问。



## 规模变大以后

卡的问题解决了，从26.7M放大到十亿量级，还有三件事会变：训练更容易不稳，数据要多得多，钱也要多得多。



### 稳定性

第六章的训练一次都没有出问题，loss平平稳稳地降下来。大模型就没这么省心，训练中途loss突然往上一跳，叫**loss尖峰**（Loss Spike），有时自己回来，有时就此发散，只好退回前面的checkpoint、跳过那段数据重来。第五章提过，模型越大，学习率越小，GPT-3的1.25亿参数用 $6 \times 10^{-4}$ ，1750亿参数只用 $0.6 \times 10^{-4}$ 。

还有一些专门为稳定性加的设计。fp16的范围太窄，大模型一般用bf16，它的范围和fp32一样，不用`GradScaler`；第六章用fp16，只是因为T4不支持bf16。第一本第十三章讲过Qwen3在注意力里对 $\mathbf{q}$ 、 $\mathbf{k}$ 再做一次RMSNorm，也是为了不让注意力的分数越训越大、把训练带崩。这些在26.7M的模型上都看不出效果，规模大了才显出来。



### 数据

按Chinchilla法则，12.4亿参数要训250亿个词元左右，是第六章的五十倍。第二章下载的FineWeb-Edu分片只用了一个，换成这个规模，光是下载、分词就是一件大工程，分好的词元要几十GB，得分片存放，训练时边读边用。实际上，今天的模型训得远远不止20倍，SmolLM2-1.7B训了11万亿个词元。这么多高质量的数据从哪里来，是训练大模型最难的事情之一，第二章讲过的那些过滤和去重，到了这个规模，每一步都要在几百台机器上跑。



### 成本

第一章用 $6ND$ 估算过训练的计算量。除以一张卡每秒实际做的运算次数，就是要用多少“卡时”。实际做的，是峰值乘上利用率，这个比例叫**模型浮点利用率**（Model FLOPs Utilization，简称MFU）。第六章在T4上，我们的小模型只用上了大约10%；大模型的矩阵大，能把卡喂饱，一般能用上40%左右。`cost.py`按这两个比例估算几次训练：

```bash
uv run python book/ch12/cost.py
```

其中T4按fp16峰值65 TFLOPS、利用率10%算，A100和H100按bf16峰值312和989 TFLOPS、利用率40%算：

```
                               6ND      T4卡时    A100卡时    H100卡时
本书第六章                 8.0e+16           3      11分钟       3分钟
1.24B，Chinchilla的20倍    1.8e+20       7,885         411         130
SmolLM2-135M               1.6e+21         7万       3,606       1,138
Llama 3.2 1B               6.7e+22       286万        15万         5万
SmolLM2-1.7B               1.1e+23       479万        25万         8万
```

第一行只是换个方向复述第六章：T4的10%利用率，本来就是从那次训练量出来的，按它算是3.4小时，表里取整成了3。按Chinchilla的比例训12.4亿参数的模型，H100要130卡时，8张卡16个小时，租卡的话，几百美元就够了，个人也负担得起。真正贵的是后几行：今天的小模型都训了几万亿个词元。SmolLM2-135M的参数只有第二行的九分之一，花的算力却是它的9倍；Llama 3.2 1B要5万个H100卡时，这还只是它自己的 $6ND$ ，它是从更大的模型剪枝、蒸馏来的，Meta公布的实际用量要大好几倍。为什么要这样训，是下一节的问题。



## Scaling law

第六章留下了一个没做的实验：数据量。要验证20倍是不是真的最划算，得把模型大小和数据量一起变，训一整组模型，看同样的算力分给谁最好。Chinchilla论文就是这么做的，训了四百多个模型，从7000万参数到160亿参数。这远远超出了一张免费T4的额度，这一节只用论文的结果算一算。



### 拟合loss

《Scaling Laws for Neural Language Models》发现，loss随参数量、数据量和算力的变化，都是很规整的幂律。《Training Compute-Optimal Large Language Models》把它写成参数量 $N$ 和词元数 $D$ 的函数，再拟合出其中的常数：

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
$$

三项各有含义。 $E$ 是数据本身的熵，模型再大、数据再多也降不下去；第二项是模型太小带来的损失，第三项是数据太少带来的损失。算力 $C \approx 6ND$ 固定时，参数多了，数据就少，两项此消彼长，中间有一个让 $L$ 最小的分法，求导可以直接算出来：

$$
N_{\mathrm{opt}} = G \left(\frac{C}{6}\right)^{\frac{\beta}{\alpha + \beta}}, \quad G = \left(\frac{\alpha A}{\beta B}\right)^{\frac{1}{\alpha + \beta}}
$$

常数有一个小插曲。Chinchilla论文用了三种方法估计最优的分法，前两种都得出20倍左右，第三种就是拟合上面这个式子，给出的常数算出的比例却对不上，算力越大，比例越偏离。后来《Chinchilla Scaling: A replication attempt》（arXiv:2404.10102）从论文的图里把数据点重新取出来，发现原来的拟合有问题，重新拟合了一组： $E = 1.8172$ ， $A = 482.01$ ， $B = 2085.43$ ， $\alpha = 0.3478$ ， $\beta = 0.3658$ 。`chinchilla.py`用的是这一组。



### 最划算的比例

先看第一部分：算力固定，最划算的模型和数据各是多少。脚本`chinchilla.py`用上面那组常数，把 $N_{\mathrm{opt}}$ 的公式算一遍：

```bash
uv run python book/ch12/chinchilla.py
```

脚本输出两张表，这里先看上面那张。算力从第六章的 $8 \times 10^{16}$ 一直到 $10^{25}$ ：

```
一、算力固定，最划算的模型和数据
     算力C     参数N     词元D     D/N    loss
   8.0e+16     22.1M      604M    27.4   4.442
   1.0e+19      262M     6.36B    24.2   2.927
   1.0e+21     2.78B       60B    21.6   2.306
   5.8e+23     72.2B     1.33T    18.4   1.974
   1.0e+25      312B     5.34T    17.1   1.912
```

比例一直在20倍上下，算力大了略往下走。第四行是Chinchilla本身用的算力，给出的正是72B参数、1.33T词元，和Chinchilla的70B、1.4T对得上。第一行是第六章的算力，最划算的是22.1M参数、6亿词元，我们的26.7M、5亿词元就在旁边。

表里loss这一列不能和我们的比。它是在DeepMind的数据、DeepMind的分词器上量的，换一份数据、换一个分词器，数就全变了，能比的只是趋势和比例。



### 为什么要训过头

再看第二部分。模型固定在SmolLM2-135M的大小，一直加数据，和同样算力下最划算的模型比：

```
二、模型固定在135M参数，一直加数据
     词元D     D/N    loss   同样算力下最划算的模型    loss
      2.7B      20   3.274     120M参数， 3.03B词元    3.273
      100B     741   2.731     766M参数， 17.6B词元    2.582
      600B    4444   2.636    1.92B参数， 42.2B词元    2.373
        2T   14815   2.600    3.56B参数， 75.9B词元    2.265
```

数据加到20倍以后，135M的模型还在变好，从3.274一直降到2.600，只是越降越慢。同样的算力，交给一个更大的模型、少训一些数据，loss能更低：2T词元的算力，最划算的是3.56B参数，loss是2.265。

那么，SmolLM2-135M为什么还要训到2T？因为Chinchilla算的只是训练的账。模型训完以后要用，每回答一个问题都要算一遍，推理的花费和参数量成正比。3.56B的模型比135M大26倍，每次推理贵26倍；第一本的引擎在笔记本的CPU上就能跑SmolLM2-135M，3.56B的就吃力得多。训练只花一次钱，推理天天花，用的人越多，越值得把小模型训过头。第六章说Chinchilla法则“不管训完以后用起来划不划算”，说的就是这件事。



## 本章小结

这一章从一张卡走出去，讲模型放大以后，训练要怎么分到多张卡上，以及哪些事情会变。先算内存。混合精度训练里，一个参数要16字节：16位的权重和梯度各2字节，fp32的权重副本和AdamW的 $\mathbf{m}$ 、 $\mathbf{v}$ 共12字节。12.4亿参数就是18.4GiB，还没算激活值，一张T4就装不下了。

数据并行每张卡一份完整的模型，各算一部分数据，all-reduce把梯度加起来求平均，各卡的参数始终一样。我在Mac上开两个进程演示：手写的all-reduce和DDP逐位相同；和一个进程算整批比，只差求和顺序带来的舍入误差。第六章的预训练改成数据并行，改了五处：读进程编号、包一层DDP、每个进程取整批里自己那一份、梯度累积时用`no_sync()`、只有0号进程打印和存盘；两个进程和一个进程的日志，loss最多差 $2.9 \times 10^{-6}$ 。

数据并行不省内存，ZeRO把优化器状态、梯度、权重依次切开，每张卡只存 $1/n$ 。12.4亿参数在8张卡上，第1阶段每张卡6.3GiB，第3阶段2.3GiB。手写的第1阶段，每个进程的优化器状态减半，参数和不分片时逐位相同。一层放不下，用张量并行切矩阵；整个模型放不下、又要跨机器，用流水线并行切层。

规模变大以后，训练更容易不稳，数据要几十亿到几万亿个词元，成本按 $6ND$ 估算：12.4亿参数按20倍训，H100要130卡时。按Chinchilla的拟合，算力固定时，数据取参数量的20倍左右最划算；但今天的小模型都训得远远超过它，因为推理的花费和模型大小成正比，训练只花一次，推理天天花。

到这里，训练这件事就讲完了。最后一章换一个角度：模型训好了，大家怎么比较谁更好？新模型发布时贴出来的那张跑分表，分数是怎么算出来的，又为什么不能全信。
