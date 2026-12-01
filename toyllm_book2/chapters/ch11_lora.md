# LoRA

![cover](../aigc/ch11.png)

前面几章，每次微调都要更新模型的全部参数，叫**全量微调**（Full Fine-Tuning）。我们的模型只有26.7M参数，全量微调不算什么；模型一大，参数、梯度和优化器状态加起来，一张卡就装不下了。上一章最后问：模型已经训好了，想让它学一件新本事，能不能不动原来的参数，只训一小部分新加的参数？**LoRA**（Low-Rank Adaptation）就是这样做的，出自《LoRA: Low-Rank Adaptation of Large Language Models》（arXiv:2106.09685）。

任务沿用第九章的冷启动：从第七章的SFT模型出发，教它做1到3位数的加法，训1,000步。全量微调和LoRA各训一次，比两样：学会了多少，看做题的正确率；忘了多少，看在第七章验证集上的loss涨了多少。结果是LoRA只训2.17%的参数，3位数的正确率比全量微调低一截，聊天的本事却忘得少。再训一个教减法的LoRA，同一个模型，挂上这个会加，换上那个会减，换一次只要几十毫秒。

这一章的代码在`code/book/ch11/`下面。`config.py`、`model.py`、`adamw.py`、`schedule.py`、`export.py`和`chat_template.py`从第九章原样复制。第九章的`addition.py`改成了`arith.py`，和`rollout.py`一样多了减法。新写的有：`lora.py`是LoRA本身；`check_lora.py`核对它；`train.py`训练，全量微调和LoRA都用它；`compare.py`、`swap.py`、`delta_rank.py`和`delta_norm.py`分析结果；`memory.py`算内存；`plot_log.py`画正确率曲线。`colab.ipynb`是在Colab上运行它们的笔记本。



## 全量微调的代价

先算一笔账。第十二章会细讲，这里只要知道：全量微调时，每个参数要存四样东西，权重、梯度和AdamW的 $\mathbf{m}$ 、 $\mathbf{v}$ ，都用fp32，一共16字节。脚本`memory.py`算我们的模型和一个Llama 2 7B形状的模型，全量微调各要多少内存，顺便把这一章后面要讲的LoRA和QLoRA也算上：

```bash
uv run python book/ch11/memory.py
```

模型都建在PyTorch的meta设备上，只有形状，不占内存，一两秒就算完。激活值跟着批大小和序列长度走，没有算进去：

```
本书的模型：参数 26,747,392 个，LoRA 581,632 个（2.17%）
  全量微调          0.40 GiB
  LoRA，基座fp32    0.11 GiB
  LoRA，基座bf16    0.06 GiB
  QLoRA，基座4位    0.02 GiB

Llama 2 7B的形状：参数 6,738,415,616 个，LoRA 19,988,480 个（0.30%）
  全量微调         100.4 GiB
  LoRA，基座fp32    25.4 GiB
  LoRA，基座bf16    12.8 GiB
  QLoRA，基座4位     3.4 GiB
```

我们的模型全量微调只要0.40GiB，T4有十几个GiB，绰绰有余。7B的模型要100GiB，最大的单张卡也装不下。16字节里，权重本身只占4字节，其余12字节都是为了训练：梯度，以及优化器给每个参数记的两个数。如果大部分参数不用训练，这12字节就省下了，权重还可以存成16位甚至4位。表里LoRA的几行就是这么来的，后面一行一行讲。



## 更新量的秩

只训一小部分参数，凭什么能学会新本事？先看全量微调到底改了什么。

全量微调前后各有一份权重，相减就是这次训练的**更新量** $\Delta\mathbf{W}$ 。一个矩阵的**秩**（Rank），可以理解成它里面有多少个“独立的方向”。一个 $512 \times 512$ 的随机矩阵，秩是512，每个方向都差不多重要；如果一个矩阵的大部分内容集中在少数几个方向上，它就近似低秩，可以用两个窄矩阵相乘来近似。

量一个矩阵在多大程度上是低秩的，用奇异值分解。它把矩阵拆成一个个方向，每个方向配一个奇异值，表示这个方向有多重要；所有奇异值的平方加起来，等于矩阵所有数的平方和。前 $k$ 个奇异值的平方占了多少，就是只留 $k$ 个方向，能留下矩阵的多少。

脚本`delta_rank.py`拿第七章的SFT模型和全量微调教完加法的`add-full`，每类矩阵算三样：改了多少，即 $\Delta\mathbf{W}$ 和原来的 $\mathbf{W}$ 大小之比；前8个和前32个奇异值的占比；再拿一个同样形状的随机矩阵，量它前8个的占比当参照。8层取平均：

```bash
uv run python book/ch11/delta_rank.py
```

在Mac上几秒钟：

```
矩阵          形状        改了多少   前8个  前32个  随机前8个
q_proj        512×512         5.8%     71%     92%         6%
k_proj        128×512         5.7%     72%     95%        13%
v_proj        128×512         5.9%     64%     92%        13%
o_proj        512×512         6.4%     52%     83%         6%
gate_proj     1408×512        5.3%     51%     80%         4%
up_proj       1408×512        5.1%     52%     81%         4%
down_proj     512×1408        5.7%     42%     72%         4%
embed_tokens  8192×512       18.8%     89%     97%         2%
```

每个矩阵改了5%到6%，前8个方向就占了一半上下，注意力的几个矩阵到了七成，前32个方向占了八九成。随机矩阵的前8个方向只占几个百分点； $\mathbf{K}$ 、 $\mathbf{V}$ 投影只有128行，最多128个方向，前8个占得多一些，也只有13%。全量微调的更新量，远比随机矩阵集中。

最后一行是词嵌入，改得最多，18.8%，也最集中。加法题只用到十个数字、加号、等号和几个英文单词，整个词表里只有这些词元的向量在变，改动自然集中在少数几个方向上。这一行后面还会提到：LoRA碰不到词嵌入。

更新量本来就近似低秩，LoRA的想法就顺理成章了：干脆只学一个低秩的更新量。LoRA论文引用了《Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning》（arXiv:2012.13255）的观察：预训练过的模型，微调时只需要在一个很小的子空间里调整，就能学会新任务。



## LoRA怎么做

具体做法分四步：原来的权重冻住，旁边加一条低秩的支路；支路一开始什么也不做；用两个参数控制支路的大小；选定加在哪些层上。



### 冻结原权重，旁边加一条支路

一个线性层原来是 $\mathbf{h} = \mathbf{W}\mathbf{x}$ ， $\mathbf{W}$ 的形状是 $d_{\mathrm{out}} \times d_{\mathrm{in}}$ 。LoRA不动 $\mathbf{W}$ ，旁边加两个小矩阵： $\mathbf{A}$ 是 $r \times d_{\mathrm{in}}$ ，先把输入压到 $r$ 维； $\mathbf{B}$ 是 $d_{\mathrm{out}} \times r$ ，再放大回输出的维度。两条路的结果加起来：

$$
\mathbf{h} = \mathbf{W}\mathbf{x} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}
$$

训练时 $\mathbf{W}$ 没有梯度，只有 $\mathbf{A}$ 和 $\mathbf{B}$ 在学。 $\mathbf{B}\mathbf{A}$ 是一个 $d_{\mathrm{out}} \times d_{\mathrm{in}}$ 的矩阵，和 $\mathbf{W}$ 一样大，可它的秩最多是 $r$ 。LoRA学的就是一个秩为 $r$ 的更新量。

省下的参数很可观。拿我们的 $\mathbf{Q}$ 投影来说， $512 \times 512$ 有262,144个参数；秩取8， $\mathbf{A}$ 和 $\mathbf{B}$ 一共 $8 \times 512 + 512 \times 8 = 8192$ 个，是原来的三十二分之一。

写成代码，就是把原来的`nn.Linear`包一层。`lora.py`里的`LoRALinear`：

```python
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r, alpha):
        super().__init__()
        self.base = base
        self.r, self.alpha = r, alpha
        self.scale = alpha / r
        out_f, in_f = base.weight.shape
        dev = base.weight.device
        # A随机：每一行是x要投影的一个方向。B为0：一开始支路的输出是0。
        self.A = nn.Parameter(torch.randn(r, in_f, device=dev)
                              / math.sqrt(in_f))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=dev))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

    def delta(self):
        """支路等价的那个(out, in)矩阵。"""
        return (self.B @ self.A) * self.scale
```

代码里的`x`是一行一个词元，所以写成`x @ self.A.T @ self.B.T`，和公式是一回事。它先算`x @ self.A.T`，得到一个 $r$ 维的向量，再乘`self.B.T`，从头到尾不用把 $\mathbf{B}\mathbf{A}$ 这个大矩阵算出来。



### 初始化

两个小矩阵不能都从0开始。 $\mathbf{B}$ 的梯度要乘上 $\mathbf{A}\mathbf{x}$ ， $\mathbf{A}$ 的梯度要乘上 $\mathbf{B}$ ，两个都是0，梯度就都是0，永远学不动。所以 $\mathbf{A}$ 随机，每个数除以 $\sqrt{d_{\mathrm{in}}}$ ，让 $\mathbf{A}\mathbf{x}$ 的大小和 $\mathbf{x}$ 差不多； $\mathbf{B}$ 从0开始。

只要 $\mathbf{B}$ 为0，支路的输出就是0，刚挂上LoRA时，模型一个数都不变。这一点很要紧：基座模型已经训好了，微调应该从它本来的样子出发，而不是一开始就被一条随机的支路打乱。



### 秩和缩放

这条支路有两个参数。秩 $r$ 决定支路能学多复杂的更新量，越大越接近全量微调，参数也越多。 $\alpha$ 控制支路的大小，支路的输出要乘上 $\alpha / r$ 。

在LoRA论文里， $\alpha$ 取第一次试的 $r$ ，以后就固定不变，再换 $r$ 时， $\alpha / r$ 跟着变小。论文说这样换秩时不用重新调学习率。现在常见的另一种做法是 $\alpha = 2r$ ，不管秩是多少，缩放都是2，本章用的就是这种。这个选择在对照实验里会有一个后果。



### 加在哪些层

我们的模型每层有7个线性层：注意力的 $\mathbf{Q}$ 、 $\mathbf{K}$ 、 $\mathbf{V}$ 、 $\mathbf{O}$ 四个投影，FFN的gate、up、down三个矩阵。LoRA论文的主要实验只加在 $\mathbf{Q}$ 和 $\mathbf{V}$ 上，后来的实践多半7个都加，本章默认也都加。词嵌入和RMSNorm的权重不加，冻住不动。

函数`add_lora()`做的就是这件事：先冻结整个模型，再把每层里指定名字的线性层换成`LoRALinear`：

```python
def add_lora(model, r=8, alpha=16, targets="q,k,v,o,gate,up,down"):
    """冻结整个模型，再把targets里的线性层换成LoRALinear。"""
    names = {TARGETS[t] for t in targets.split(",")}
    for p in model.parameters():
        p.requires_grad_(False)
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name, child in list(parent.named_children()):
                if name in names:
                    setattr(parent, name, LoRALinear(child, r, alpha))
    model.lora = {"r": r, "alpha": alpha, "targets": targets}
    return model
```

秩取8时，一层的7个矩阵加起来是72,704个参数，8层是581,632个，是基座的2.17%。字典`TARGETS`把简写换成模型里的名字，`q`是`q_proj`，`gate`是`gate_proj`，命令行里用`--targets q,v`这样的写法，选只加在哪几个上。



## 合并回原权重

训完以后， $\mathbf{W} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ 还是一个 $d_{\mathrm{out}} \times d_{\mathrm{in}}$ 的矩阵。把它算出来，写回 $\mathbf{W}$ ，再把`LoRALinear`换回普通的`nn.Linear`，模型就和原来的结构一模一样了：

```python
@torch.no_grad()
def merge_lora(model):
    """W ← W + (α/r)·BA，再把LoRALinear换回普通的nn.Linear。"""
    for name, m in lora_layers(model):
        m.base.weight += m.delta().to(m.base.weight.dtype)
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[1], m.base)
    for p in model.parameters():
        p.requires_grad_(True)
    return model
```

合并以后，推理时就没有那条支路了，不多一次乘法，第一本的引擎读进来不用做任何修改。也可以不合并，只把 $\mathbf{A}$ 和 $\mathbf{B}$ 存下来，叫**适配器**（Adapter）。函数`save_adapter()`和`load_adapter()`只存、只读 $\mathbf{A}$ 、 $\mathbf{B}$ ，外加秩、 $\alpha$ 和加在哪些层，后面换着挂LoRA时就用它们。



### 核对

脚本`check_lora.py`核对四件事：刚挂上时模型不变；训几步，变了的只有 $\mathbf{A}$ 和 $\mathbf{B}$ ；只存 $\mathbf{A}$ 、 $\mathbf{B}$ ，读回来挂上，结果一样；合并前后结果一样。基座是第七章的SFT模型，数据是随机的词元：

```bash
uv run python book/ch11/check_lora.py
```

在Mac的CPU上几秒钟，四条都对得上：

```
1. 刚挂上LoRA，logits和原来逐位相同：True
   换掉了56个线性层，可训练参数 581,632 个，是基座26,747,392个的2.17%
2. 训了5步，变了的参数：['A', 'B']
   logits和原来的相对差 0.770
3. 只存A和B，2,337,600 字节；读回来挂上，logits逐位相同：True
4. 合并以后没有LoRA层了：True，logits和合并前的相对误差 3.8e-07
```

第2条训了5步，用的是随机数据和很大的学习率 $10^{-2}$ ，logits变了77%，可变了的参数只有`A`和`B`，基座的权重一个数都没动。第3条存下来的适配器是2,337,600字节，581,632个参数，每个4字节，再加一点文件头，两兆多；完整的模型是一百多兆。第4条合并前后差 $3.8 \times 10^{-7}$ ：合并前是 $\mathbf{W}\mathbf{x}$ 和支路分开算再相加，合并后是先把矩阵加起来再乘，求和的顺序不同，差在最后几位上。



## 代码实现

训练脚本`train.py`就是第九章的冷启动，多了两个选择。加`--full`是全量微调，学习率默认 $10^{-4}$ ，和第九章一样；不加就是LoRA，用`--r`、`--alpha`、`--targets`选秩、缩放和加在哪些层。题还是现出的，每一步64道，两个数各取1到3位，按第七章的对话模板拼好，只在回答上算loss，训1,000步；`--op -`把加法换成减法。

学习率方面，LoRA默认是 $10^{-3}$ ，比全量微调大10倍。原因不难想： $\mathbf{B}$ 从0开始，支路要从无到有长出一个更新量；全量微调是在一个已经训好的权重上做小修小改。实践中，LoRA的学习率一般也比全量微调大一个数量级。对照实验会看到，LoRA用全量微调的学习率，几乎学不动。

另一处改动在最后。全量微调只存合并好的模型目录；LoRA存两样：适配器存到`adapter/`，合并以后的完整模型存到`model/`，第一本的引擎能直接读：

```python
    if not args.full:
        save_adapter(model, run_dir / "adapter")
        merge_lora(model)
    out = run_dir / "model"
    export_model(model, out, tok_path)
```

训练在Colab的T4上跑，每次一分钟多。笔记本先跑一次`check_lora.py`，然后训三个模型：全量微调和LoRA各教一次加法，再训一个教减法的LoRA。训练那一格调用的是：

```bash
python book/ch11/train.py --name add-full --init .../runs/sft/model \
    --runs .../runs --full
python book/ch11/train.py --name add-lora --init .../runs/sft/model \
    --runs .../runs
python book/ch11/train.py --name sub-lora --init .../runs/sft/model \
    --runs .../runs --op -
```

每100步，用1到4位数各200道固定的题，量一次贪婪正确率。4位数的题训练时一道也没有，看它能不能推到没见过的位数上。



## 代码效果

三个模型训完，先看学会了多少，再看忘了多少，最后看LoRA到底省了什么。



### 学会了多少

训练日志下载到`runs/`下以后，用`uv run book/ch11/plot_log.py`画出3位数加法的正确率。三幅图，这里先看左边那幅，另外两幅留到对照实验：

<img src="../images/ch11/acc.png" alt="acc" width="788" />

全量微调一路领先，LoRA落后一两百步，曲线的样子差不多。第1,000步时，全量微调是87.5%，LoRA是72.5%。全量微调这一次，和第九章的冷启动是同一个设置，结果也一模一样：第九章那张表的最后一行，同样是100%、98%、87.5%和0%。

最后再整体量一次。`compare.py`给每个模型量三样：加法、减法各1到4位数的贪婪正确率，以及在第七章SFT验证集上的loss，后者看聊天的本事忘了多少。笔记本里把第七章的SFT模型、三个主实验和后面的对照实验放在一起量，这里先看前四行：

```
                         加法                      减法
                 1位   2位   3位   4位     1位   2位   3位   4位  聊天loss
sft               0%    0%    0%    0%      2%    0%    0%    0%     1.540
add-full        100%   98%   88%    0%     14%    0%    0%    0%     2.108
add-lora        100%   98%   72%    0%     20%    0%    0%    0%     1.792
sub-lora          9%    0%    0%    0%    100%   93%   67%    0%     1.762
```

第七章的SFT模型，加法、减法都做不对。训完以后，全量微调和LoRA在1位、2位数上一样好，差别在3位数：88%对72%，LoRA少了16个点。减法的LoRA学得和加法的差不多，3位数67%。4位数，三个模型全是0%，和第九章一样：训练时没见过的位数，一道也做不对。

还有一个小现象：教加法的两个模型，1位数的减法也能对14%到20%，教减法的LoRA，1位数的加法能对9%。它们学会了“a + b = c”这样直接报答案的格式，不再写一大段铺垫，1位数的题偶尔就蒙对了。



### 忘了多少

最后一列是聊天的loss。第七章的SFT模型在自己的验证集上是1.540，全量微调教完加法，涨到2.108；LoRA只涨到1.792，涨幅不到全量微调的一半。第七章说过，微调会让模型忘掉一些原来学到的东西，减轻遗忘的办法之一，就是不动原来的参数。这里看得很清楚：同样教1,000步加法，LoRA学会的少一些，忘掉的也少一些。

这不只是我们这个小模型的现象。《LoRA Learns Less and Forgets Less》（arXiv:2405.09673）在7B和13B的模型上，比较了编程和数学上的全量微调和LoRA，结论就是它的标题：LoRA学得少，忘得也少。

为什么LoRA忘得少？一个直接的猜想是，它改得少。脚本`delta_norm.py`拿每个训完的模型和第七章的SFT模型比，量线性层和词嵌入各改了多少：

```bash
uv run python book/ch11/delta_norm.py runs/add-full/model \
    runs/add-lora/model runs/sub-lora/model
```

在Mac上几秒钟，LoRA的模型用的是合并以后的：

```
模型              线性层    词嵌入
add-full            5.6%     18.8%
add-lora           14.1%      0.0%
sub-lora           14.3%      0.0%
```

结果正好相反：LoRA把线性层改了14.1%，是全量微调的两倍多。它的学习率大10倍，改动又只能落在每个矩阵的8个方向上，这8个方向就改得很重。可它碰不到词嵌入，全量微调把词嵌入改了18.8%。LoRA改得不比全量微调少，改法不一样：全量微调哪里都动一点，LoRA集中在少数几个方向上，其余的方向原封不动。至于究竟是哪一点让它忘得少，这个实验分不清。



### 省了什么，没省什么

训练脚本的日志里，记下了优化器状态有多少个数，以及T4上显存的峰值。两次训练放在一起：

| | 全量微调 | LoRA |
| ---- | ---- | ---- |
| 可训练参数 | 26,747,392 | 581,632 |
| AdamW的 $\mathbf{m}$ 和 $\mathbf{v}$ | 53,494,784个数 | 1,163,264个数 |
| 显存峰值 | 1250 MiB | 899 MiB |
| 纯训练1,000步 | 68秒 | 72秒 |

优化器状态少了四十多倍，显存峰值却只少了28%。按每个参数16字节算，全量微调的权重、梯度和优化器状态是408MiB，LoRA是111MiB，差了297MiB，和显存峰值的差别351MiB差不多。剩下的八百多MiB，两边都要：前向时存下的激活值，反向传播要用；还有混合精度时权重的fp16副本。LoRA虽然只训 $\mathbf{A}$ 和 $\mathbf{B}$ ，可第1层的 $\mathbf{A}$ 、 $\mathbf{B}$ 要拿到梯度，反向传播还得从最后一层一路传回来，每一层的激活值都得存着。我们的模型太小，激活值占了大头，LoRA省下的那部分就不显眼；7B的模型，权重和优化器状态有100GiB，省下的就是大头。

速度更是一点没快，LoRA还慢了4秒。前向、反向还是要走整个模型，每个矩阵乘法都在；LoRA省掉的，只是基座权重的梯度和优化器那一步更新。支路本身又多了几次小矩阵乘法。LoRA省的是内存，不是计算。



## 一个基座，多个LoRA

一个适配器只有两兆多，基座一百多兆。一个基座可以配好几个适配器，要哪种本事就挂哪个。脚本`swap.py`演示这件事：读一次第七章的SFT模型，先什么都不挂，量加法和减法；挂上加法的LoRA，量一遍；换成减法的LoRA，只换 $\mathbf{A}$ 和 $\mathbf{B}$ ，基座不动，再量一遍；最后把加法的合并进基座，再挂上减法的，看两个能不能同时用。在Mac上这样运行：

```bash
uv run python book/ch11/swap.py
```

下面是笔记本在T4上的输出：

```
                         加法                      减法
                 1位   2位   3位   4位     1位   2位   3位   4位
基座              0%    0%    0%    0%      2%    0%    0%    0%
挂加法LoRA      100%   98%   72%    0%     20%    0%    0%    0%
              （换LoRA用了34毫秒）
换减法LoRA        9%    0%    0%    0%    100%   93%   67%    0%
              （换LoRA用了20毫秒）
两个都加上       30%    0%    0%    0%     50%    6%    0%    0%
```

挂上加法的就会加，换成减法的就会减，结果和前面`compare.py`量的合并好的模型一模一样。换一次几十毫秒，这还包括从Google Drive读文件。要是全量微调，加法、减法各存一个完整的模型，换一次就得重新读一百多兆。

最后一行，两个都加上，两样都不会了：加法的1位数只剩30%，减法的2位数只剩6%。两个LoRA是分别在同一个基座上训的，各自都以为只有自己在改模型；两个更新量加在一起，彼此干扰，谁也不是原来的样子了。LoRA可以随时换，但不能随便叠。想让一个模型同时会加会减，还是得把两种题放在一起训。

大模型的推理服务就是这样用LoRA的：一个基座常驻显存，给不同的用户、不同的任务挂不同的适配器，同一批请求里甚至可以各用各的。



## QLoRA

前面的LoRA省掉了基座的梯度和优化器状态，基座的权重本身还得放进显存。`memory.py`的表里，7B的模型用LoRA，基座存成fp32要25.4GiB，存成bf16要12.8GiB，比全量微调的100GiB少多了，可还是要一张不小的卡。

《QLoRA: Efficient Finetuning of Quantized LLMs》（arXiv:2305.14314）再往前走一步：基座反正不训练，就把它**量化**（Quantization）到4位，每个参数只占半个字节。计算时，用到哪个矩阵，就把它临时还原成bf16，和输入相乘，算完就扔掉；LoRA的 $\mathbf{A}$ 和 $\mathbf{B}$ 还是正常的精度，梯度穿过还原出来的基座权重，传到它们身上。7B的模型，基座只要3.4GiB左右，一张消费级的显卡就能微调。论文在一张48GB的卡上微调了65B的模型。

每个数只有4位，只能表示16个不同的值，量化会损失精度。QLoRA为此设计了一种叫NF4的4位格式：神经网络的权重大致是正态分布，大部分挤在0附近，NF4就按正态分布来安排这16个数，0附近分得细，两头分得粗。

本章不写QLoRA的代码。我们的模型只有26.7M参数，fp32也才0.1GiB，量化省不下什么；而4位的矩阵乘法要专门写GPU的内核，用PyTorch的普通运算写，只能演示原理，看不出它省内存的本事。



## 对照实验

对照实验有三组，都是LoRA、都教加法，和`add-lora`只差一个设置：

- **秩**：1、4、64，加上默认的8。
- **加在哪些层**：只加在 $\mathbf{Q}$ 、 $\mathbf{V}$ 上，这是LoRA论文的做法；只加在注意力的4个上；只加在FFN的3个上；以及默认的7个都加。
- **学习率**：用全量微调的 $10^{-4}$ 。

前面那张图的中间和右边两幅，就是前两组的3位数正确率；左边那幅里的绿线，是第三组。`compare.py`的输出里，这几次在后七行：

```
lora-r1          98%   13%    1%    0%     18%    0%    0%    0%     1.669
lora-r4         100%   92%   51%    0%     18%    0%    0%    0%     1.771
lora-r64        100%   98%   90%    0%     18%    0%    0%    0%     3.996
lora-qv          92%   12%    0%    0%     12%    0%    0%    0%     1.741
lora-attn       100%   78%   26%    0%     13%    0%    0%    0%     1.694
lora-mlp        100%   94%   52%    0%     18%    0%    0%    0%     1.809
lora-lr1e-4      88%    4%    0%    0%     17%    0%    0%    0%     1.571
```

先看秩。秩1只学会了1位数，2位数13%；秩4到了51%，秩8是72%，秩64是90%，比全量微调的88%还高。秩越大，学得越好。

可秩64的聊天loss是3.996，比全量微调的2.108还高得多，第七章学到的聊天本事几乎全忘了。原因出在缩放上。本章取 $\alpha = 2r$ ，缩放 $\alpha / r$ 总是2，秩大了也不变小；而AdamW让每个参数每一步走的步子都差不多大，秩越大，在学的数越多，加起来的更新量就越大。用`delta_norm.py`量这几次改了多少：

```bash
uv run python book/ch11/delta_norm.py runs/lora-lr1e-4/model \
    runs/lora-r1/model runs/lora-r4/model runs/lora-r64/model \
    runs/lora-qv/model runs/lora-attn/model runs/lora-mlp/model
```

几秒钟算完，前面`add-lora`是14.1%，放在一起看：

```
模型              线性层    词嵌入
lora-lr1e-4         3.1%      0.0%
lora-r1             7.9%      0.0%
lora-r4            11.6%      0.0%
lora-r64           32.1%      0.0%
lora-qv             7.6%      0.0%
lora-attn           9.5%      0.0%
lora-mlp           13.7%      0.0%
```

秩从1到64，线性层改的从7.9%一路涨到32.1%。秩64改了三分之一，模型原来的样子就保不住了。LoRA论文固定 $\alpha$ ，就是为了避免这件事：秩变大时，缩放 $\alpha / r$ 跟着变小，抵消掉更多参数带来的更大的更新量。所以用 $\alpha = 2r$ 这个习惯时，秩大了要把学习率调小。在这几次LoRA里，改得越多，聊天loss大致也涨得越多，只是不严格：`lora-qv`改得比`lora-attn`少，loss却更高。

再看加在哪些层。只加在 $\mathbf{Q}$ 、 $\mathbf{V}$ 上，3位数一道也做不对，2位数12%；4个注意力矩阵都加，26%；FFN的3个，52%；7个全加，72%。FFN的3个比注意力的4个强得多，参数也多一些，368,640个对212,992个。默认的7个都加，参数是只加 $\mathbf{Q}$ 、 $\mathbf{V}$ 的五倍多，换来的是3位数从0%到72%。LoRA论文只加 $\mathbf{Q}$ 、 $\mathbf{V}$ ，是在GPT-3那样的大模型上，任务也和我们的不同；在我们这里，学加法主要靠FFN。

最后是学习率。LoRA用全量微调的 $10^{-4}$ ，1,000步下来，1位数88%，2位数4%，3位数0%，几乎没学会；聊天loss也几乎没涨，1.571，因为线性层只改了3.1%。 $\mathbf{B}$ 从0开始，学习率小了，1,000步还长不出一个像样的更新量。LoRA的学习率要比全量微调大一个数量级，这个经验在这里看得很清楚。

速度上，LoRA加得越少越快：只加 $\mathbf{Q}$ 、 $\mathbf{V}$ 的那次，纯训练54秒，7个都加是72秒。秩从1变到64，几乎没差别，72秒到76秒：支路里的矩阵乘法本来就小，秩大一点，也还是小的。



## 本章小结

这一章在第七章的SFT模型上，用全量微调和LoRA各教了一次加法。

全量微调要更新全部参数，每个参数要存权重、梯度和AdamW的两个状态，fp32下16字节，7B的模型要100GiB。可全量微调改了的那部分，本来就近似低秩：每个矩阵的更新量，前8个方向就占了一半上下，随机矩阵只占几个百分点。

于是LoRA冻结原来的权重，在线性层旁边加一条低秩的支路 $\frac{\alpha}{r}\mathbf{B}\mathbf{A}$ 。 $\mathbf{A}$ 随机， $\mathbf{B}$ 为0，刚挂上时模型不变。秩8、7个线性层都加，可训练参数581,632个，是基座的2.17%。训完可以把 $\mathbf{B}\mathbf{A}$ 加回 $\mathbf{W}$ ，变回普通的模型，第一本的引擎不用改；也可以只存 $\mathbf{A}$ 和 $\mathbf{B}$ ，两兆多。

在T4上各训1,000步，3位数加法的正确率，全量微调87.5%，LoRA 72.5%；第七章验证集上的loss，全量微调从1.540涨到2.108，LoRA只涨到1.792。LoRA学得少一些，忘得也少一些。它省的是内存，不是计算：优化器状态少了四十多倍，速度却一点没快；我们的模型小，激活值占了大头，显存峰值只少了28%。同一个基座，挂上加法的LoRA会加，换上减法的会减，换一次几十毫秒；两个叠在一起，却两样都不会了。QLoRA把基座量化到4位，7B的模型只要3.4GiB。

对照实验里，秩越大学得越好，秩64的正确率超过了全量微调，可本章取 $\alpha = 2r$ ，缩放不随秩变小，秩64把线性层改了三分之一，聊天的本事几乎全忘了。7个线性层都加，比只加 $\mathbf{Q}$ 、 $\mathbf{V}$ 好得多，FFN比注意力更要紧。LoRA的学习率要比全量微调大一个数量级，用 $10^{-4}$ 几乎学不动。

这一章的LoRA省下了训练时的内存，可基座模型还得整个放进一张卡。模型再大下去，一张卡连基座都放不下，就得用很多张卡一起训，这是下一章的事。
