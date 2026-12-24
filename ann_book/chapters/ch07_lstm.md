# 第七章：长短期记忆网络

![cover](../aigc/ch07.webp)

> **塞普·霍赫赖特 & 于尔根·施密德胡伯（Sepp Hochreiter & Jürgen Schmidhuber）** 1997年，霍赫赖特和其导师施密德胡伯共同提出了长短期记忆网络（LSTM）。画中那条横贯左右的“传送带”和几个控制开关（门控机制），巧妙地解决了普通循环网络记不住长距离信息的问题。

在第六章中，我们实现了一个字符级RNN，在迷你莎士比亚文集上训练它续写文本。它学会了拼写单词，也学会了剧本的格式，可写出来的句子连起来读，总是前言不搭后语。我们在第六章的末尾也分析了原因之一：简单RNN记不住太久以前的信息。

举个例子，假设要续写这样一段话：“我在法国长大，……（中间隔了好几句）……所以我能说一口流利的”，下一个词最可能是“法语”。可要做出这个判断，模型必须记得很久以前出现过的“法国”。对简单RNN来说，这很难做到。它的隐藏状态每一步都会被新的输入整个重新计算一遍，旧的信息一步一步被冲淡，用不了多久就几乎什么都不剩了。这个问题叫做**长距离依赖**（Long-Term Dependency）问题。第六章的历史小节提到过，它在1990年代初就已经被研究者们清楚地认识到了。从训练的角度看，这个问题和第五章深层网络训不动的问题是同一回事，都和梯度消失有关，我们留到第十四章再详细解释。

解决这个问题的经典方案，是1997年提出的**长短期记忆网络**（Long Short-Term Memory，简称LSTM），以及它在2014年的简化版**门控循环单元**（Gated Recurrent Unit，简称GRU）。它们的核心思想可以用一个字来概括：门。本章先从第六章的RNN层出发，引出“门”的概念；然后一个门一个门地拆解LSTM，再介绍更简洁的GRU；最后，我们把第六章的字符级RNN换成LSTM和GRU，在同样的语料上比一比效果。



## 门的概念

我们先来回顾一下第六章的RNN层。它的计算公式分两行，第一行根据当前输入 $\mathbf{x}$ 和上一时刻的隐藏状态 $\mathbf{h}$ ，计算新的隐藏状态 $\mathbf{h}'$ ；第二行根据新的隐藏状态 $\mathbf{h}'$ ，计算当前的输出 $\mathbf{y}$ ：

$$
\begin{aligned}
\mathbf{h}' &= \sigma(W_{xh}\mathbf{x} + W_{hh}\mathbf{h} + \mathbf{b}_h) \\
\mathbf{y} &= \sigma(W_{hy}\mathbf{h}' + \mathbf{b}_y)
\end{aligned}
$$

换句话说，一个RNN层可以看作是一个“多了隐藏状态输入的全连接层”和一个普通全连接层串在一起：先“更新记忆”，再“生成输出”。整个过程如下图所示：

<img src="../images/ch07/rnn.png" alt="rnn" width="513" />

请特别留意上图左侧红框里的部分，也就是“根据输入和旧的隐藏状态，计算新的隐藏状态”这一段。它决定了过去的信息如何影响现在，是RNN能够处理序列的关键所在。如果我们暂时忽略它内部的权重、偏置和矩阵乘法，把它看作一个整体，那么它就是一个接收输入 $\mathbf{x}$ 和旧状态 $\mathbf{h}$ 、输出一个新向量的小单元。本书把这样的小单元叫做**门**（Gate），画成一个小梯形。

为什么叫“门”呢？因为它的作用，就像一道控制信息进出的门：哪些信息可以通过，哪些信息要被拦下来。在简单RNN里，这道门还很粗糙，只有一个；到了LSTM和GRU里，它会被拆成好几道分工明确的门，分别负责“忘掉什么”“记住什么”“输出什么”。有了门的概念，RNN层的内部结构可以画成下面这样：用梯形表示门，用方块表示从隐藏状态到输出的那个普通全连接层。

<img src="../images/ch07/rnn_gate.png" alt="rnn_gate" width="335" />

这样画的好处是屏蔽了数学细节，突出了信息流动的路径。门在实现上也非常简单，和全连接层相比，它只是多了一个隐藏状态作为输入。为了便于对比，我们把第二章的玩具全连接层和门的实现放在一起：

```python
# vec_x => vec_y
def new_fc_layer(mat_w, vec_b, af):
    return lambda vec_x: af(mat_w @ vec_x + vec_b)

# vec_x, vec_h => vec_h'
def new_gate(mat_w_xh, mat_w_hh, vec_b_h, af):
    def gate(vec_x, vec_h):
        return af(mat_w_xh @ vec_x + mat_w_hh @ vec_h + vec_b_h)
    return gate
```

需要说明的是，在大多数资料里，“门”有更严格的含义：专指那些用Sigmoid激活函数输出一组0～1之间的数、再用这组数去控制别的信息能通过多少的结构。下面要介绍的LSTM里，就既有这种严格意义上的门，也有一个负责生成新信息、用Tanh激活函数的结构。为了讲解方便，本书把它们统一叫做门，具体是哪一种，我们到时候会指出来。



## 长短期记忆网络

了解了门的概念之后，我们就可以搭建LSTM了。和简单RNN相比，LSTM最关键的变化，是在隐藏状态 $\mathbf{h}$ 之外，又增加了一个状态向量，叫做**细胞状态**（Cell State），用粗体小写字母 $\mathbf{c}$ 表示。两者的分工可以简单理解为：细胞状态 $\mathbf{c}$ 是长期记忆，负责把信息跨越很多个时间步传下去；隐藏状态 $\mathbf{h}$ 是短期状态，负责当前这一步的输出。“长短期记忆”这个名字就是这么来的。

为了管理这两个状态，LSTM用了四道门，它们的输入都是当前的输入 $\mathbf{x}$ 和上一时刻的隐藏状态 $\mathbf{h}$ ：

- **遗忘门**（Forget Gate）：决定旧的细胞状态里，哪些内容要忘掉
- **输入门**（Input Gate）：决定新的信息里，哪些内容要写进细胞状态
- **输出门**（Output Gate）：决定细胞状态里，哪些内容要拿出来作为输出
- **候选门**（Candidate Gate）：生成待写入的新信息，也叫候选记忆

其中前三道是严格意义上的门，用Sigmoid激活函数，输出的每个元素都在0～1之间，像一个个阀门的开合程度；候选门用的是Tanh激活函数，输出的每个元素在-1～1之间，是真正的“内容”。LSTM层的整体结构如下图所示，图中的\*表示两个向量逐元素相乘，也就是第零章介绍过的哈达玛积：

<img src="../images/ch07/lstm.png" alt="lstm" width="799" />

把四道门的计算，以及两个状态的更新写成公式，就是下面这样。我们沿用第六章的命名方式，公式里的 $\odot$ 就是图中的\*，表示逐元素相乘。看起来有点吓人，别担心，接下来我们一道门一道门地拆开来看：

$$
\begin{aligned}
\mathbf{f} &= \sigma(W_{fx}\mathbf{x} + W_{fh}\mathbf{h} + \mathbf{b}_f) \\
\mathbf{i} &= \sigma(W_{ix}\mathbf{x} + W_{ih}\mathbf{h} + \mathbf{b}_i) \\
\mathbf{o} &= \sigma(W_{ox}\mathbf{x} + W_{oh}\mathbf{h} + \mathbf{b}_o) \\
\hat{\mathbf{c}} &= \mathrm{tanh}(W_{cx}\mathbf{x} + W_{ch}\mathbf{h} + \mathbf{b}_c) \\
\mathbf{c}' &= \mathbf{f} \odot \mathbf{c} + \mathbf{i} \odot \hat{\mathbf{c}} \\
\mathbf{h}' &= \mathbf{o} \odot \mathrm{tanh}(\mathbf{c}') \\
\mathbf{y} &= W_{hy}\mathbf{h}' + \mathbf{b}_y
\end{aligned}
$$

注意，在本章的公式里， $\sigma$ 特指Sigmoid函数，而不是像前几章那样泛指激活函数，因为LSTM的门用的确实就是Sigmoid。另外，最后一行计算输出时不用激活函数，原因第六章已经说过：后面通常还要接Softmax。



## 遗忘门

我们先来看遗忘门，它负责决定长期记忆里的哪些内容需要慢慢忘掉，如下图所示：

<img src="../images/ch07/lstm_forget.png" alt="forget_gate" width="799" />

遗忘门对应公式的第一行，以及更新细胞状态那一行的前半部分：

$$
\begin{aligned}
\mathbf{f} &= \sigma(W_{fx}\mathbf{x} + W_{fh}\mathbf{h} + \mathbf{b}_f) \\
\mathbf{c}' &= \mathbf{f} \odot \mathbf{c} + \cdots
\end{aligned}
$$

遗忘门的输出 $\mathbf{f}$ 是一个向量，每个元素都在0～1之间。它和旧的细胞状态 $\mathbf{c}$ 逐元素相乘，这就是它能决定忘掉哪些东西的关键：如果 $\mathbf{f}$ 的某个元素接近0，细胞状态里对应的那个元素就会被清空，相当于忘掉了；如果接近1，对应的元素就几乎原样保留下来。比如前面那个例子，读到“我在法国长大”时，模型可以把“法国”这个信息存进细胞状态的某几个元素里，之后只要遗忘门在这几个位置上一直输出接近1的值，这个信息就能一路保留下去。



## 输入门

光会忘还不行，还得会记。这是输入门和候选门的工作，如下图所示：

<img src="../images/ch07/lstm_input.png" alt="input_gate" width="799" />

它们对应公式的第二行、第四行，以及更新细胞状态那一行的后半部分：

$$
\begin{aligned}
\mathbf{i} &= \sigma(W_{ix}\mathbf{x} + W_{ih}\mathbf{h} + \mathbf{b}_i) \\
\hat{\mathbf{c}} &= \mathrm{tanh}(W_{cx}\mathbf{x} + W_{ch}\mathbf{h} + \mathbf{b}_c) \\
\mathbf{c}' &= \cdots + \mathbf{i} \odot \hat{\mathbf{c}}
\end{aligned}
$$

这里分工很明确：候选门负责根据当前的输入和隐藏状态，生成一份新的候选记忆 $\hat{\mathbf{c}}$ ，它的每个元素都在-1～1之间，有正有负，既可以增加记忆里的某个值，也可以减少它；输入门的输出 $\mathbf{i}$ 和遗忘门一样，每个元素都在0～1之间，负责决定这份候选记忆里，有多少要真正写进去。两者逐元素相乘，就是这一步要补充的新记忆。

把遗忘门和输入门合在一起，就得到了细胞状态的完整更新公式：被遗忘门筛选过的旧记忆，加上被输入门筛选过的新记忆。

$$
\mathbf{c}' = \mathbf{f} \odot \mathbf{c} + \mathbf{i} \odot \hat{\mathbf{c}}
$$

这个公式是整个LSTM最核心的地方，值得多看一眼。简单RNN的隐藏状态，每一步都要经过矩阵乘法和激活函数，被整个重新计算一遍；而LSTM的细胞状态，从 $\mathbf{c}$ 到 $\mathbf{c}'$ 只经过了一次逐元素乘法和一次加法。只要遗忘门打开、输入门关上，细胞状态就能几乎原封不动地传下去。你也许已经发现了，这和第五章的残差连接 $\mathbf{y} = \mathbf{x} + f(\mathbf{x})$ 颇有几分神似：都是给信息留了一条直通的路。只不过LSTM比ResNet早了将近二十年。



## 输出门

懂了遗忘门和输入门，输出门就好理解了。细胞状态是长期记忆，但并不是所有记忆在每一步都用得上，输出门负责决定这一步要从记忆里拿出哪些内容，作为新的隐藏状态，进而计算输出，如下图所示：

<img src="../images/ch07/lstm_output.png" alt="output_gate" width="800" />

输出门对应公式的第三行和最后两行：

$$
\begin{aligned}
\mathbf{o} &= \sigma(W_{ox}\mathbf{x} + W_{oh}\mathbf{h} + \mathbf{b}_o) \\
\mathbf{h}' &= \mathbf{o} \odot \mathrm{tanh}(\mathbf{c}') \\
\mathbf{y} &= W_{hy}\mathbf{h}' + \mathbf{b}_y
\end{aligned}
$$

和前面两道门一样，输出门的输出 $\mathbf{o}$ 也是一个元素在0～1之间的向量。我们先用Tanh把新的细胞状态压缩到-1～1之间，再和 $\mathbf{o}$ 逐元素相乘，就得到了新的隐藏状态 $\mathbf{h}'$ 。最后，和简单RNN一样，再用一个全连接层根据隐藏状态计算输出 $\mathbf{y}$ 。

到这里，我们就把LSTM的四道门全部拆解完了。做个简单的统计：LSTM有四道门，每道门都有两个权重矩阵和一个偏置向量，而简单RNN只有一道门，所以在隐藏状态维度相同的情况下，LSTM层更新状态的参数数量大约是简单RNN层的四倍。



## 玩具LSTM

按照惯例，我们用玩具代码把LSTM实现一遍。有了前面的 `new_gate` 函数，LSTM层的代码可以写得和公式几乎一一对应：传入四道门和一个全连接层，每一步接收输入、旧的隐藏状态和旧的细胞状态，返回输出、新的隐藏状态和新的细胞状态。

```python
def new_lstm_layer(forget_gate, input_gate, output_gate, candidate_gate,
                   fc_layer):
    def layer(vec_x, vec_h, vec_c):
        vec_f = forget_gate(vec_x, vec_h)
        vec_i = input_gate(vec_x, vec_h)
        vec_o = output_gate(vec_x, vec_h)
        vec_c_hat = candidate_gate(vec_x, vec_h)
        vec_c_new = vec_f * vec_c + vec_i * vec_c_hat
        vec_h_new = vec_o * np.tanh(vec_c_new)
        vec_y = fc_layer(vec_h_new)
        return vec_y, vec_h_new, vec_c_new
    return layer
```

代码里的 `*` 就是NumPy的逐元素乘法，第零章介绍过。接下来我们做个小实验，亲眼看看LSTM是怎么“记住”东西的。为了让每道门的开关一目了然，我们不用随机数，而是手工设置参数，并且让所有的向量和矩阵都只有一个元素：遗忘门和输出门的偏置设成5，让它们始终接近打开（Sigmoid(5)约等于0.993）；输入门只在输入为1时打开，输入为0时关上。作为对比，我们再用 `new_gate` 构造一个简单RNN的门，新状态等于 $\mathrm{tanh}(x + 0.5h)$ 。然后给两者输入同一个序列：第一步输入1，之后九步都输入0，看看它们对第一步的“记忆”能保持多久：

```python
sigmoid = lambda vec_x: 1 / (1 + np.exp(-vec_x))
identity = lambda vec_x: vec_x
m = lambda v: np.array([[v]]) # 1×1矩阵
v = lambda v: np.array([v])   # 1维向量

# 简单RNN：只有一个门，新状态 = tanh(x + 0.5h)
rnn_gate = new_gate(m(1), m(0.5), v(0), np.tanh)

# LSTM：手工设置参数，让各个门的开关一目了然
lstm = new_lstm_layer(
    forget_gate=new_gate(m(0), m(0), v(5), sigmoid),     # 始终接近1：不忘
    input_gate=new_gate(m(10), m(0), v(-5), sigmoid),    # x=1时才打开
    output_gate=new_gate(m(0), m(0), v(5), sigmoid),     # 始终接近1
    candidate_gate=new_gate(m(1), m(0), v(0), np.tanh),  # 候选记忆
    fc_layer=new_fc_layer(m(1), v(0), identity))

vec_h_rnn = v(0)
vec_h, vec_c = v(0), v(0)
for t, x in enumerate([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]):
    vec_h_rnn = rnn_gate(v(x), vec_h_rnn)
    _, vec_h, vec_c = lstm(v(x), vec_h, vec_c)
    print(f"t{t}: x={x}, RNN h={vec_h_rnn[0]:.3f}, LSTM c={vec_c[0]:.3f}")
```

运行结果如下。第一步之后，简单RNN的隐藏状态每一步都缩水一半多，到第十步只剩下0.001，几乎忘得一干二净；而LSTM的细胞状态从0.756出发，十步之后仍然有0.712，几乎没怎么变：

```
t0: x=1, RNN h=0.762, LSTM c=0.756
t1: x=0, RNN h=0.363, LSTM c=0.751
t2: x=0, RNN h=0.180, LSTM c=0.746
t3: x=0, RNN h=0.090, LSTM c=0.741
t4: x=0, RNN h=0.045, LSTM c=0.736
t5: x=0, RNN h=0.022, LSTM c=0.732
t6: x=0, RNN h=0.011, LSTM c=0.727
t7: x=0, RNN h=0.006, LSTM c=0.722
t8: x=0, RNN h=0.003, LSTM c=0.717
t9: x=0, RNN h=0.001, LSTM c=0.712
```

当然，真实的LSTM里，这些参数不是手工设置的，而是训练出来的。网络会自己学会：什么时候该打开输入门记住新东西，什么时候该关上遗忘门忘掉旧东西。



## 门控循环单元

论效果，LSTM确实很好，但它的结构也确实有点复杂：两个状态、四道门，参数多，计算量也大。那么，能不能在保留它的核心思想的同时，把结构简化一些呢？2014年，Cho等人在论文《Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation》（arXiv:1406.1078）中，提出了一种更简洁的结构，后来被称为门控循环单元，也就是GRU。顺便说一句，这篇论文的主角其实是第九章要介绍的编解码结构，GRU只是其中的一个配角。

具体来说，GRU主要做了两处简化。第一，去掉了细胞状态，重新回到只有一个隐藏状态 $\mathbf{h}$ ；第二，把LSTM的遗忘门和输入门合并成了一道**更新门**（Update Gate），再加上一道**重置门**（Reset Gate），连同生成候选状态的候选门，一共只有三道门。GRU的结构如下图所示：

<img src="../images/ch07/gru.png" alt="gru" width="747" />

它的计算公式如下，比LSTM少了好几行：

$$
\begin{aligned}
\mathbf{z} &= \sigma(W_{zx}\mathbf{x} + W_{zh}\mathbf{h} + \mathbf{b}_z) \\
\mathbf{r} &= \sigma(W_{rx}\mathbf{x} + W_{rh}\mathbf{h} + \mathbf{b}_r) \\
\hat{\mathbf{h}} &= \mathrm{tanh}(W_{hx}\mathbf{x} + W_{hh}(\mathbf{r} \odot \mathbf{h}) + \mathbf{b}_h) \\
\mathbf{h}' &= (1 - \mathbf{z}) \odot \mathbf{h} + \mathbf{z} \odot \hat{\mathbf{h}} \\
\mathbf{y} &= W_{hy}\mathbf{h}' + \mathbf{b}_y
\end{aligned}
$$

我们从第四行看起，它是GRU最核心的地方。更新门的输出 $\mathbf{z}$ 的每个元素都在0～1之间，新的隐藏状态，就是旧状态 $\mathbf{h}$ 和候选状态 $\hat{\mathbf{h}}$ 按 $1-\mathbf{z}$ 和 $\mathbf{z}$ 的比例混合起来。 $\mathbf{z}$ 接近0时，旧状态原样保留，相当于LSTM里遗忘门打开、输入门关上；接近1时，旧状态被候选状态替换，相当于遗忘门关上、输入门打开。也就是说，GRU用一道门同时做了LSTM两道门的事，而且规定了“忘掉多少，就补充多少”。

再看第三行。候选状态的计算和简单RNN几乎一样，唯一的区别是旧状态 $\mathbf{h}$ 先和重置门的输出 $\mathbf{r}$ 逐元素相乘。 $\mathbf{r}$ 的某个元素接近0时，旧状态里对应的那部分信息在计算候选状态时就被忽略了，相当于“从头开始”，所以叫重置门。

和LSTM一样，GRU的玩具代码也和公式一一对应。我们把LSTM那个手工设置参数的小实验也搬过来：更新门只在输入为1时打开，重置门始终接近打开：

```python
def new_gru_layer(update_gate, reset_gate, candidate_gate, fc_layer):
    def layer(vec_x, vec_h):
        vec_z = update_gate(vec_x, vec_h)
        vec_r = reset_gate(vec_x, vec_h)
        vec_h_hat = candidate_gate(vec_x, vec_r * vec_h)
        vec_h_new = (1 - vec_z) * vec_h + vec_z * vec_h_hat
        vec_y = fc_layer(vec_h_new)
        return vec_y, vec_h_new
    return layer

# GRU：手工设置参数，和LSTM的例子做同样的事
gru = new_gru_layer(
    update_gate=new_gate(m(10), m(0), v(-5), sigmoid),  # x=1时才更新
    reset_gate=new_gate(m(0), m(0), v(5), sigmoid),     # 始终接近1
    candidate_gate=new_gate(m(1), m(0), v(0), np.tanh), # 候选状态
    fc_layer=new_fc_layer(m(1), v(0), identity))

vec_h = v(0)
for t, x in enumerate([1, 0, 0, 0, 0, 0, 0, 0, 0, 0]):
    _, vec_h = gru(v(x), vec_h)
    print(f"t{t}: x={x}, GRU h={vec_h[0]:.3f}")
```

运行结果和LSTM的细胞状态一模一样，从0.756到0.712，十步之后仍然记得第一步的输入。只用一个状态、三道门，GRU同样做到了“长期记忆”：

```
t0: x=1, GRU h=0.756
t1: x=0, GRU h=0.751
t2: x=0, GRU h=0.746
t3: x=0, GRU h=0.741
t4: x=0, GRU h=0.736
t5: x=0, GRU h=0.732
t6: x=0, GRU h=0.727
t7: x=0, GRU h=0.722
t8: x=0, GRU h=0.717
t9: x=0, GRU h=0.712
```

那么，GRU和LSTM到底哪个更好呢？2014年底，Chung等人在《Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling》（arXiv:1412.3555）中做了系统的比较，结论是两者的效果不相上下，都明显好于简单RNN，具体哪个更好要看任务。GRU参数更少、算得更快，LSTM则更久经考验。在实际应用中，两者都被大量使用。



## 字符级LSTM

讲完原理，我们回到第六章的任务，把字符级RNN里的RNN层换成LSTM层和GRU层，看看效果有没有改善。得益于PyTorch，需要改动的代码非常少：把 `nn.RNN` 换成 `nn.LSTM` 或者 `nn.GRU` 就可以了，其余部分，包括数据、超参数、训练轮数和随机种子，都和第六章完全一样。下面是构建网络的核心代码，用命令行参数 `--cell` 选择用LSTM还是GRU：

```python
class CharLSTM(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_layers, cell):
        super().__init__()
        if cell == "lstm":
            self.rnn = nn.LSTM(vocab_size, hidden_size, num_layers)
        else:
            self.rnn = nn.GRU(vocab_size, hidden_size, num_layers)
        self.linear = nn.Linear(hidden_size, vocab_size)
```

先用LSTM训练，同样以“Long, long ago,”为种子，温度值为0.8、Top-K为10，续写300个字符。LSTM比简单RNN多了好几道门，计算量也大得多，在我的电脑上训练10轮用了大约7分钟，是第六章的两倍多。运行结果如下：

```
# uv run python ch07/char_lstm.py --cell lstm
# uv run python ch07/char_lstm.py --cell lstm --generate --temp 0.8 --top-k 10
Characters: 1,115,394, Vocab size: 65
Parameters: 873,793
Epoch [1/10], Loss: 2.9005
Epoch [2/10], Loss: 2.0569
Epoch [3/10], Loss: 1.7455
Epoch [4/10], Loss: 1.5835
Epoch [5/10], Loss: 1.4848
Epoch [6/10], Loss: 1.4202
Epoch [7/10], Loss: 1.3737
Epoch [8/10], Loss: 1.3367
Epoch [9/10], Loss: 1.3068
Epoch [10/10], Loss: 1.2839
============================================================
Long, long ago,
And, as my soul at law: be it blood such a cold
winds it were too trouble haste to fall alipt,
And therefore hath he may at heart the father profess,
Therefore the contrary: they love not for the propleance:
For once and mean fetch are no more on't not well sing.

ROMEO:
The people, will you not a
============================================================
```

再把 `--cell` 换成 `gru` 跑一遍。我们把三种网络的结果放在一起比较一下：

| 网络 | 参数数量 | 训练时间 | 最终损失值 |
| ---- | -------: | -------: | ---------: |
| 简单RNN（第六章） | 230,977 | 约3分钟 | 1.4197 |
| LSTM | 873,793 | 约7分钟 | 1.2839 |
| GRU | 659,521 | 约9分钟 | 1.2427 |

可以看到，LSTM和GRU的损失值都明显低于简单RNN，也就是说，它们预测下一个字符预测得更准了。读一读上面LSTM续写的文字，也比第六章通顺了一些，像“they love not”“no more on't”这样的短语已经颇有几分莎士比亚的味道。两者之间，GRU的损失值反而还要低一点，正好印证了前面说的，GRU和LSTM不相上下。

不过，这个比较并不完全公平。在隐藏状态都是256维的情况下，LSTM的参数数量差不多是简单RNN的四倍，GRU也接近三倍，效果的提升，有一部分可以归功于参数更多。另外，我们训练时把全文切成了100个字符一段，模型本来也没有机会学习跨度更长的依赖关系。还有一点值得一提：如果仍然用贪心策略生成，LSTM和GRU照样会很快陷入死循环，比如GRU会不停地重复“KING RICHARD III: Why, then I should be be a sill the world.”。这再次说明，死循环主要是贪心策略的问题，而不是记性的问题。



## 长短期记忆网络简史

说起LSTM的故事，还得从第六章提到的塞普·霍赫赖特讲起。1991年，他在慕尼黑工业大学读书时，在导师于尔根·施密德胡伯（[Jürgen Schmidhuber](https://en.wikipedia.org/wiki/J%C3%BCrgen_Schmidhuber)）的指导下写的毕业论文里，深入分析了简单RNN记不住长距离信息的原因。几年之后，两人在1997年正式发表了LSTM的论文。有意思的是，最早的LSTM并没有遗忘门，细胞状态只能往里加东西，没法主动清理；遗忘门是2000年前后，施密德胡伯的另一位学生菲利克斯·格斯（Felix Gers）等人加上去的，从此才有了本章介绍的这种标准形态。

和卷积神经网络一样，LSTM在提出之后也经历了漫长的沉寂，直到2010年前后，随着深度学习的崛起，才真正大放异彩。在之后的几年里，LSTM几乎成了处理序列数据的标准答案：语音识别、手写识别、机器翻译，到处都有它的身影。比如谷歌在2016年推出的神经网络机器翻译系统，核心就是多层LSTM；当时的苹果、亚马逊等公司的语音助手，背后也都用到了LSTM。

不过，LSTM和GRU终究还是循环神经网络，必须一个时间步接一个时间步地顺序计算，没法像卷积那样让GPU同时处理所有位置，序列一长就慢得让人着急。而且，尽管有了门的帮助，信息在一步步传递的过程中还是会慢慢流失。这两个问题，最终要等到本书第十一章的Transformer才得到解决。



## 本章小结

本章从简单RNN记不住长距离信息的问题出发，介绍了长短期记忆网络和门控循环单元。我们先从RNN层中抽象出了门的概念；然后引入细胞状态，逐一拆解了LSTM的遗忘门、输入门、输出门和候选门，并用玩具代码亲眼看到了LSTM如何长时间保持记忆；接着介绍了LSTM的简化版GRU，它用更新门和重置门，只靠一个隐藏状态就做到了同样的事；最后，我们把第六章的字符级RNN换成了LSTM和GRU，比较了它们在同一任务上的效果，并回顾了LSTM的历史。

（TODO：本章小结配图，和其他章保持一致）

到目前为止，我们的模型都是一个字符一个字符地读写文本。可正如第六章所说，以字符为单位，模型要先从一堆字母里拼出单词，才谈得上理解意思，负担很重。更自然的做法，是像人一样以单词为单位来处理文本。可是单词的数量成千上万，第六章的独热编码就不够用了。下一章，我们就来解决这个问题，认识大语言模型处理文本的两个基本概念：词元和词嵌入。
