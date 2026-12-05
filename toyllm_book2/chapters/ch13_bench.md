# 基准测试（Benchmark）

![cover](../aigc/ch13.png)

新模型发布，总会贴一张**基准测试**（Benchmark）的跑分表：MMLU、HellaSwag、ARC、GSM8K、HumanEval……每一项一个分数，高的加粗。这一章不训练模型，而是把这张表拆开来看：每一列在考什么，分数是怎么算出来的，同一个模型为什么在不同的表里分数对不上，以及这些分数为什么不能全信。

第六章说过，我们的模型太小，在考知识的测试上贴着随机线，所以这一章的主角换成SmolLM2-135M和Qwen3-0.6B。我们自己写一个小打分器，在三个测试上给它们打分，再挨个换提问的方式、换抠答案的规则，看分数怎么变。最后也让我们的模型考一考，看它在哪个测试上能离开随机线。

这一章的代码在`code/book/ch13/`下面。`config.py`从第四章原样复制，这里只用到它定的数据和模型目录；`download.py`下载三个测试集和两个模型；`lm.py`是打分器的核心；`hellaswag.py`、`mmlu.py`、`gsm8k.py`各考一个测试。三个模型都用`transformers`读进来：这一章关心的是分数怎么算，不是模型怎么算，何况Qwen3的结构，第一本第十三章已经手写过了。这些脚本全部在Mac的CPU上跑，`colab.ipynb`可以在T4上用大得多的题量再跑一遍。



## 一张跑分表

先看一张真实的表。下面是SmolLM2-135M的模型卡上，基座模型的那张，和上一代的SmolLM-135M比：

| 测试            | SmolLM2-135M | SmolLM-135M |
| --------------- | ------------ | ----------- |
| HellaSwag       | 42.1         | 41.2        |
| ARC（平均）     | 43.9         | 42.4        |
| PIQA            | 68.4         | 68.4        |
| MMLU（完形）    | 31.5         | 30.2        |
| CommonsenseQA   | 33.9         | 32.7        |
| TriviaQA        | 4.1          | 4.3         |
| Winogrande      | 51.3         | 51.3        |
| OpenBookQA      | 34.6         | 34.0        |
| GSM8K（5-shot） | 1.4          | 1.0         |

表下面有一行小字：除非另有说明，都是0-shot，用lighteval跑的。lighteval是HuggingFace自己的评测工具。

这张表里已经藏着这一章的大部分问题。MMLU后面注着“完形”，GSM8K后面注着“5-shot”，这些小字说的是提问的方式。**完形**（Cloze）是一种不给模型看选项的考法。一道四选一的题，最直接的考法是把四个选项连同字母A、B、C、D列在题目下面，让模型接着写一个字母；完形不列选项，而是把每个选项的原文分别接在题目后面，拼成四段完整的话，看模型给哪一段的概率最高，就算它选了哪一个。比如问“水在一个标准大气压下多少度沸腾？”，完形不问选A还是选B，而是分别算“……多少度沸腾？答案：100度”和“……多少度沸腾？答案：50度”这几段话的概率。名字来自完形填空：题目留一个空，看哪个选项填进去最通顺。

5-shot是说在题目前面先放5道带答案的例题，让模型照着样子答，这叫**少样本**（Few-shot）提示；一道例题都不放，就是0-shot。换一种方式，分数就不是这个数。有几列看着不低，其实离随机线不远：MMLU是四选一，随机猜就有25%，31.5只比它高6.5；Winogrande是二选一，51.3和随机猜的50%几乎一样。GSM8K的1.4，说明这么小的模型基本不会做应用题。

再看Qwen3。《Qwen3 Technical Report》（arXiv:2505.09388）里，Qwen3-0.6B的基座模型，MMLU是52.81，用的是5-shot；GSM8K是59.59，用的是4-shot，还要求先写出推理过程。这两个数和SmolLM2的那张表不能直接比：一个5-shot，一个0-shot；一个让模型报字母，一个比完形的对数概率。同一个测试名，底下是不同的考法。



## 常见的测试各考什么

测试有成百上千个，常见的几个大致分五类：知识、常识、数学、代码和对话，下面一类一类看。



### 知识：MMLU

第一个是MMLU，出自《Measuring Massive Multitask Language Understanding》（arXiv:2009.03300），有57个科目，从初等数学、美国历史、计算机到法律、医学，都是四选一，测试集一共14,042道。每个科目另有5道开发集的题，专门用来当例题。它考的主要是知识：模型在预训练时读没读过、记没记住这些东西。



### 常识：HellaSwag、PIQA、ARC

常识类最常见的是HellaSwag，出自《HellaSwag: Can a Machine Really Finish Your Sentence?》（arXiv:1905.07830）。每道题是一段情境，多半取自视频的字幕和WikiHow的教程，后面跟四个结尾，只有一个合理。三个错的结尾是模型生成的，又专门挑了当时的模型容易上当的那些，这叫**对抗过滤**（Adversarial Filtering）。论文发表时，人做这些题的正确率超过95%，最好的模型不到48%。今天的大模型已经接近人的水平，但对小模型，它仍然是个灵敏的测试。

另外两个，PIQA出自《PIQA: Reasoning about Physical Commonsense in Natural Language》（arXiv:1911.11641），考物理常识，比如要把东西粘起来该怎么做，两个做法选一个，随机猜是50%。ARC出自《Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge》（arXiv:1803.05457），是小学到初中的科学选择题，分简单和挑战两组，挑战组专门收检索和词语共现的办法都答错的题。



### 数学：GSM8K

数学题最常用的是GSM8K，出自《Training Verifiers to Solve Math Word Problems》（arXiv:2110.14168），是小学数学应用题，每道要两到八步算术，测试集1,319道。标准答案写出了解题过程，最后一行是“#### 答案”，过程里的算式还带着计算器的标注，比如`<<16-3-4=9>>9`。它不是选择题，要让模型写出过程，再从回答里找答案。



### 代码：HumanEval

代码题最常用的是HumanEval，出自《Evaluating Large Language Models Trained on Code》（arXiv:2107.03374），有164道手写的编程题，每道给出函数的签名和说明，让模型写函数体，再用单元测试检查对不对。分数是pass@k：每道题写 $k$ 个程序，至少一个通过测试的题占多少，和第九章的pass@k是同一个意思。论文还给出了一个更稳的算法：每道题写 $n \geq k$ 个，用组合数估计“抽 $k$ 个至少对一个”的概率，比真的只写 $k$ 个抖动小。



### 对话：MT-Bench和Chatbot Arena

前面这些都有标准答案。对话就不一样了，同一个问题有一百种好的回答。《Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena》（arXiv:2306.05685）提出了两种办法。MT-Bench有80道多轮对话的题，分写作、推理、数学、编程等八类，让GPT-4当裁判，给回答打1到10分。Chatbot Arena是一个网站，用户提一个问题，两个匿名的模型各答一遍，用户投票选更好的那个，攒下大量的票以后，再算出每个模型的排名，见《Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference》（arXiv:2403.04132）。



## 分数是怎么算出来的

测试的题目是公开的，但同一道题，可以用好几种办法让模型作答、给它判分。下面分四小节：选择题比较对数概率，它的一个变体按长度归一化，生成题从回答里找答案，开放的对话请裁判。



### 选择题：比较对数概率

最常用的办法是不让模型写答案。把每个选项分别接在题目后面，算模型写出这个选项的对数概率，挑最高的那个：

$$
\hat{\imath} = \arg\max_{i} \sum_{t \in \text{选项}_i} \log p\left(x_t \mid x_{<t}\right)
$$

求和只在选项的那几个词元上，题目部分的概率对每个选项都一样，不用算。这和第六章算每字节比特数、第八章DPO算一个回答的对数概率，用的是同一个办法：一次前向，把每个位置上正确词元的对数概率取出来加起来。

这个办法有两个好处。一是不用生成，一个选项一次前向，快。二是对小模型友好：小模型往往还写不出“答案是B”这样的话，但它对哪个选项更顺，是有感觉的。所以评测小模型的工具，大多用这种办法，SmolLM2那张表就是。



### 按长度归一化

直接比对数概率之和，长选项吃亏：每多一个词元，就多乘一个小于1的概率，对数概率加起来就更低。为了不偏向短选项，可以先除以选项的长度，比的是“平均每个字有多顺”。

用得最广的评测工具是EleutherAI的lm-evaluation-harness。它报两个数：acc直接比对数概率之和，**acc_norm**先除以选项的字符数再比。HellaSwag通常报acc_norm，这一点下面动手时就能看到为什么。除以字符数而不是词元数，是为了让不同的分词器可以比：同一个选项，在两个分词器下词元数不同，字符数一样。



### 生成题：写出答案再比对

像GSM8K这样的题，答案是一个数，没有选项可比，只能让模型写出来，再从回答里找答案，和标准答案比。难处在“找”：模型的回答千奇百怪，答案可能在“#### 18”里，可能在“\boxed{18}”里，也可能是“所以她每天挣18美元”。找答案的规则写得严，格式不对的正确答案就被判错；写得松，比如取回答里的最后一个数，又可能碰巧蒙对。第九章判加法题，取的就是回答里的最后一个数，题目简单，格式统一，这样做没有问题；GSM8K上就没这么简单了。代码题更干脆，不比文字，直接跑测试用例，通过就算对。



### 裁判：人或模型

开放的对话没有标准答案，只能找个裁判。让大模型来当裁判，这叫**大模型当裁判**（LLM-as-a-judge），便宜、快，但裁判自己有偏好。MT-Bench的论文就发现了几种：两个回答摆在一起时，裁判偏向放在前面的那个；偏向更长的回答；偏向和自己风格像的回答，也就是自己家的模型。

而Chatbot Arena让人当裁判，两两比较，和第八章的偏好数据是同一个思路：不问“这个回答几分”，只问“两个里哪个好”。攒下的票，用Bradley-Terry模型算出每个模型的分数，第八章讲过，DPO的推导就从这个模型出发。人当裁判也有偏好，比如喜欢更长、格式更花哨的回答。



## 同一个测试，分数为什么对不上

把上面的几个选择列出来，每一个都会让同一个模型、同一个测试的分数变：

* 提问的格式：列出选项、让模型报字母，还是不列选项、比完形的对数概率；
* 几个例题：0-shot、5-shot，例题从哪里挑；
* 要不要套对话模板，要不要先让模型一步步推理；
* 选择题比对数概率之和，还是除以长度以后再比；
* 生成题用什么规则找答案，生成时用不用采样、最长写多少。

评测工具lm-evaluation-harness的作者写过一篇《Lessons from the Trenches on Reproducible Evaluation of Language Models》（arXiv:2405.14782），讲的就是这件事：论文里的分数常常复现不出来，原因多半不是谁做错了，而是这些设置没写清楚，或者两家的默认值不一样。所以看到两张表上同一个测试的分数，先看小字：几shot，什么格式，用什么工具跑的。



## 动手：写一个小打分器

上面讲的几种算法，写成代码并不长。这一节写一个小打分器，在三个测试上给SmolLM2-135M和Qwen3-0.6B打分，再把我们第六章的基座模型也放进来。为了在Mac的CPU上跑得完，题量取得很小：HellaSwag 500道，MMLU 200道，GSM8K只有20道，分数的误差不小：在 $n$ 道题上量出正确率 $p$ ，**标准误差**（Standard Error）大约是 $\sqrt{p(1-p)/n}$ ，本章最后一节再细讲；所以看的是差别的方向，不是小数点后面。两个模型的身份也不一样：SmolLM2-135M用的是基座模型，Qwen3-0.6B用的是带思考开关的对话模型，后面拿它和技术报告里基座模型的分数比时，要记着这一点。先下载测试集和两个模型：

```bash
env -u HTTPS_PROXY -u https_proxy -u HTTP_PROXY -u http_proxy \
    uv run python book/ch13/download.py
```

三个测试集都是MIT许可证，加起来十几兆，存到`data/bench/`；两个模型存到`models/`，第四章已经下过的会跳过。脚本最后列出每个文件的大小：

```
mmlu_test.parquet          3,504,718 字节
mmlu_dev.parquet              76,504 字节
hellaswag_val.parquet      6,315,951 字节
gsm8k_test.parquet           419,088 字节
gsm8k_train.parquet        2,306,545 字节
SmolLM2-135M             269,060,552 字节
Qwen3-0.6B              1,503,300,328 字节
```



### 打分器

打分器的核心在`lm.py`里，最要紧的是`score`：给定上文和几个候选的续写，算出每个续写的对数概率。看着简单，第一个坑在分词。上文和续写分开分词，接起来，和整段一起分词，结果可能不一样：BPE会把续写开头的空格和后面的字粘成一个词元，上文末尾如果也有空格，两边就对不上。所以整段一起分，再从中间切开：

```python
    def split(self, context, continuation):
        """把上文和续写一起分词，再从中间切开。

        分开分词，边界上的词元可能和一起分时不一样（比如上文末尾的空格，
        一起分时会和续写的第一个词粘成一个词元）。所以整段一起分，上文占
        前面几个词元，剩下的都算续写。上文末尾的空格挪到续写开头，免得
        被单独切出来。
        """
        n = len(context) - len(context.rstrip(" "))
        if n:
            context, continuation = context[:-n], context[-n:] + continuation
        whole = self.encode(context + continuation)
        k = len(self.encode(context))
        return whole[:k], whole[k:]
```

这也是lm-evaluation-harness的做法。切好以后，几个候选拼成几行，一次前向算完，把续写那几个位置上正确词元的对数概率加起来，就是`score`的结果。

第二个坑在速度。Qwen3的词表有151936个词元，输出层是一个 $1024 \times 151936$ 的矩阵。输出层占了全模型四分之一的计算，MMLU的5-shot提示词有八百个词元上下，每个位置都过一遍输出层、再算一遍softmax，又慢又占内存；可我们只需要最后几个位置的logits。`transformers`的模型有一个参数`logits_to_keep`，只算最后几个位置。几行长短不一的序列，要让它们都在最右边结束，就得在左边补齐，第十章让老师写回答时也是这样补的。这一改，分数逐位不变，速度快了一些。

另外两个函数简单一些：`next_logp`给字母选择题用，只看下一个词元是“ A”、“ B”、“ C”、“ D”的概率；`generate`贪婪解码，给GSM8K用。



### HellaSwag：acc和acc_norm

脚本`hellaswag.py`把每道题的情境和四个结尾按lm-evaluation-harness的方式整理好，四个结尾各算一次对数概率，同时比两种挑法：

```python
        conts = [" " + e for e in item["endings"]]
        scores = [lp for lp, _ in lm.score(item["query"], conts)]
        norm = [lp / len(c) for lp, c in zip(scores, conts)]
        pick = max(range(4), key=lambda i: scores[i])
        pick_norm = max(range(4), key=lambda i: norm[i])
```

其中`scores`是对数概率之和，`norm`是除以字符数以后的。三个模型各考验证集的前500道题，`--show 2`打印出第一个模型在前两道题上的分数：

```bash
uv run python book/ch13/hellaswag.py models/SmolLM2-135M \
    models/Qwen3-0.6B runs/pretrain/model --n 500 --show 2
```

在Mac上二十分钟左右。每个结尾一行，打勾的是正确答案，后面依次是对数概率之和、除以字符数以后的值和字符数：

```
HellaSwag验证集前500道题，随机猜是25%

Roof shingle removal: A man is sitting on a roof. He
     -38.98  -1.026   38字  is using wrap to wrap a pair of skis.
     -31.59  -1.128   28字  is ripping level tiles off.
     -21.48  -0.796   27字  is holding a rubik's cube.
  ✓  -28.59  -0.773   37字  starts pulling up roofing on a roof.

Clean and jerk: A lady walks to a barbell. She bends down and grabs the
pole. The lady
     -23.83  -0.794   30字  swings and lands in her arms.
     -11.64  -0.431   27字  pulls the barbell forward.
     -18.37  -0.483   38字  pulls a rope attached to the barbell.
  ✓  -21.19  -0.493   43字  stands and lifts the weight over her head.

                     acc  acc_norm   （标准误差最大2.2%）
SmolLM2-135M       39.4%     44.0%
Qwen3-0.6B         39.6%     47.8%
pretrain           32.4%     39.6%
```

第一道题正好说明了长度的问题。按对数概率之和，SmolLM2挑的是“is holding a rubik's cube.”，-21.48最高；正确答案“starts pulling up roofing on a roof.”长了10个字，和是-28.59，排第二。除以字符数以后，正确答案是-0.773，比魔方那个的-0.796高，acc_norm就挑对了。第二道题，两种挑法都选了最短的“pulls the barbell forward.”，都错了：小模型觉得“拉杠铃”比“把杠铃举过头顶”顺口。

汇总的表里，三个模型的acc_norm都比acc高4.6到8.2个点，这就是HellaSwag通常报acc_norm的原因。SmolLM2的44.0%，和模型卡上的42.1相差不到一个标准误差：我们只考了一万道里的500道，预处理和lighteval也不完全一样。Qwen3-0.6B是47.8%，大了4倍多，只高了3.8个点，何况它是对话模型，和SmolLM2的基座模型并不完全可比；HellaSwag对这个尺寸的模型已经不太灵敏了，Qwen3的技术报告里也没有报它。



### MMLU：换一种问法

脚本`mmlu.py`从测试集里随机抽200道，用前面说过的几种问法各考一遍。字母的问法照抄lm-evaluation-harness：一行说明是哪个科目，然后是题目、四个选项，最后是“Answer:”，看下一个词元是哪个字母。5-shot就是在前面先放同一科目的5道例题，连答案一起：

```python
def letter_block(r, with_answer):
    lines = [r["question"].strip()]
    lines += [f"{L}. {c}" for L, c in zip(LETTERS, r["choices"])]
    answer = f" {LETTERS[r['answer']]}\n\n" if with_answer else ""
    return "\n".join(lines) + "\nAnswer:" + answer


def letter_prompt(r, shots):
    head = ("The following are multiple choice questions (with answers) "
            f"about {subject_name(r['subject'])}.\n\n")
    return head + "".join(letter_block(s, True) for s in shots) \
        + letter_block(r, False)
```

完形的问法不列选项，只有“Question: 题目”和“Answer:”，四个选项的原文分别接在后面，除以字符数再比，和HellaSwag的acc_norm一样。对话模板的问法只给Qwen3：套上它的对话模板，关掉思考，请它只回答一个字母。三个模型一起跑：

```bash
uv run python book/ch13/mmlu.py models/SmolLM2-135M \
    models/Qwen3-0.6B runs/pretrain/model
```

在Mac上要四十分钟左右，大半花在Qwen3的5-shot上。每考完一种问法打印一行，最后汇总成表：

```
MMLU测试集随机抽200道题（49个科目），随机猜是25%，标准误差最大3.5%
  SmolLM2-135M  字母，0-shot   27.0%
  SmolLM2-135M  字母，5-shot   29.5%
  SmolLM2-135M  完形，0-shot   27.5%
  Qwen3-0.6B    字母，0-shot   39.5%
  Qwen3-0.6B    字母，5-shot   51.0%
  Qwen3-0.6B    完形，0-shot   36.5%
  Qwen3-0.6B    对话模板       35.0%
  pretrain      字母，0-shot   24.0%
  pretrain      字母，5-shot   29.5%
  pretrain      完形，0-shot   30.0%

                  字母，0-shot  字母，5-shot  完形，0-shot      对话模板
SmolLM2-135M             27.0%         29.5%         27.5%              
Qwen3-0.6B               39.5%         51.0%         36.5%         35.0%
pretrain                 24.0%         29.5%         30.0%
```

先看SmolLM2-135M，三种问法都在27%到30%之间，离25%不到两个标准误差，基本就是随机线。模型卡上的31.5%是完形的问法、考全部14,042道题得来的，比随机猜高的那6.5个点，要上千道题才量得出来。

换成Qwen3-0.6B，就看得出问法的影响了。同样是报字母，前面加5道例题，从39.5%涨到51.0%，涨了11.5个点；例题没有教它任何知识，只是让它看清了这个格式：看完选项，接着写一个字母。51.0%和技术报告里基座模型5-shot的52.81很接近，虽然一个是对话模型、一个是基座模型。完形的问法也不高，36.5%，比0-shot报字母还低：MMLU的选项常常是一个数、一个短语，单独拿出来比顺不顺口，比不出对错；大一些的模型已经会看选项、报字母了，用不着完形。套上对话模板、请它直接回答，也只有35.0%，比不套模板的5-shot低了16个点。同一个模型、同样200道题，最低的问法和最高的差了16个点，这就是看跑分表时要先看小字的原因。



### GSM8K：换一条抠答案的规则

脚本`gsm8k.py`让模型写出解题过程，再用三条规则从回答里找答案：

```python
def extract(text):
    """三种规则各抠出一个数，抠不到是None。"""
    out = {}
    m = re.search(rf"####\s*({NUM})", text)
    out["####"] = number(m.group(1)) if m else None
    m = re.findall(rf"\\boxed\{{\s*\\?\$?({NUM})", text)
    out["boxed"] = number(m[-1]) if m else None
    m = re.findall(NUM, text)
    out["最后一个数"] = number(m[-1]) if m else None
    return out
```

问法有两种。5-shot在前面放训练集的5道题和标准答案，模型照着写，写到下一个“Question:”为止；对话模板只给Qwen3，按Qwen的惯例，请它一步步推理，把答案放进`\boxed{}`。生成很慢，在Mac上20道题就要将近一个小时：

```bash
uv run python book/ch13/gsm8k.py models/SmolLM2-135M models/Qwen3-0.6B \
    --n 20
```

脚本先打印每种问法的第一个回答，最后是汇总的表。三条规则给的是同一份回答：

```
                                  ####       boxed  最后一个数
SmolLM2-135M  5-shot                5%          0%          5%
Qwen3-0.6B    5-shot               30%          0%         30%
Qwen3-0.6B    对话模板              0%         50%         45%
```

前面打印的回答说明了为什么。Qwen3在5-shot下学足了例题的样子，连计算器的标注都照抄，“16 - 7 = <<16-7=9>>9 eggs”，最后一行是“#### 18”。套上对话模板，它换成了自己习惯的写法：Markdown的小标题、分隔线、LaTeX公式，最后是一个`\boxed{18}`，后面还跟着“dollars”。用`####`的规则给后者打分，一道都不对；用`\boxed{}`的规则给前者打分，也一道都不对。同一个模型，同一份回答，0%和50%只隔着一条正则表达式。最宽松的“最后一个数”也不总是最高：对话模板下，有的回答`\boxed{}`里的答案是对的，后面又写了别的数，就被判错了。

至于SmolLM2-135M，它在5-shot下写了几行就开始原地打转，和第十章的学生一样，20道题只答对了一道。20道题太少，30%和50%的标准误差都在10个点以上，这一节只看规则的影响；`colab.ipynb`在T4上考250道，误差会小得多。技术报告里Qwen3-0.6B基座模型的59.59，用的是4-shot，测的是基座模型而不是我们这个对话模型，也不能直接比。



### 我们的模型

最后看第六章的基座模型，表里叫`pretrain`。MMLU上，三种问法是24.0%、29.5%和30.0%，都在随机线附近，和第六章说的一样：它没读过多少知识，也还不会看选项、报字母。GSM8K没让它考，它连一段完整的话都写不太好。

在HellaSwag上却出乎意料。我们的模型acc_norm是39.6%，比随机猜高了14.6个点，是标准误差的六七倍，不是运气；SmolLM2-135M训了2万亿个词元，比我们多四千倍，也只高出4.4个点。原因不难想：HellaSwag考的是一段日常描述接下来最可能发生什么，这正是预训练每一步都在练的事；MMLU考的是知识，5亿个词元的网页还远远不够。这也说明，一个测试对多大的模型有用，要看它考的东西，模型在那个尺寸上学没学到。



## 分数为什么不能全信

即使设置都一样，分数也不能全信，还有四件事要想到：随机线和误差、数据污染、饱和、刷榜。

第一是随机线和误差。四选一的测试，随机猜就有25%，二选一有50%；先减掉随机线，再看模型多知道了多少。题目有限，分数本身就有误差：在 $n$ 道题上量出正确率 $p$ ，标准误差是

$$
\sqrt{\frac{p\,(1-p)}{n}}
$$

比如200道题、正确率50%时是3.5%，两个模型差两三个点，可能只是运气。

第二是数据污染。第二章讲过，测试的题目和答案如果混进了训练数据，模型就是在背答案。这些测试的题目都在网上公开了好几年，被网页、论文、讨论帖转载过无数次，训练数据越大，越难保证没有混进去。

第三是测试饱和。大模型在MMLU上已经接近90%，剩下的题里还有一些本身就有错，分数再往上，分不出谁更好。于是有了更难的新测试，过一两年，又被追上。

第四是刷榜。分数成了发布模型时最显眼的东西，就有人专门对着测试优化：挑对自己有利的设置，在和测试相似的数据上多训一些。经济学里有一句话，叫古德哈特定律：一个指标一旦成了目标，就不再是好的指标。跑分表上的数，是了解一个模型的起点，不是终点；真想知道它好不好用，还是要拿自己的问题去问它。



## 本章小结

这一章没有训练模型，而是把跑分表拆开来看。常见的测试大致分五类：知识（MMLU）、常识（HellaSwag、PIQA、ARC）、数学（GSM8K）、代码（HumanEval）和对话（MT-Bench、Chatbot Arena）。分数的算法主要有三种，外加一个变体：选择题比较每个选项的对数概率，和第六章的每字节比特数、第八章DPO的对数概率是同一个算法；长选项吃亏，所以有除以长度的acc_norm；生成题让模型写出来，再用规则找答案；开放的对话请人或者大模型当裁判，两两比较，和第八章的偏好数据是一个思路。

我们写了一个小打分器，在Mac上让SmolLM2-135M、Qwen3-0.6B和我们的模型各考三个测试。HellaSwag上，acc_norm比acc高4.6到8.2个点。MMLU上，Qwen3-0.6B加5道例题，从39.5%涨到51.0%，最低和最高的问法差了16个点。GSM8K上，同一份回答换一条找答案的规则，就从50%变成0%。看跑分表，先看小字：几shot、什么格式、用什么规则、用什么工具。

我们的模型在MMLU上贴着随机线，在HellaSwag上却有39.6%，只比训了四千倍数据的SmolLM2-135M低4.4个点：续写日常描述正是预训练练的事，知识却要多得多的数据。分数还有误差、数据污染、饱和和刷榜的问题，200道题的标准误差就有3.5%。

到这里，这本书就结束了。我们从一份网页数据出发，训了分词器，写了模型和训练循环，在一张T4上预训练出一个26.7M参数的模型，又教它对话、对齐偏好、做加法、跟老师学，用LoRA省着训，再看了模型变大以后的事，最后学会了怎么读别人的跑分表。这个模型在任何一张跑分表上都排不上号，但它的每一个参数是怎么来的，我们都清楚。
