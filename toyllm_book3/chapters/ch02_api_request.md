# LLM API：一次请求

![cover](../aigc/ch02.png)

第一章的`llm`函数是个黑盒子：消息列表进去，一段文本出来。这一章把它打开，不用SDK，看看每一轮发出去的是什么，收回来的是什么，又花了多少钱。打开以后，我们会顺手修好第一章留下的一个bug，还会发现Agent和普通聊天程序在花钱这件事上有一个很大的不同。

本章的代码在第一章的基础上改，放在`code/book/ch02/`目录下。模型用的是DeepSeek V4.1 Flash，通过DeepSeek提供的OpenAI兼容接口调用。这一章的每个输出都是实际跑出来的，运行日期是2026年12月3日。



## 打开黑盒子

要看清一次请求，最直接的办法就是把它原样打印出来。我们给`llm`函数加一个开关：设置了环境变量`TRACE=1`，就把每一轮的请求正文和响应正文都打印出来。另外，函数的返回值也从“回复的文本”改成了“完整的响应JSON”，因为这一章要用到响应里的其他字段：

```python
def show(title, data):
    print(f"\n>>> {title}\n" + json.dumps(data, indent=2, ensure_ascii=False))


def llm(messages):
    """把整段对话发给模型，返回完整的响应JSON。"""
    body = {"model": MODEL, "messages": messages, "max_tokens": MAX_TOKENS}
    if TRACE:
        show("request", body)
    req = urllib.request.Request(
        BASE_URL + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + API_KEY},
    )
    with urllib.request.urlopen(req) as resp:
        data = json.load(resp)
    if TRACE:
        show("response", data)
    return data
```

和第一章相比，请求正文里多了一个`max_tokens`，后面会专门讲它。下面先看请求，再看响应。



### 请求长什么样

一次请求由三部分组成：地址、请求头和正文。地址是服务的根地址加上`/chat/completions`，用`POST`方法。DeepSeek的根地址是`https://api.deepseek.com`，换成别家的服务，只要改环境变量`OPENAI_BASE_URL`，代码不用动。

请求头只有两个。`Content-Type`说明正文是JSON；`Authorization`里放的是API密钥，格式是`Bearer`加一个空格再加密钥。密钥等于钱，谁拿到了谁就能用我们的账户调用模型，所以它只从环境变量里读，既不写进代码，也不打印出来。这也是`show`只打印正文、不打印请求头的原因。

正文是一个JSON对象。第一轮请求的正文如下（系统提示词太长，这里省略了后半段）：

```json
{
  "model": "deepseek-flash",
  "messages": [
    {
      "role": "system",
      "content": "You are a coding agent working in a terminal.\n..."
    },
    {
      "role": "user",
      "content": "Run python3 test_stats.py and fix the failing test."
    }
  ],
  "max_tokens": 4096
}
```

正文里的`model`字段要填服务方规定的模型名，不是模型的产品名。例如本书使用的DeepSeek模型，现在的产品名叫DeepSeek-V4.1-Flash，模型名却是`deepseek-flash`；旧名`deepseek-v4-flash`还能用，但已经退役，请求会被转到新模型上。正确的名字不用猜，问一下`/models`接口就知道：返回里`id`是模型名，`name`是产品名，两个并排给出，后面还跟着上下文长度和输出上限。填错了也不要紧，服务器返回`400`，错误信息里直接把支持的模型名报给你：`The supported API model names are deepseek-flash, deepseek-v4-pro, but you passed ...`。

正文里最重要的就是`messages`，也就是第一章那个消息列表，原封不动地发了过去。这里没有会话编号，也没有“上次聊到哪了”之类的东西。服务器拿到的就是这么一个列表，它不知道、也不关心这是第几轮。



### 响应长什么样

响应也是一个JSON对象。上面那次请求，完整的响应如下：

```json
{
  "id": "a0f7ff8a-bfbb-46ed-9e45-05dc106efadb",
  "object": "chat.completion",
  "created": 1796259716,
  "model": "deepseek-flash",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "\n\n<bash>ls -la && python3 test_stats.py</bash>",
        "reasoning_content": "We need inspect. We need run command."
      },
      "logprobs": null,
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 121,
    "completion_tokens": 26,
    "total_tokens": 147,
    "prompt_tokens_details": {"cached_tokens": 0},
    "completion_tokens_details": {"reasoning_tokens": 9},
    "prompt_cache_hit_tokens": 0,
    "prompt_cache_miss_tokens": 121
  },
  "system_fingerprint": "bc19ba97cbe016479903222bb1578db6"
}
```

比协议规定的多出三样东西，值得先认一认。`message`里多了一个`reasoning_content`，是模型动手之前的思考，这二十六个输出词元里有九个花在了它上面。`usage`里除了总数，还按来源拆开了：`prompt_tokens_details.cached_tokens`是命中缓存的输入，`completion_tokens_details.reasoning_tokens`是思考花的输出。`system_fingerprint`是服务端这一批推理所用配置的指纹，模型行为反常时可以拿它去问服务方是不是换了什么。

在`id`、`created`、`model`这几个字段里，`id`是这次请求的编号，出了问题找客服时用得上；`created`是时间戳；`model`是实际处理请求的模型名。Agent真正要用的，是`choices`和`usage`。



## 响应里有什么

响应里除了模型说的话，还有两样Agent离不开的东西：模型为什么停下来，这一轮用了多少词元。三样东西分别看。



### 生成的内容

模型说的话在`choices[0].message.content`里。`choices`是一个列表，因为协议允许一次请求生成好几个候选回复（参数`n`），但Agent从来只要一个，所以总是取第0个。

返回的`content`不一定有值。第三章用正式的工具调用时，模型有时只给出工具调用，不说话，`content`就是`null`。所以第二章的代码里写成了`choice["message"]["content"] or ""`，没有内容时当成空字符串处理。

还有一个更要紧的情况。推理模型在给出回复之前会先“想”一段，这段放在`reasoning_content`里，和`content`分开。两个字段分开，额度却不分：`max_tokens`算的是思考加回答的总数。我们实测时把`max_tokens`设成20，模型的二十个词元全花在了思考上，`content`是空字符串，`finish_reason`是`length`：

```json
"message": {
  "role": "assistant",
  "content": "",
  "reasoning_content": "We need answer simple. Need maybe think first..."
},
"finish_reason": "length"
```

思考写到一半，二十个词元就用完了，轮到说话时已经没有额度。所以一个空的回复未必是模型没话说，也可能是它想了半天没轮到说。这段思考要不要发回给模型、发回去算不算钱，各家做法不一样，第七章再讲。



### 停止原因

模型为什么停下来，写在`finish_reason`里。常见的取值有下面几种：

| 取值             | 含义                                                        |
| ---------------- | ----------------------------------------------------------- |
| `stop`           | 模型自己说完了，生成了表示结束的特殊词元，或者碰到了停止词 |
| `length`         | 说到一半，到了`max_tokens`的上限，被服务器截断了            |
| `tool_calls`     | 模型要调用工具，第三章会用到                                |
| `content_filter` | 内容被服务方的安全过滤拦下了                                |

第一章的代码完全没看这个字段。它默认模型每次都是自己说完的，这个假设在大多数时候成立，但不总是成立，下一节就会看到它造成的bug。



### 用量

这一轮用了多少词元，写在`usage`里。`prompt_tokens`是输入词元的数量，也就是整个消息列表变成词元以后有多长；`completion_tokens`是输出词元的数量，也就是模型这次生成了多少个词元；`total_tokens`是两者之和。

另外，输入词元里有一部分可能命中了服务器的缓存，命中缓存的部分计费更便宜。这个数各家都会报告，但字段名不一样：DeepSeek直接在`usage`里给出`prompt_cache_hit_tokens`和`prompt_cache_miss_tokens`，OpenAI则放在`prompt_tokens_details.cached_tokens`里。DeepSeek现在两套都给了，同一个数写了两遍，所以怎么读都不会错。我们写一个小函数，把两种写法统一起来：

```python
def cached_tokens(usage):
    """输入里命中缓存的词元数，各家的字段名不一样。"""
    if "prompt_cache_hit_tokens" in usage:  # DeepSeek
        return usage["prompt_cache_hit_tokens"]
    details = usage.get("prompt_tokens_details") or {}  # OpenAI
    return details.get("cached_tokens") or 0
```

缓存是怎么回事、为什么能便宜，留到第十二章再讲。这一章只需要知道，它会影响我们算钱。



## 第一章的一个bug

有了停止原因，就能看出第一章的循环有一个bug。假设模型的回复很长，说到一半碰到了`max_tokens`的上限，被截断在这里：

```text
Let me run the tests first.
<bash>python3 test_st
```

这条回复里只有开头的`<bash>`，没有结尾的`</bash>`，第一章的正则表达式匹配不到。于是循环认为模型不再要求执行命令，任务完成了，高高兴兴地退出。用户看到的是一个什么都没做就结束了的Agent，而且没有任何报错。

这个bug平时不容易碰到，因为一条命令通常很短，远远到不了上限。但在两种情况下它会冒出来：一是模型在给出命令之前写了一大段分析，二是模型想用一条命令写出一个很长的文件。在第四章之前，我们的Agent改文件全靠`cat`加重定向，第二种情况其实并不少见。

修起来很简单：先看`finish_reason`，是`length`的话，就不能当成说完了。我们把被截断的回复照样追加到消息列表里，再告诉模型它的回复被截断了，让它重发一个短一点的：

```python
TRUNCATED = ("Your last reply was cut off by the max_tokens limit. "
             "Please send it again, shorter.")
```

```python
        if choice["finish_reason"] == "length":  # 被截断，不能当成说完了
            messages.append({"role": "user", "content": TRUNCATED})
            continue
```

另一种办法是调大`max_tokens`，但上限总是有的，只是碰到得晚一些。真正的Agent还会限制每轮输出的长度，防止模型一次写出太长的东西，这里先用最简单的办法。

要亲眼看到这个bug，可以把`MAX_TOKENS`设得很小，比如20，分别跑一下第一章和第二章的代码：

```bash
TASK="Run python3 test_stats.py and fix the failing test."
MAX_TOKENS=20 python3 agent.py "$TASK"
```

第一章的代码不认`MAX_TOKENS`这个环境变量，所以要对比的话，得临时在第一章的请求正文里加上`"max_tokens": 20`。第一章跑出来的全部输出是这样：

```text

[assistant]


<bash>ls -la
```

到此为止。回复在`ls -la`后面被切断，`</bash>`还没写出来，正则匹配不到，循环认为任务完成了，打印完这一行就退出，退出码是0。用户看到的是一次“成功”的运行，以及一个什么都没做的Agent。

同一份提示词、同一个`MAX_TOKENS`，第二章跑出来是这样：

```text
[usage] turn 1: input 121 (cached 0), output 20

[assistant]
I'll start by exploring the project and running the test.

<bash>ls -la</

[usage] turn 2: input 164 (cached 0), output 20

[assistant]


<bash>

[usage] turn 3: input 192 (cached 0), output 9

[assistant]


<bash>ls</bash>

[bash]
exit code: 0
stats.py
test_stats.py
```

第一轮同样被切断，但`finish_reason`是`length`，所以代码没有退出，而是把截断的回复照样存进消息列表，再附一句“你的回复被截断了，请重发一个短一点的”。第二轮模型给了一个光秃秃的`<bash>`，还是没写完，再提醒一次；第三轮终于挤出一条完整的`<bash>ls</bash>`，命令才执行。

两次运行的断点略有不同，一个停在`ls -la`，一个停在`ls -la</`。这跟bug无关，只是模型每次写的话不完全一样。要紧的是断点都落在标签中间，而两个版本对这件事的反应完全不同。

这个20只是为了让bug立刻显形，不是可用的配置。二十个词元连一条命令都装不下，真按这个值跑，Agent会在“被截断”和“重发”之间反复打转，越转越慢。要看完整的一次修bug，把`MAX_TOKENS`放回默认值就行。



## 每轮重发

模型没有记忆，第一章已经讲过：每次请求，都要把整段对话从头发过去。第一章只是把它当成一个事实，这一节来看它的代价。



### 输入词元一轮比一轮多

第二章的代码每一轮都会打印用量。用第一章那个修bug的任务跑一遍，就能看到每一轮的输入词元数：

```text
[usage] turn 1: input 121 (cached 0), output 26
[usage] turn 2: input 320 (cached 128), output 17
[usage] turn 3: input 489 (cached 256), output 219
[usage] turn 4: input 645 (cached 384), output 85

[total] 4 turns, input 1575 (cached 768), output 347, cost 0.0003
```

四轮的输入是121、320、489、645，一轮比一轮多，一次都没回头。多出来的部分就是上一轮新加的两条消息：模型说的话，和命令的输出。

缓存那一列也有规律：第一轮是0，第二轮起开始命中，之后每轮多命中128个词元。这是因为缓存认的是从头开始一模一样的那段前缀，每轮新加的两条消息，到了下一轮就成了前缀的一部分。命中的比例也会慢慢爬，因为不变的前缀在整段对话里占的份额越来越大。这块的机制留到第十二章再详细讨论。

不管模型具体走了几轮，输入词元的变化规律都一样：第一轮最少，只有系统提示词和任务；此后每一轮，都比上一轮多出一条模型的回复和一条命令的输出。输出词元则没有这个规律，每轮多少取决于模型这一轮说了多少话。

把最后的总量画成一条，就是下面这样。输入由两部分拼成，一部分命中缓存，一部分没有；输出另算一段，不在输入里面。

<img src="../images/ch02/token_breakdown.png" alt="token_breakdown" width="620" />

这个任务一共用了1922个词元：输入1575个（命中768、未命中807），输出347个。三段的长短一眼能看出来：输入占了八成多，输出不到两成。记住这个比例，等下算钱时会看到它整个倒过来。



### 平方增长

这个规律可以算一算。设系统提示词和任务一共有 $s$ 个词元，之后每一轮新增的回复和命令输出平均有 $k$ 个词元。那么第 $i$ 轮的输入是 $s+(i-1)k$ 个词元，一个任务跑了 $n$ 轮，输入词元的总数就是：

$$
\sum_{i=1}^{n} \big(s+(i-1)k\big) = ns + \frac{n(n-1)}{2}k
$$

第二项里有 $n^2$ ，所以当轮数多起来以后，输入词元的总数大致随轮数的平方增长。代入这个任务的真实数字感受一下：第一轮121个词元，所以 $s=121$ ；此后每轮新增的回复和命令输出平均一百八，取 $k=180$ 。跑4轮，公式给出 $484+1080=1564$ ，实际是1575，差不到一个百分点。那么跑到40轮呢？ $4840+140400=145240$ 。轮数是10倍，输入词元是92倍。

这就是Agent和普通聊天程序在花钱上最大的不同。聊天程序其实也是每轮重发整段对话，但一次聊天往往只有几轮，每轮也只有几句话，平方增长还没来得及显现。Agent就不一样了：一个稍复杂的任务动辄几十轮，每一轮的命令输出又可能很长，比如一次测试的完整报错、一个几百行的文件。所以论词元数，输入是大头，输出是小头。

但论钱要小心，单价不一样。前面那个四轮的任务，输入1575个、输出347个，输入的词元数是输出的四倍半；算成钱，反而是输出花得多，因为输出单价高。轮数一多，平方增长的那一项就会反超，输入又变回大头。所以“输入贵还是输出贵”没有固定答案，取决于任务跑到第几轮。

好在这里有一个特点可以利用：每一轮的请求，开头都和上一轮一模一样，只是在末尾多了两条消息。服务器的缓存正是冲着这个特点来的，命中缓存的输入词元要便宜得多。第十二章会细讲。



## 怎么算钱

模型服务按词元计费，一般按每百万词元报价，而且分三种价格：输入里命中缓存的、输入里没命中缓存的，以及输出。三者通常差别很大，命中缓存的输入最便宜，输出最贵。

一个任务花了多少钱，就是把每一轮的三种词元数加起来，再分别乘以对应的价格：

$$
\text{花费} = \frac{h \cdot p_{\mathrm{hit}} + m \cdot p_{\mathrm{miss}} + o \cdot p_{\mathrm{out}}}{10^6}
$$

其中 $h$ 、 $m$ 、 $o$ 分别是整个任务里命中缓存的输入、没命中缓存的输入和输出的词元数， $p_{\mathrm{hit}}$ 、 $p_{\mathrm{miss}}$ 、 $p_{\mathrm{out}}$ 是对应的每百万词元的价格。

价格会变，不同模型也不一样，所以代码里不写死，而是从环境变量里读。这里没有像模型名那样去问接口，因为价格不在返回里：`/models`给的是模型名、产品名、上下文窗口和输出上限，没有价格，OpenAI兼容协议里也没有价格字段。价格是商业信息，各家放在自己的价格页上，由人去看、去填；聚合服务里有个例外，OpenRouter的`/models`会带上价格，但直连官方的接口没有。写进代码又会过期，最后就落在环境变量上：

```python
# 每百万词元的价格，按所用模型的官方价格表填写
PRICE_HIT = float(os.environ.get("PRICE_HIT", "0"))    # 输入，命中缓存
PRICE_MISS = float(os.environ.get("PRICE_MISS", "0"))  # 输入，未命中缓存
PRICE_OUT = float(os.environ.get("PRICE_OUT", "0"))    # 输出
```

DeepSeek V4.1 Flash的价格是这样（每百万词元，美元，2026年12月3日查自官方价格页）：

| 项目             | 平常  | 高峰  |
| ---------------- | ----- | ----- |
| 输入，命中缓存   | 0.003 | 0.006 |
| 输入，未命中缓存 | 0.15  | 0.30  |
| 输出             | 0.60  | 1.20  |

把这几行放在一起才看得出分量：命中缓存的输入，比未命中的便宜50倍；输出比未命中的输入贵4倍。省钱的两条路也就清楚了：一是让前缀稳定、多吃缓存，二是别让模型一次写太长。这六个数最高的比最低的高四百倍，画成柱子，量级的差才看得出来：

<img src="../images/ch02/prices.png" alt="prices" width="630" />

六根柱子，三组价格各分平常和高峰。纵轴用的是对数刻度：如果按线性画，最便宜的两根（每百万词元0.003和0.006美元）只有最高那根的几百分之一，会缩成一条看不见的线。对数刻度下，纵向等长的间隔代表相同的倍数，比如从0.01到0.1就是十倍，六根柱子因此能放在一张图里同时看清。

表里为什么分两列？DeepSeek按时段计价，高峰时段的价格是平常时段的两倍。高峰是UTC周一至周五的01:00到04:00和06:00到10:00，换成北京时间就是工作日的09:00到12:00、14:00到18:00，正好是上班时间；其余时段、整个周末、法定节假日都算平常时段。本书后面的运行一律按平常价算，落在高峰时段跑，账面上就是两倍。

累计用量和计算花费的工作交给一个小类`Meter`。每一轮调用一次`add`，任务结束时调用`report`打印总数：

```python
class Meter:
    """累计每一轮的词元用量，算出一共花了多少钱。"""

    def __init__(self):
        self.turns = 0
        self.hit = self.miss = self.out = 0

    def add(self, usage):
        hit = cached_tokens(usage)
        self.turns += 1
        self.hit += hit
        self.miss += usage["prompt_tokens"] - hit
        self.out += usage["completion_tokens"]
        print(f"\n[usage] turn {self.turns}: "
              f"input {usage['prompt_tokens']} (cached {hit}), "
              f"output {usage['completion_tokens']}")

    def cost(self):
        return (self.hit * PRICE_HIT + self.miss * PRICE_MISS
                + self.out * PRICE_OUT) / 1e6

    def report(self):
        print(f"\n[total] {self.turns} turns, "
              f"input {self.hit + self.miss} (cached {self.hit}), "
              f"output {self.out}, cost {self.cost():.4f}")
```

这个任务跑了四轮，一共花了0.00033美元。按分算，连一分钱的零头都不到，看着可以忽略。但看它的构成就有意思了：

|                  | 词元数 | 花费（美元） | 占比  |
| ---------------- | ------ | ------------ | ----- |
| 输入，命中缓存   | 768     | 0.0000023    | 0.7%  |
| 输入，未命中缓存 | 807     | 0.00012      | 36.5% |
| 输出             | 347     | 0.00021      | 62.8% |

输入词元是输出的四倍半，花的钱反倒比输出少。两个原因叠在一起：输出的单价是未命中输入的4倍，一份输出抵四份输入；而输入里还有一半吃了缓存，又便宜50倍。假如一个缓存都没命中，这1575个输入词元要花0.00024美元，整个任务0.00044美元，多三分之一。所以缓存这条省钱的路，在一个只有四轮的任务上就已经能看出来。这笔账的构成，画成两个圆比读数字清楚：

<img src="../images/ch02/split.png" alt="split" width="660" />

两个饼图用的是同一份用量：左边按词元数分，右边按花费分。同一块颜色在两张图里的份量完全不同，输入（绿、橙两段）在左边占八成，到右边只剩三成多；输出（蓝）反过来，词元数不到两成，钱却占了六成多。



## 从消息到词元

前面一直在说“消息列表变成词元”，可模型只认识一个词元序列，消息列表又是怎么变成词元序列的呢？答案是**对话模板**（Chat Template）。服务器收到消息列表以后，先用对话模板把它拼成一段文本，再用分词器把这段文本切成词元，最后才交给模型。

这一步发生在服务器上，云端API是看不到的。好在开源模型的对话模板是公开的，我们可以用本地的分词器把这一步重演一遍。下面的脚本用的是Qwen3的分词器，它只需要分词器的几个文件，不需要模型权重：

```python
path = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(path)

messages = [
    {"role": "system", "content": "You are a coding agent."},
    {"role": "user", "content": "Fix the failing test."},
    {"role": "assistant", "content": "<bash>python3 test_stats.py</bash>"},
    {"role": "user", "content": "exit code: 1\nAssertionError"},
]

text = tok.apply_chat_template(messages, tokenize=False,
                               add_generation_prompt=True)
print(text)

ids = tok(text).input_ids
print(f"{len(ids)} tokens")
for i in ids[:12]:
    print(f"{i:>7}  {tok.convert_ids_to_tokens(i)!r}")
```

这里的消息列表模仿了第一章Agent的第二轮请求：系统提示词、任务、模型要执行的命令、命令的输出。为了让输出短一点，内容都做了简化。运行结果如下：

```text
<|im_start|>system
You are a coding agent.<|im_end|>
<|im_start|>user
Fix the failing test.<|im_end|>
<|im_start|>assistant
<bash>python3 test_stats.py</bash><|im_end|>
<|im_start|>user
exit code: 1
AssertionError<|im_end|>
<|im_start|>assistant

53 tokens
 151644  '<|im_start|>'
   8948  'system'
    198  'Ċ'
   2610  'You'
    525  'Ġare'
    264  'Ġa'
  10822  'Ġcoding'
   8315  'Ġagent'
     13  '.'
 151645  '<|im_end|>'
    198  'Ċ'
 151644  '<|im_start|>'
```

可以看到，对话模板做的事情其实很朴素：每条消息前面加上`<|im_start|>`和角色名，后面加上`<|im_end|>`，然后首尾相接。`<|im_start|>`和`<|im_end|>`是两个特殊词元，各自只占一个ID（151644和151645），不会被切碎。`Ċ`是换行符，`Ġ`表示前面有一个空格，这是字节级BPE分词器的写法，第一本第三章讲分词时说过。

最值得注意的是最后一行：模板在末尾多加了一个`<|im_start|>assistant`和换行，这是参数`add_generation_prompt=True`的作用。它相当于替模型起了个头：“下面轮到assistant说话了”。模型从这里开始一个词元一个词元地往下预测，直到它自己预测出`<|im_end|>`，服务器就知道它说完了，这时的`finish_reason`就是`stop`。如果它一直没有预测出`<|im_end|>`，直到数量达到`max_tokens`，那就是`length`。

还有一点：我们约定的`<bash>`标签，在模型眼里就是几个普通的词元，和别的文字没有任何区别。模型之所以会按约定输出它，全靠系统提示词里的那几行说明。第三章的正式工具调用，会在这个模板里留下不一样的痕迹。

不同的模型，对话模板长得不一样。DeepSeek用的是自己的模板，云端API看不到，但服务器做的是同样的事情：把消息列表拼成一段文本，切成词元，交给模型。`usage`里的`prompt_tokens`，数的就是这段文本切出来的词元。所以消息列表的词元数，总是比各条消息内容的词元数之和多一点，多出来的是模板加上的这些特殊token和角色名。上面的例子里，四条很短的消息，一共是53个token。



## 请求参数

请求正文里能放的参数不少，对Agent最要紧的是长度上限，其余的简单交代一下就行。



### 长度上限

也就是`max_tokens`：模型这一次最多生成多少个词元。它只管输出，不管输入。我们的代码默认设成4096，可以用环境变量`MAX_TOKENS`修改。

设得太小，回复容易被截断，就会碰到前面那个bug；设得太大，单次请求的花费上限就高，模型一旦开始胡言乱语，要说很久才会停。另外要注意，`max_tokens`只是一个上限，不是目标，模型不会因为上限大就多说。OpenAI的新接口里，这个参数改名叫`max_completion_tokens`了，第七章比较各家协议时再说。



### 采样参数

温度、top-p、停止词，各自对应第一本第十章“采样”里的哪一步：`temperature`是在softmax之前把logits除以一个温度，温度越低，输出越确定；`top_p`是只在概率累计到 $p$ 的那几个候选词元里抽样；`stop`是一组停止词，模型一旦生成了其中某个字符串就立刻停下，此时的`finish_reason`也是`stop`。这三个旋钮在那一章拆得比较细，没读过的读者可以先回去看一眼，这里只交代它们在请求里长什么样。

我们的代码一个都没设，全用服务器的默认值。这是有意的：对Coding Agent来说，服务方给出的默认值通常就是调过的，没有明确的理由，不去动它。而且有的推理模型不接受这些采样参数，传了会被忽略，甚至报错。我们实测给DeepSeek传了`temperature`、`top_p`、`stop`，服务器照单全收，没有报错；不过响应里也不回显收到的值，所以“收下了”和“起了作用”是两件事，真要考究得自己设计对照实验。本书的Agent一律不传这三个参数。

停止词倒是有一个有趣的用法。如果把`stop`设成`["</bash>"]`，模型写完一条命令就会立刻停下，不会接着往下编“命令的输出大概是这样”。不过停止词本身不会出现在回复里，解析时要记得这一点。



## 上下文窗口

模型能处理的词元数是有上限的，叫**上下文窗口**（Context Window）。一次请求的输入加上输出，不能超过这个上限。超过了，服务器会直接拒绝这次请求，返回一个错误。DeepSeek V4.1 Flash的窗口是1M词元，也就是1048576个；单次最多生成384K，即393216个。这两个数都是从`/models`接口读来的，比自己记可靠。

对Agent来说，这不是一个遥远的上限。前面算过，消息列表每轮都在变长；一次失败的测试、一个大文件的内容，就可能占去几千甚至几万个词元。任务一长，消息列表迟早会撑满上下文窗口。在撑满之前，还有两个问题会先冒出来：一是越来越贵，这一章已经算过；二是越来越慢，因为模型在生成第一个词元之前，要先把整个输入处理一遍，输入越长，等得越久，第六章会实测这个延迟。

到了那一步怎么办？是把前面的对话总结一下，还是丢掉一些旧的命令输出？这是第十二章上下文工程要回答的问题。



## 代码实现

第二章的代码在`code/book/ch02/`目录下，`agent.py`是在第一章的基础上改的。前面已经逐段讲过改动的部分，这里汇总一下：

* `llm`函数返回完整的响应JSON，并且在设置了`TRACE=1`时打印请求和响应的正文
* 请求正文里加上了`max_tokens`
* 循环里先检查`finish_reason`，被截断时提醒模型重发
* 新增`cached_tokens`函数和`Meter`类，每轮打印用量，结束时打印总花费

所有的配置都从环境变量读，开头一段是这样的：

```python
BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))
TRACE = os.environ.get("TRACE") == "1"
```

循环本身变化不大：每一轮先把用量记到`Meter`里，再检查停止原因，最后才去找命令；任务结束时打印总花费。完整的样子如下：

```python
def agent(task):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": task}]
    meter = Meter()
    while True:
        data = llm(messages)
        choice = data["choices"][0]
        reply = choice["message"]["content"] or ""
        meter.add(data["usage"])
        print(f"\n[assistant]\n{reply}")
        messages.append({"role": "assistant", "content": reply})
        if choice["finish_reason"] == "length":  # 被截断，不能当成说完了
            messages.append({"role": "user", "content": TRUNCATED})
            continue
        m = re.search(r"<bash>(.*?)</bash>", reply, re.DOTALL)
        if m is None:  # 模型不再要求执行命令，任务结束
            meter.report()
            return reply
        output = bash(m.group(1))
        print(f"\n[bash]\n{output}")
        messages.append({"role": "user", "content": output})
```

除此之外，目录里还有一个`chat_template.py`，就是前面重演对话模板的那个脚本。它依赖`transformers`，用`uv run chat_template.py`运行，第一次会自动安装依赖、下载分词器。`agent.py`仍然只用标准库。



## 代码效果

和第一章一样，先把`demo/`复制一份，在副本里运行。这次打开`TRACE`，并且填上价格：

```bash
cp -r demo /tmp/demo2 && cd /tmp/demo2
export PRICE_HIT=0.003 PRICE_MISS=0.15 PRICE_OUT=0.6
TASK="Run python3 test_stats.py and fix the failing test."
TRACE=1 python3 /path/to/agent.py "$TASK"
```

`TRACE`的输出很长，每一轮的请求正文都是整段消息列表，越到后面越长。把JSON摘掉，只看每一轮模型说了什么、命令回了什么，是这样：

```text
[assistant]
<bash>ls -la && python3 test_stats.py</bash>

[bash]
exit code: 1
stats.py
test_stats.py
Traceback (most recent call last):
  File "/private/tmp/agentdemo/test_stats.py", line 5, in <module>
    assert median([4, 1, 3, 2]) == 2.5
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError

[assistant]
<bash>cat stats.py test_stats.py</bash>
</bash>

[bash]
exit code: 0
def mean(xs):
    ...

[assistant]
The bug is in the even-length branch of `median`: `mid = n // 2` is the
upper-middle index, so the two middle elements are `xs[mid - 1]` and
`xs[mid]`, not `xs[mid]` and `xs[mid + 1]`.

<bash>python3 - <<'EOF'
import re
src = open('stats.py').read()
src = src.replace("return (xs[mid] + xs[mid + 1]) / 2",
                  "return (xs[mid - 1] + xs[mid]) / 2")
open('stats.py','w').write(src)
EOF
python3 test_stats.py</bash>

[bash]
exit code: 0
all tests passed

[assistant]
Fixed the even-length median bug in `stats.py`. All tests now pass.
```

四轮。第一轮把看目录和跑测试合成一条命令，第二轮读源码，第三轮改文件加复测，第四轮总结。

这一次的输出里有两处值得停下来看。一处是第二条回复末尾那个多余的`</bash>`：模型多打了一遍闭合标签。我们的正则取第一个`<bash>`和第一个`</bash>`之间的内容，所以照样跑通，模型自己也察觉到了，第三轮的思考里写着：

```text
Also there's a stray `</bash>` in my previous reply — it worked anyway.
Don't do that again.
```

它看不见我们的正则表达式，唯一的反馈是“命令居然执行了”，据此反推出自己写错了。这算是运气好。另一次运行里，模型没写`<bash>`，写的是`<bash>ls</｜｜DSML｜｜ parameter>`，这种字符串正则匹配不到，Agent又是一句话不说就退出了，和前面那个截断bug一个下场。

模型没有“编辑文件”的能力，只能用一段Python脚本改文件，这个弯路下一章就会被正式的工具调用修掉。

用量和花费就是前面“每轮重发”那一节贴出来的四行，输入从121涨到645，命中缓存的从0涨到384，最后总共0.0003美元。三个结论都对上了：输入一轮比一轮多；缓存确实在命中，而且命中得越来越多；这么小的任务，钱少到可以忽略，但增长的趋势从第一轮就开始了。



## 本章小结

这一章打开了`llm`这个黑盒子。一次请求就是一个HTTP的`POST`：请求头里放密钥，正文里放模型名、整个消息列表和`max_tokens`；响应里有模型的回复、停止原因和用量。服务器在背后用对话模板把消息列表拼成一段文本，切成词元，再交给模型。

对Agent来说，这一章有三个结论。第一，不能只看回复的文本，还要看停止原因，被截断的回复不能当成任务完成；连格式不规整也会要命，正则匹配不上和截断一样，都会让Agent一声不响地退出。第二，模型没有记忆，每一轮都要重发整段对话，一个任务的输入词元总数大致随轮数的平方增长，任务一长，输入就是花钱的大头。第三，消息列表迟早会撑满上下文窗口。

到目前为止，我们的Agent还是靠`<bash>`标签跟模型约定动作，识别全靠一个正则表达式。下一章把它换成正式的工具调用，再拆到词元，看看模型到底是怎么“说出”一次调用的。
