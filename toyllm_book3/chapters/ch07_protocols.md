# 各家的协议与适配层（API Protocols）

![cover](../aigc/ch07.png)

第六章最后留了一句：换一家，`system`放哪儿、工具调用长什么样、结束原因叫什么，全都不一样。这不是修辞。前六章写的每一行解析代码都绑在一种形状上：`choices[0].delta.content`、`finish_reason`、`messages`数组的第一条是`system`。换一家，这些名字一个都不作数，代码得从头改。

这一章把三套主流协议摆在一起，逐项看清它们差在哪，然后写一层很薄的适配（Adapter），让循环不再关心底下是谁。第一部分到这里收尾：从下一章开始，进终端界面。

## 同一句话，三种说法

三套协议分别是这样来的。Chat Completions 是 OpenAI 2023 年随`gpt-3.5-turbo`给的接口，地址是`/v1/chat/completions`，消息列表进，一个`choices`数组出。它活得最久，也最像事实标准：几乎所有的本地推理服务（Ollama、llama.cpp、vLLM、LM Studio）都提供一份“OpenAI 兼容”的接口，几乎所有的模型聚合服务也都照着它做。Responses 是 OpenAI 2025 年的重做，地址是`/v1/responses`，它不再把一次请求看成一串消息，而是看成一个“响应对象”：服务端可以替你保存，事件有了语义化的名字，思考（reasoning）成了一等公民而不是藏在某个非标准字段里。Messages 是 Anthropic 给 Claude 设计的，`/v1/messages`，最大的外形差别是`system`不在消息列表里，而是和`model`、`max_tokens`一样，是一个顶层参数。

三套都还在用，而且都有人写客户端，所以“选一套”这件事绕不过去。这一章的运气不错：我们一直在用的那个端点同时提供三种协议。同一个模型、同一把密钥、同一台服务器，把`/chat/completions`换成`/anthropic/v1/messages`或者`/responses`，模型不变。这让实验能干净一点：**变的只有协议**。多数时候人们比的是“两家的模型”，比出来的其实是模型差；三套协议压到同一个模型上，才看得见协议本身的成本。

要先说明这个端点的性质。它是兼容层，不是原生实现：Anthropic 那边的`x-api-key`和`anthropic-version`它会认，`stop_reason`它照着叫，但它毕竟是在一套自己的服务前面披了三张皮。原生实现里有些规矩它不一定守，后面会看到一处（思考的签名）。所以这一章的写法是：形状以实测为准，行为上的差别只在我们真测到的地方下结论，文档说了而我们没测到的，会明写“文档”。

## 逐项对比

**system 放哪。** Chat Completions 把它当成一条普通消息，塞在`messages`数组的第一位，角色是`system`；有的新版本还认`developer`。Messages 把它提到顶层，是一个和`messages`并列的字段，值可以是字符串，也可以是一组带缓存标记的文本块。Responses 用的是另一个名字：`instructions`，也是顶层。

这个差别看着小，后果不小。Chat 的写法意味着`system`和用户消息共享同一个数组，位置、顺序、能不能有多条，都得自己守规矩；Messages 的写法把“系统”和“对话”分成两栏，压缩、裁剪、缓存的时候可以分开处理，代价是客户端要记得每次把它带上。Responses 的`instructions`和`previous_response_id`配合时更容易出错：续接一个旧的响应，新的`instructions`会顶掉旧的，还是追加，取决于服务端怎么合并。

**内容是字符串还是块。** Chat 的`content`大多时候是一个字符串；要发图片或者多个文本段，才可以升级成数组，数组元素是`{"type":"text","text":...}`这种带类型的块。Messages 反过来，`content`天生是块数组，只有纯文本这一种情况允许写成字符串当捷径。块有好几种：`text`、`image`、`tool_use`、`tool_result`、`thinking`。Responses 做得更彻底，`input`是一整串条目（item），用户消息、助手消息、推理、工具调用、工具结果都是条目，各占一个位置。

下面是一次真实的响应，2026-12-08，同一个问题发给 Messages，只截了开头和结尾：

```json
{
  "type": "message",
  "role": "assistant",
  "content": [
    {"type": "thinking", "thinking": "The user asks in Chinese: ...", "signature": "34d79453-08f2-4cb6-85b2-a4967b666111"},
    {"type": "text", "text": "上下文窗口是指大语言模型在一次请求中能够同时“看到”的文本总量上限……"}
  ],
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 44, "output_tokens": 103, "cache_read_input_tokens": 0,
            "output_tokens_details": {"thinking_tokens": 31}}
}
```

同一句话在 Chat 里是这样的：`choices`里一个对象，`message`下面的正文和思考各是一个字符串字段，思考用的名字叫`reasoning_content`，这个词在 OpenAI 的公开文档里没有。两段是两次独立的请求，思考的长度本来就不一样（130 对 31），要看的只是字段的位置。

```json
{
  "choices": [{
    "index": 0,
    "message": {"role": "assistant", "content": "上下文窗口是模型在一次请求中……",
                "reasoning_content": "The user asks in Chinese: ..."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 44, "completion_tokens": 200,
            "completion_tokens_details": {"reasoning_tokens": 130}}
}
```

**工具怎么表示。** 三家的工具定义都写 JSON Schema，但包法不同。Chat 是`{"type":"function","function":{"name","description","parameters"}}`，多包了一层`function`；Messages 只要`{"name","description","input_schema"}`，`parameters`改名叫`input_schema`；Responses 是`{"type":"function","name","description","parameters"}`，把`function`那层壳拆掉了，字段和参数平铺。

调用回来的时候，差别在“参数是什么类型”。Chat 给的是`tool_calls`数组，每一项里的`function.arguments`是一段 JSON 字符串，客户端得自己`json.loads`；Messages 给的是`content`里一个`tool_use`块，`input`已经是解析好的对象，但流式传输时它还是被切成字符串片段，拼完才成对象；Responses 更绕，调用是`output`数组里一条独立的`function_call`条目，`arguments`又是字符串，而且条目上多一个`call_id`，和条目自己的`id`不是一回事。

```text
chat       "tool_calls": [{"index":0, "id":"call_00_VpwGf...", "type":"function",
                          "function":{"name":"bash", "arguments":"{\"command\": \"ls -la\"}"}}]

messages   {"type":"tool_use", "id":"call_00_Vlf0yE...", "name":"bash",
            "input":{"command": "ls -la"}}

responses  {"type":"function_call", "id":"2610a282-2a3f-...", "call_id":"call_00_EzHkW...",
            "name":"bash", "arguments":"{\"command\": \"ls -la\"}"}
```

**结果怎么回去。** 这一处是三家里最容易写错的地方。Chat 给工具结果单独一种角色：`{"role":"tool","tool_call_id":"...","content":"输出"}`，调了几个工具就有几条这样的消息，排在助手消息后面。Messages 没有`tool`这个角色，结果必须塞进一条用户消息里，内容是`{"type":"tool_result","tool_use_id":"...","content":"输出"}`块；更要紧的是 Messages 要求角色交替，所以一轮里三个工具的结果必须合并成**一条**用户消息，装三个块。分开写三条，第二轮请求直接 400。

另一套写法是 Responses：结果是一个独立条目，`{"type":"function_call_output","call_id":"...","output":"输出"}`，按`call_id`对回调用。这里有个坑，后面讲有状态时会展开：只发结果、不把上一轮的条目一起发回，服务端找不到那个`call_id`，回 400，说`No tool call found for tool output`。

**流里的事件长什么样。** 三套都用 SSE（Server-Sent Events），都用`data: `行，差别在“事件有没有名字”。同一个问题，2026-12-08 各跑一次，数出来是这样：

```text
chat       共 320 个事件，2 种：chunk 319, [DONE] 1
messages   共 289 个事件，7 种：message_start 1, content_block_start 2, ping 1,
                               content_block_delta 281, content_block_stop 2,
                               message_delta 1, message_stop 1
responses  共 274 个事件，11 种：response.created 1, response.in_progress 1,
                               response.output_item.added 2, response.content_part.added 2,
                               response.reasoning_text.delta 183, ... , response.completed 1
```

<img src="../images/ch07/events.png" alt="events" width="630" />

三条横条是三次独立运行，回答长度略有不同，所以总数不能直接比大小；能比的是种类。Chat 只有一种事件，客户端靠“哪个字段在不在”判断这一段是正文、是思考还是工具参数，写错一个判断就静默丢内容。Messages 给每种事件起了名字，正文、思考、工具参数各有各的`delta`，客户端可以按名字分支，代价是要处理的类型变多了。Responses 走得最远：除了正文和思考分开，还把“块开始”“块结束”“响应完成”都变成事件，连失败都有专门的`response.failed`。

**结束原因。** Chat 叫`finish_reason`，取值`stop`、`tool_calls`、`length`；Messages 叫`stop_reason`，取值`end_turn`、`tool_use`、`max_tokens`；Responses 不说“原因”，说“状态”：`status`是`completed`、`incomplete`、`failed`，有没有工具调用得去`output`里看有没有`function_call`条目。三套语义能对齐，名字一个都不重合，适配层里必须有一张映射表，漏一个值就会把“被截断”当成“说完了”。

**用量。** 这里藏着这一章最有意思的一处实测。同一套工具定义、同一个问题，三家报出来的输入词元看起来差一大截：

| 协议             | 报出来的输入     | 其中命中缓存 | 报的数字含不含缓存 |
| ---------------- | ---------------- | ------------ | ------------------ |
| Chat Completions | 291              | 128          | 含                 |
| Messages         | 163              | 128          | 不含               |
| Responses        | 291              | 128          | 含                 |

光看这一张表，会以为 Messages 的输入真的少了一半。把工具描述从两行扩到四十行，同一件事再量一遍，三家的数字一起变，差的还是那一个口径：

| 协议             | 报出来的输入     | 其中命中缓存 | 加起来 |
| ---------------- | ---------------- | ------------ | ------ |
| Chat Completions | 652              | 512          | 652    |
| Messages         | 140              | 512          | 652    |
| Responses        | 652              | 512          | 652    |

原来三家一模一样，都是 652。差的那一百多是口径：Messages 的`input_tokens`只算没命中缓存的那部分，命中缓存的另外单列在`cache_read_input_tokens`里；另外两家把缓存算进总数，再单列一个“其中多少命中”。所以适配层要是直接把`input_tokens`当输入总量，Messages 的花费会凭空便宜一半多。这个错不会报错，只会让账对不上。

<img src="../images/ch07/shapes.png" alt="shapes" width="822" />

上图是同一轮对话（一条`system`、一次提问、一次工具调用、一次结果）在三套协议里的形状。框的上下顺序就是数组里的顺序。三列看着差别很大，其实说的是一件事，只是切法不同：Chat 把一切压进“角色 + 内容”的消息列表，Messages 把内容拆成带类型的块，Responses 把消息、思考、调用都升格成条目。

## 有状态还是无状态

三套协议的默认姿势都是无状态：客户端每次把整段对话发过去，服务端算完就忘。这也是第二章讲过的那件事，每轮重发，输入一轮比一轮长，一个任务的总输入大致随轮数平方增长。Responses 多给了一条路：请求里带`store: true`，服务端把这次响应存下来，下一次带`previous_response_id`，只发新增的内容就行。

这条路能省多少，取决于任务多长。一个二十轮的任务，无状态意味着第二十次要为前十九次的全部内容付输入费；有状态只要付一次。代价是服务端得存，存多久、存在哪、谁能删，都是要回答的问题，涉及数据合规的场合基本直接被否掉。

我们的端点对这两件事的态度是实测出来的，很有意思。请求写`store: true`，回来的响应里`store`是`false`：

```text
A. store=True 先来一轮
200 id= 243b5f02-3413-401b-bde7-423b92dcf4d3 store= False
```

服务端直接不认这个字段。`previous_response_id`它倒是收，200 也回，但内容上什么都没接上。问它“我刚才让你记住的数字是多少”，它答的是没有看到之前的数字。这说明状态下压根没存，收下这个 ID 只是为了不让客户端报错。

到工具往返时，这件事就露出来了。第一轮拿到一个`function_call`，第二轮只把结果和`previous_response_id`发过去，服务端回 400：

```text
{"error": {"message": "No tool call found for tool output with call_id
 call_00_QAIdJvEKNJRX4t1QArTW9032. (request_id: 490271d7-...)", ...}}
```

它找不到那个调用，因为上一轮的条目在它那里不存在。同一个往返，把上一轮的`output`条目（含思考条目）连同结果一起发回，就通了：

```text
B. 带上上一轮的 output items（含 reasoning），无 previous_response_id
200 [{"type": "message", "content": [{"type": "output_text",
     "text": "当前目录下有两个文件：\n\n- `a.txt`\n- `b.txt`"}], ...}]
```

这两条摆在一起，说明的是同一件事：**“有状态”不是协议的一个字段，是服务端的一个承诺**。字段可以接受，承诺可以没有。客户端如果按“发 ID 就行”来写，在这一类端点上会撞墙；反过来，无状态的写法（每轮整份发回）在哪都能跑，只是贵。适配层选择哪一种，得看它面对的服务端到底兑现了什么。这本书的实现选了无状态，因为那样三套协议走的是同一条路。

## 思考放在哪

思考（reasoning）在三套协议里的位置，比正文更能看出设计取向。Chat 把它塞进`message.reasoning_content`，或者流里的`delta.reasoning_content`，这个字段不在 OpenAI 的公开规范里，是推理模型厂商自己加的扩展；好处是兼容老客户端，坏处是“有没有、叫什么”全看厂商。Messages 把它做成一种内容块`{"type":"thinking","thinking":...,"signature":...}`，和正文并列，签名跟着思考走。Responses 把它升格成`reasoning`条目，除了文字还有`encrypted_content`。

要不要把思考发回去，三家姿态不同。Messages 的`signature`是给服务端校验用的，它的用途是证明“这段思考确实是模型当时生成的，没被客户端改过”，在原生实现里篡改签名会 400。Responses 的`encrypted_content`更直白，服务端用它解出原始思考：条目本身只有摘要，真东西在密文里。Chat 这边最简单，把`reasoning_content`原样放回助手消息就行，服务端认不认另说。

我们的端点这三点都测了。把思考块整个删掉、只留工具调用，第二轮 200；把签名改成`deadbeef`，也 200。也就是说，这个兼容层不校验签名。**别把这条当成通用结论**：原生 Anthropic 会拒，这一处属于“文档这么说，我们的端点没这么做”，写客户端的人得按严的那边准备。

思考计费这件事要单独说一句。思考的词元算在输出里：上面那条 Chat 响应，`completion_tokens`是 200，其中`reasoning_tokens`130；Messages 那边`output_tokens`103，其中`thinking_tokens`31。所以“让模型少想一点”是真的省钱，不是省时间而已。

三套协议都留了关掉思考的开关，只是名字不同。Messages 是`{"thinking":{"type":"disabled"}}`，Chat 也能认同一个字段，Responses 用`{"reasoning":{"effort":"low"}}`。实测里前两个有效，第三个没效果：

```text
chat 默认                200 思考词元=47
chat thinking=disabled   200 思考词元=0   输入 10
messages thinking=off    200 思考词元=0   输入 10
messages budget=1024     200 思考词元=57
responses 默认           200 思考词元=57
responses effort=low     200 思考词元=58
```

这里有个奇怪的地方：关掉思考之后，同一个问题的输入词元从 36 掉到 10。问题一个字没改，少掉的 26 个词元在服务端那边，多半是模板里那段“先想再答”的话不再拼进去了。文档没有写这一层，我们只能量到差值在这里，机制是猜的。这件事对账有影响：同一个任务，开不开思考，账面上的差别不止在输出那一栏。

关于力度的那个参数也值得记一笔：`effort`收了，200 也回了，思考词元 58 对 57，等于没动。这和`store`一样，属于“字段存在、语义不存在”。写适配层时最怕的就是这种，代码跑得通，效果没有，测的时候还测不出来。

## 本地模型与兼容

本地推理服务几乎都提供一份“OpenAI 兼容”的接口，于是很容易得出一个印象：只要客户端会 Chat Completions，接哪个模型都一样。这个印象一半对。**兼容的是线上形状，不是行为**。

这一章本想拿一个真的本地模型来对比，但这台机器上跑不起来：没有 GPU，模型权重也下载不下来（这一步在这台机器上是不通的，试过几种源都超时）。所以这一节不给本地模型的实测数字，只做一件能做的事：自己写一个本地网关（Gateway），让它说 Chat Completions，转身用 Messages 去问上游。

这个网关两百多行，做三件事：`gateway.py`把 Chat 请求翻译成 Messages 请求，收到 Messages 的流就翻译回 Chat 的`chunk`，最后把`[DONE]`补上。翻译表就是上一节那张表的反向走一遍：`system`提到顶层，工具定义换成`input_schema`，`role=tool`的消息合成一条用户消息里的`tool_result`块，`stop_reason`映射回`finish_reason`。

写这个网关的第一版，第二轮就 400 了。原因就是前面提过的那条：Chat 里两个工具结果是两条`role=tool`消息，我照着翻成了两条用户消息，Messages 要求角色交替，两条连着就违规。把连续的`tool_result`合并进同一条用户消息之后，通了。这个坑不是我编出来的例子，是先踩了才补的。

通了之后，Agent 那边一行都没改，只把`OPENAI_BASE_URL`指向`http://127.0.0.1:8765/v1`：

```text
$ OPENAI_BASE_URL=http://127.0.0.1:8765/v1 python3 agent.py --provider chat "Run python3 test_stats.py ..."
[tool] bash({"command": "ls -la"})
[tool] bash({"command": "python3 test_stats.py 2>&1 | tail -50"})
...
[total] chat: 4 turns, input 3101 (cached 2176), output 341 (thinking 0), cost 0.0003
```

四轮修好，和直连那次一样。但最后那个`thinking 0`是假的：模型明明想了，网关翻译回来的`chunk`里没有`completion_tokens_details`，上层就以为它没想。**兼容层丢字段，上层就会算错账**，而账错了不会报警，只会让“这一版比上一版便宜”这种结论站不住。

这件事放到本地模型上同样成立。llama.cpp、Ollama、vLLM 各自都有一张自己的翻译表，表写得多全，取决于版本和开关。有几件事最容易漏：工具调用要不要显式打开、一轮多个调用支不支持、`usage`里那几个分项给不给、思考放在哪个字段、`finish_reason`会不会老实回`tool_calls`。前面几件只要有一件没做到，客户端就会出错或者算错账；最后一件没做到，循环就会把“要调工具”当成“说完了”。这些都没法在这台机器上测，所以本书不给具体的开关名和版本号，只留一句：判断一个端点兼不兼容，唯一的办法是拿自己的客户端去撞一遍。

## 一层薄适配层

到这里，差别都看清了，可以做减法。`adapters.py`的想法很简单：把三套协议压成一个`Turn`，循环只跟`Turn`打交道。整层的位置和形状就是下面这张图：循环在上面，只认四样东西；适配层在中间，三张翻译表；底下才是三套不同的线上形状。

<img src="../images/ch07/layers.png" alt="layers" width="622" />

`Turn`里放五样，循环真正拿来判断的是前四样：

```python
class Turn:
    text = ""        # 正文
    thinking = ""    # 思考，协议不给就是空串
    calls = []       # [{"id":..,"name":..,"arguments":{..}}]，参数已经解析成对象
    finish = "end"   # end / tools / truncated / error
    usage = {"input": 0, "output": 0, "cached": 0, "thinking": 0}
```

这五样是三家能对齐的最小集合。正文和思考都是字符串，工具调用统一成列表、参数统一成对象，结束原因压成四个值，用量统一成“输入含缓存、命中多少单列”，它不进循环的判断，只拿去记账。循环看见的永远是这个形状，它不知道底下是`choices`还是`content`块。

三个`Provider`各自实现三个方法：`setup`把内部形状的工具定义翻成自己的 schema，`ask`发一轮用户消息，`tool_results`把工具结果翻回去再发一轮。Chat 那边最省事，工具定义套一层`function`，结果是一条`role=tool`消息。Messages 那边要记住两件事：思考块要带着签名原样回传，一轮多个结果要合成一条用户消息。

```python
def tool_results(self, pairs):
    self.messages.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": call["id"], "content": output}
        for call, output in pairs]})
    return self._round()
```

剩下的一家要自己攒条目。Responses 的服务端不留状态，所以每一轮结束，把`output`里的`reasoning`、`message`、`function_call`条目一条条存进`self.items`，下一轮整份发回去：

```python
elif kind == "response.output_item.done":
    item = ev.get("item") or {}
    if item.get("type") in ("reasoning", "message", "function_call"):
        self.items.append(item)      # 服务端不留状态，条目得自己攒
```

收流的解析也各有各的形状，但都能压到同一个骨架上：`_stream`负责计时和逐条读事件，`_handle`负责把这一家的事件翻成`Turn`的字段。三个`_handle`加起来一百行出头，是整个适配层里唯一需要“懂协议”的地方。三个类分别是 86、86、68 行，去掉注释和空行，整个文件约三百行。写这一层踩过的坑，按疼的程度排是这样。

第一个是**参数解析的时机**。Chat 的参数是字符串，流式下被切成几十片，`{"command": "rm`这种半截随时会出现。解析必须放在`finish_reason`之后，只做一次；放在循环里，要么抛异常，要么吞掉异常去猜。Messages 和 Responses 的`input`在非流式下已经是对象，看着省事，但流式下`partial_json`照样是碎片，拼装规则一模一样。

第二个是**用量的口径**。上一节那张表就是这个坑：`input_tokens`不含缓存，适配层把它加回来，三家的“输入”才可比。这件事很容易漏，因为代码不报错，只是每个月的账单对不上。

第三个是**工具结果的合并**。Chat 是 N 条消息，Messages 是 1 条消息里的 N 个块。适配层如果按“一个结果一条消息”写，Messages 那边第二轮必炸。网关那版就是这么炸的。

第四个是**结束原因的映射**。三套的取值没有任何一个重合，映射表要写全，尤其别忘了`length`、`max_tokens`、`incomplete`这三条，它们都表示“被截断”，在第二章和第六章都吃过这个亏。

第五个是**别把扩展字段当标准**。`reasoning_content`不是规范的一部分，`thinking`块在有的兼容层里根本不返回。适配层要能接受“这一家就是没有思考”，而不是崩掉。

## 出错了怎么办

协议谈完，还有一件天天遇到的事：请求失败。失败分两类，处理方式完全不同，分界线是“响应头有没有发出去”。

发出去之前的失败是普通 HTTP 错误，看状态码就能分类。401 和 403 是密钥问题，重试一百次也一样；400 是请求本身有问题，比如模型名写错，实测两边都回 400 并且把支持的名字列出来；404 是路径不对；429 是限流；500、502、503、504 是服务端的问题。前三种重试没意义，429 和 5xx 值得再试一次。

模型名写错这一条，两套协议的错误体形状也不一样，这也是“协议”的一部分：

```text
chat  400 {"error": {"message": "The supported API model names are deepseek-flash,
          deepseek-v4-pro, but you passed deepseek-nope. ...", "type": "invalid_request_error"}}
msg   400 {"type": "error", "error": {"type": "invalid_request_error",
          "message": "The supported API model names are deepseek-flash,
          deepseek-v4-pro, but you passed deepseek-nope. ..."}}
```

两边的差别在外层：Chat 把错误放在顶层的`error`里，Messages 外面还套了一层`type`。适配层要是只解析一种，另一种的错误信息就只剩一个状态码，用户看到的是“400”，不知道错在哪。

重试的策略没什么玄机：失败之后等一会儿再试，每次等得更久，等多久有上限，再加一点随机。这叫指数退避（Exponential Backoff），随机那部分叫抖动（Jitter）。抖动不是装饰：一批客户端同时被限流，没有抖动它们会在同一毫秒一起重试，把服务器再打一遍。

这一段是实测的。写一个会抽搐的服务器，前两次回 429（第二次带`Retry-After: 2`），第三次回 503，第四次正常，客户端退避：

```text
  第1次 429，等0.63秒
  第2次 429，等1.14秒
  第3次 503，等2.04秒
成功：第4次，总共3.84秒，抖动开
服务器看到的请求时刻：[0.02, 0.65, 1.8, 3.84]
```

关掉抖动是另一组数：等 1、2、4 秒，总共 7.05 秒。这一次抖动版的等待反而更短，因为抖动是把基准值乘以 0.5 到 1.0 之间的随机数，运气好就快。抖动解决的不是快慢，是“别撞在一起”。

服务器给的`Retry-After`要优先听，它说了等两秒就等两秒，比客户端自己猜的准。规范允许这个头有两种写法，一种是秒数，一种是 HTTP 日期，这一版代码只处理了秒数，日期那种会解析失败然后退回自己的退避，不算错，只是不准。

发出去之后的失败是另一回事，第六章讲过：HTTP 200 已经发了，正文流了一半，服务器只能在流里塞一个错误事件。这时候重试等于整段重发，而整段重发的语义是“上一次那半截作废”。所以退避重试只对“还没开始流”的错误有意义，流中间的错要交给上层的循环去决定，是丢掉重来还是收工。

## 代码效果

同一个任务，修`demo/`里那个`median`的错，三套协议各跑一次，都是 2026-12-08，都是干净的项目副本：

| 协议             | 轮数 | 工具调用 | 输入 | 命中缓存 | 输出 | 思考 | 花费（美元） |
| ---------------- | ---- | -------- | ---- | -------- | ---- | ---- | ------------ |
| Chat Completions | 4    | 4        | 3258 | 2304     | 443  | 39   | 0.0004       |
| Messages         | 5    | 5        | 4543 | 3456     | 491  | 27   | 0.0005       |
| Responses        | 4    | 3        | 3122 | 2176     | 433  | 26   | 0.0004       |

三次都修好了，`test_stats.py`最后都打印`all tests passed`。轮数 4、5、4 的差别不是协议造成的，是模型的随机性：它每次走的路径都不一样，有的先`ls`，有的直接跑测试。这种差别在前面几章一直存在，所以这里只能说“三套协议跑同一个任务，结果与成本在同一量级”，不能说“哪套更省”。

真正一样的是成本结构。三次花费 0.0004、0.0005、0.0004，输入里七成命中缓存，输出都是几百词元。协议不改变模型的行为，也不改变计费，它改变的是**你要写多少代码**：直连一套协议，客户端里到处是这一家的字段名；加一层适配层，换协议改的是适配层里的一个类。

有一处小差别值得提。表里 Chat 那次第一轮就给了两个调用（`ls -la` 和跑测试），我们的循环是串行执行的，两个都跑完才一起回。三套协议都支持一次给多个：Chat 是`tool_calls`数组，Messages 是`content`里多个`tool_use`块，Responses 是`output`里多条`function_call`条目。第十五章讲并行时才真正用起来，这一章只是按顺序跑。

## 对照

**Claude Code** 只用 Messages 一套协议。这件事不用猜，它的请求形状、`anthropic-version`头、思考块的签名都是公开可见的；它也不打算支持别家，因为它是 Anthropic 的产品，模型只有自家。**Codex** 反过来，只用 Responses 一套，`openai/codex`的代码里能直接看到它构造`input`条目、处理`response.output_text.delta`。两家各押一边，结果是两家的客户端都写得很“深”：把自家协议的细节用足，比如 Codex 在有状态的官方服务上可以直接靠`previous_response_id`续接，Claude Code 则拿思考签名当一道校验。

**Pi** 走的是第三条路，自己写了一层`pi-ai`，把不同厂商的接口统一成一套内部形状。这就是这一章写的适配层，只是它维护得更久、覆盖得更多。这条路的好处是换模型不用改业务代码，坏处是适配层本身成了要维护的东西：每加一家，翻译表就多一张，每家升级一次，就要跟着改一次。

**网关**是这条路的产品化形态。OpenRouter、LiteLLM 这类服务把翻译表放到中间，客户端只说一种协议，模型随便换，它们顺便还管密钥、计费、路由、重试。这一章写的`gateway.py`是它的最小版本，两百多行，只翻译一套协议，但已经把“兼容”的代价演示清楚了：翻译表能翻形状，翻不了语义，字段一丢，上层就瞎。

有一条判断可以带走：协议之争最后落在“谁的服务端替你保存状态”。Responses 的有状态设计省输入，但对服务端的要求最高；Messages 和 Chat Completions 都是无状态，客户端每轮发全量，好处是换谁都能跑。三种选择没有优劣，只有你愿意把复杂度放在哪一边。

## 本章小结

三套协议说的是同一件事，只是拼法不同：`system`在消息里还是在顶层，内容是字符串还是块，工具调用是数组里的字符串还是内容块里的对象，事件有没有名字，结束原因怎么命名。这一章用一个同时提供三种协议的端点，把这些差别在同一个模型上量了一遍，所以量到的是协议的成本，不是模型的差别。

最实用的一条是口径：Messages 的`input_tokens`不含缓存命中，另外两家含。三家的真实输入一模一样（652 个词元），报出来的数字差了一百多。适配层不把这层抹平，账就是错的。

最该记住的一条是“字段存在不等于语义存在”。`store: true`被忽略，`previous_response_id`被收下但不接上下文，`reasoning.effort`收了但没效果。这三件事在这一章都实测到了，它们说明兼容层的承诺要看行为，不看字段名。

适配层本身很薄：一个`Turn`、三个类、一张映射表。薄的好处是坏处也清楚：它能挡住的只有形状，挡不住字段缺失、语义偏差、计费口径。真正要换模型的时候，还是得拿自己的任务去撞一遍。

第一部分到这里结束。从第一章的几十行循环，到第六章的流、这一章的协议，这个 Agent 已经能把活干完，也能接不同的模型。但它还待在终端里，输出是一行行`print`，用户只能看着文字滚过去。第二部分换个角度：给它做一个像样的界面。下一章先看终端本身是怎么工作的，从电传打字机讲到转义序列，再动手写一个会转圈的等待动画。
