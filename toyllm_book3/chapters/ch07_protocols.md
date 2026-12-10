# 各家的协议与适配层（API Protocols）

![cover](../aigc/ch07.png)

第六章最后留了一句：换一家，`system`放哪儿、工具调用长什么样、结束原因叫什么，全都不一样。这里的“换一家”说的是换一家厂商的API，不是换一个模型。这不是修辞：前六章写的每一行解析代码都绑在一种形状上：`choices[0].delta.content`、`finish_reason`、`messages`数组的第一条是`system`。换一家，这些名字一个都不作数，代码得从头改。

这一章把三套主流协议摆在一起，逐项看清它们差在哪，然后写一层很薄的适配（Adapter），让循环不再关心底下是谁。第一部分到这里收尾：从下一章开始，进终端界面。



## 同一句话，三种说法

三套协议分别是这样来的。**Chat Completions**是OpenAI在2023年随`gpt-3.5-turbo`给的接口，地址是`/v1/chat/completions`，消息列表进，一个`choices`数组出。它活得最久，也最像事实标准：几乎所有的本地推理服务（Ollama、llama.cpp、vLLM、LM Studio）都提供一份“OpenAI兼容”的接口，几乎所有的模型聚合服务也都照着它做。**Responses**是OpenAI在2025年的重做，地址是`/v1/responses`，它不再把一次请求看成一串消息，而是看成一个“响应对象”：服务端可以替你保存，事件有了语义化的名字，思考（Reasoning）成了一等公民而不是藏在某个非标准字段里。**Messages**是Anthropic给Claude设计的，`/v1/messages`，最大的外形差别是`system`不在消息列表里，而是和`model`、`max_tokens`一样，是一个顶层参数。

三套都还在用，而且都有人写客户端，所以“选一套”这件事绕不过去。这一章的运气不错：我们一直在用的那个端点同时提供三种协议。同一个模型、同一把密钥、同一台服务器，把`/chat/completions`换成`/anthropic/v1/messages`或者`/responses`，模型不变。这让实验能干净一点：**变的只有协议**。多数时候人们比的是“两家的模型”，比出来的其实是模型差；三套协议压到同一个模型上，才看得见协议本身的成本。

要先说明这个端点的性质。三扇门里只有第一扇是它本来的样子，后两扇是兼容层：Anthropic那边的`x-api-key`和`anthropic-version`它会认，`stop_reason`它照着叫，但那毕竟是在一套自己的服务前面披的皮，原生实现里有些规矩它不一定守，后面会看到一处（思考的签名）。第一扇门反倒不好归类：这家的主接口本来就是Chat Completions的形状，“原生”和“兼容”在这一条路径上重合了，从外面分不出哪一半是哪一半。所以这一章的写法是：形状以实测为准，行为上的差别只在我们真测到的地方下结论，文档说了而我们没测到的，会明写“文档”。

这四扇门画出来是这样，上面三扇通向同一个模型，最下面那扇是另一种东西：

<img src="../images/ch07/doors.png" alt="doors" width="832" />

三行箭头是同一条路：左边是客户端这边的请求形状，中间是域名下的路径，右边是同一个`deepseek-flash`。门的差别写在每扇门下面那行小字上：第一扇标着本色，后两扇标着翻译。最下面的虚线框是第四扇门，它不走聊天这条路，下面单独说。

翻译这件事，端点自己写在模型清单里。请求`/models`，返回的每个模型带一个`api_capabilities`，2026-12-10探到的是这样：

```text
deepseek-flash 的 api_capabilities：
  {"anthropic_messages": {"system_prompt_update": "in-history",
                          "tool_update": "addition-only"}}
deepseek-v4-pro 的 api_capabilities：
  {"anthropic_messages": {"system_prompt_update": "leading-only",
                          "tool_update": "leading-only"}}
```

里面只有一项`anthropic_messages`，正好对应第二扇门：第一扇和第三扇它没给自己标。后面那几个值是兼容层的短处，字面念是“改系统提示词得当成一条历史消息塞进去”、“工具列表只能加不能删”。换一个模型又是另一套规矩（`leading-only`），说明这些限制不是协议的，是这一家这一层的实现。要走Anthropic那扇门写客户端，得先看一眼这两个值，不然会在某一轮突然撞上400。

第四扇门得单独说，因为它不是聊天接口。`/beta/completions`收一段`prompt`、一段`suffix`，回`choices[0].text`，没有`messages`、没有工具调用。2026-12-10让它补的是这一句：

```text
请求：prompt="def add(a, b):\n"  suffix="\n    return a + b\n"  max_tokens=8
回来：choices[0].text = '    a = 1\n    b'
```

这一次它补的内容是错的：`a = 1`不是`add`该写的东西，`max_tokens=8`还把话截断了。这里只看形状，不看质量：FIM的请求没有`messages`，回来的是一段`text`。这是**填充式补全**（Fill-in-the-Middle，FIM）：模型写的是提示和结尾中间缺的那一段，编辑器里“接着往下写”用的就是它。不带`/beta`前缀去敲`/completions`，服务端回400，原文是`completions api is only available when using beta api`，还顺手告诉你base_url该写什么。所以“三套协议”这个说法要小心：协议数是三，接口数能是四，两件事别混在一起。



## 逐项对比

**系统提示词放哪。** Chat Completions把它当成一条普通消息，塞在`messages`数组的第一位，角色是`system`；有的新版本还认`developer`。Messages把它提到顶层，是一个和`messages`并列的字段，值可以是字符串，也可以是一组带缓存标记的文本块。Responses用的是另一个名字：`instructions`，也是顶层。

这个差别看着小，后果不小。Chat的写法意味着`system`和用户消息共享同一个数组，位置、顺序、能不能有多条，都得自己守规矩；Messages的写法把“系统”和“对话”分成两栏，压缩、裁剪、缓存的时候可以分开处理，代价是客户端要记得每次把它带上。Responses的`instructions`和`previous_response_id`配合时更容易出错：续接一个旧的响应，新的`instructions`会顶掉旧的，还是追加，取决于服务端怎么合并。

**内容是字符串还是块。** Chat的`content`大多时候是一个字符串；要发图片或者多个文本段，才可以升级成数组，数组元素是`{"type":"text","text":...}`这种带类型的块。Messages反过来，`content`天生是块数组，只有纯文本这一种情况允许写成字符串当捷径。块有好几种：`text`、`image`、`tool_use`、`tool_result`、`thinking`。Responses做得更彻底，`input`是一整串条目（item），用户消息、助手消息、推理、工具调用、工具结果都是条目，各占一个位置。

下面是一次真实的响应，2026-12-08，同一个问题发给Messages，只截了开头和结尾：

```json
{
  "type": "message",
  "role": "assistant",
  "content": [
    {"type": "thinking", "thinking": "The user asks in Chinese: ...",
     "signature": "34d79453-08f2-4cb6-85b2-a4967b666111"},
    {"type": "text", "text": "上下文窗口是指模型在一次请求中能同时“看到”的……"}
  ],
  "stop_reason": "end_turn",
  "usage": {"input_tokens": 44, "output_tokens": 103,
            "cache_read_input_tokens": 0,
            "output_tokens_details": {"thinking_tokens": 31}}
}
```

同一句话在Chat里是这样的：`choices`里一个对象，`message`下面的正文和思考各是一个字符串字段，思考用的名字叫`reasoning_content`，这个词在OpenAI的公开文档里没有。两段是两次独立的请求，思考的长度本来就不一样（130对31），要看的只是字段的位置。

```json
{
  "choices": [{
    "index": 0,
    "message": {"role": "assistant",
                "content": "上下文窗口是模型在一次请求中……",
                "reasoning_content": "The user asks in Chinese: ..."},
    "finish_reason": "stop"
  }],
  "usage": {"prompt_tokens": 44, "completion_tokens": 200,
            "completion_tokens_details": {"reasoning_tokens": 130}}
}
```

**工具怎么表示。**三家的工具定义都写JSON Schema，但包法不同。Chat是`{"type":"function","function":{"name","description","parameters"}}`，多包了一层`function`；Messages只要`{"name","description","input_schema"}`，`parameters`改名叫`input_schema`；Responses是`{"type":"function","name","description","parameters"}`，把`function`那层壳拆掉了，字段和参数平铺。

调用回来的时候，差别在“参数是什么类型”。Chat给的是`tool_calls`数组，每一项里的`function.arguments`是一段JSON字符串，客户端得自己`json.loads`；Messages给的是`content`里一个`tool_use`块，`input`已经是解析好的对象，但流式传输时它还是被切成字符串片段，拼完才成对象；Responses更绕，调用是`output`数组里一条独立的`function_call`条目，`arguments`又是字符串，而且条目上多一个`call_id`，和条目自己的`id`不是一回事。

```text
chat       "tool_calls": [{"index":0, "id":"call_00_VpwGf...",
                          "type":"function",
                          "function":{"name":"bash",
                                      "arguments":"{\"command\": \"ls -la\"}"}}]

messages   {"type":"tool_use", "id":"call_00_Vlf0yE...", "name":"bash",
            "input":{"command": "ls -la"}}

responses  {"type":"function_call", "id":"2610a282-2a3f-...",
            "call_id":"call_00_EzHkW...", "name":"bash",
            "arguments":"{\"command\": \"ls -la\"}"}
```

**结果怎么回去。**这一处是三家里最容易写错的地方。Chat给工具结果单独一种角色：`{"role":"tool","tool_call_id":"...","content":"输出"}`，调了几个工具就有几条这样的消息，排在助手消息后面。Messages没有`tool`这个角色，结果必须塞进一条用户消息里，内容是`{"type":"tool_result","tool_use_id":"...","content":"输出"}`块；更要紧的是Messages要求角色交替，所以一轮里三个工具的结果必须合并成**一条**用户消息，装三个块。分开写三条，第二轮请求直接400。

另一套写法是Responses：结果是一个独立条目，`{"type":"function_call_output","call_id":"...","output":"输出"}`，按`call_id`对回调用。这里有个坑，后面讲有状态时会展开：只发结果、不把上一轮的条目一起发回，服务端找不到那个`call_id`，回400，说`No tool call found for tool output`。

**流里的事件长什么样。**三套都用SSE（Server-Sent Events），都用`data: `行，差别在“事件有没有名字”。同一个问题，2026-12-08各跑一次，数出来是这样：

```text
chat       共 320 个事件，2 种：chunk 319, [DONE] 1
messages   共 289 个事件，7 种：message_start 1, content_block_start 2, ping 1,
                               content_block_delta 281, content_block_stop 2,
                               message_delta 1, message_stop 1
responses  共 274 个事件，11 种：response.created 1,
                               response.in_progress 1,
                               response.output_item.added 2,
                               response.content_part.added 2,
                               response.reasoning_text.delta 183, ...,
                               response.completed 1
```

把上面三行数画成横条就是下面这张图：绿色是正文和思考的碎片，橙色是块的开始与结束，蓝色是创建、保活、收尾这些元信息，各自占多少一眼能看出来。

<img src="../images/ch07/events.png" alt="events" width="630" />

这三次是各自独立跑的，回答长度略有不同，所以总数不能直接比大小；能比的是种类。Chat只有一种数据事件，外加结尾一个`[DONE]`，客户端靠“哪个字段在不在”判断这一段是正文、是思考还是工具参数，写错一个判断就静默丢内容。Messages和Responses给事件起了名字，正文、思考、工具参数各有各的`delta`；Responses走得最远，连“块开始”“响应完成”“失败”都变成了事件。这三种粒度对拼装和错误处理的影响，第六章已经逐条比过，这里只记数：同一句话，320、289、274个事件，2、7、11种。

**结束原因。** Chat叫`finish_reason`，取值`stop`、`tool_calls`、`length`；Messages叫`stop_reason`，取值`end_turn`、`tool_use`、`max_tokens`；Responses不说“原因”，说“状态”：`status`是`completed`、`incomplete`、`failed`，有没有工具调用得去`output`里看有没有`function_call`条目。三套语义能对齐，名字一个都不重合，适配层里必须有一张映射表，漏一个值就会把“被截断”当成“说完了”。表里没见过的值也不能猜成`end`：`content_filter`、`refusal`、`pause_turn`这些都得显式列出来，剩下的归到`error`，至少不会静默。

**用量。**这里藏着这一章最有意思的一处实测。同一套工具定义、同一个问题，三家报出来的输入词元看起来差一大截。每组参数连打两次，第一次把前缀写进缓存，表里记的是第二次：

| 协议             | 报出来的输入 | 其中命中缓存 | 报的数字含不含缓存 |
| ---------------- | ------------ | ------------ | ------------------ |
| Chat Completions | 291          | 128          | 含                 |
| Messages         | 163          | 128          | 不含               |
| Responses        | 291          | 128          | 含                 |

光看这一张表，会以为Messages的输入真的少了一半。把工具描述从一句扩到四十句，同一件事再量一遍，三家的数字一起变，差的还是那一个口径：

| 协议             | 报出来的输入 | 其中命中缓存 | 真实输入（去重后） |
| ---------------- | ------------ | ------------ | ------------------ |
| Chat Completions | 652          | 512          | 652                |
| Messages         | 140          | 512          | 652                |
| Responses        | 652          | 512          | 652                |

原来三家一模一样，都是652。差的那一百多是口径：Messages的`input_tokens`只算没命中缓存的那部分，命中缓存的另外单列在`cache_read_input_tokens`里，缓存写入还有一项`cache_creation_input_tokens`（Anthropic那边按1.25倍计费），两边都不算进`input_tokens`；另外两家把缓存算进总数，再单列一个“其中多少命中”。所以适配层要是直接把`input_tokens`当输入总量，Messages的花费会凭空便宜一半多。这个错不会报错，只会让账对不上。

<img src="../images/ch07/shapes.png" alt="shapes" width="822" />

上图是同一轮对话（一条`system`、一次提问、一次工具调用、一次结果）在三套协议里的形状。框的上下顺序就是数组里的顺序。三列看着差别很大，其实说的是一件事，只是切法不同：Chat把一切压进“角色 + 内容”的消息列表，Messages把内容拆成带类型的块，Responses把消息、思考、调用都升格成条目。把这九项压成一张表，适配层就是照它写的：

| 项目     | Chat Completions                     | Messages       | Responses              |
| -------- | ------------------------------------ | -------------- | ---------------------- |
| 系统提示 | `messages[0]`                        | 顶层`system`   | 顶层`instructions`     |
| 内容     | 字符串                               | 块数组         | 条目数组               |
| 工具定义 | `function`包一层                     | `input_schema` | 平铺                   |
| 工具调用 | `tool_calls`                         | `tool_use`     | `function_call`        |
| 工具结果 | `role=tool`                          | `tool_result`  | `function_call_output` |
| 流事件   | `chunk`                              | 命名事件       | 命名事件               |
| 结束原因 | `finish_reason`                      | `stop_reason`  | `status`               |
| 用量     | 含缓存                               | 不含缓存       | 含缓存                 |
| 长度上限 | `max_tokens`/`max_completion_tokens` | `max_tokens`   | `max_output_tokens`    |

表里每一行都是一处“名字不同、意思相同”。长度上限那一行就是第二章留下的伏笔：Chat的老接口叫`max_tokens`，新接口改叫`max_completion_tokens`，Messages还叫`max_tokens`，Responses叫`max_output_tokens`，意思都是“这一轮最多输出多少”。适配层要做的事，就是把这些名字一个个对过去，再把对不上的地方记下来。工具调用那一行还有一层：Chat和Responses给的是JSON字符串，Messages直接给对象。工具结果那一行，Messages的结果必须包在一条用户消息里，Chat和Responses各占一条独立的消息或条目。



## 有状态还是无状态

三套协议的默认姿势都是无状态：客户端每次把整段对话发过去，服务端算完就忘。这也是第二章讲过的那件事，每轮重发，输入一轮比一轮长，一个任务的总输入大致随轮数平方增长。Responses多给了一条路：服务端把这次响应存下来，下一次带`previous_response_id`，只发新增的内容就行。OpenAI的响应默认就存（`store`默认`true`），要关得显式写`false`；这一家兼容层反过来，`store`写`true`也回`false`。

这条路省的是重传，不是输入费。OpenAI的文档写得很直接：带`previous_response_id`时，链上之前的输入词元仍然按输入计费。请求体小了，网络少传一些，客户端也不用自己存历史；账单该多少还是多少。真正让长对话便宜的是前缀缓存，不是状态。代价是服务端得存，存多久、存在哪、谁能删，都是要回答的问题，涉及数据合规的场合基本直接被否掉。

我们的端点对这两件事的态度是实测出来的，很有意思。这一段里的几个请求都在`stateful.py`里，输出原样存进`data/stateful.txt`。请求写`store: true`，回来的响应里`store`是`false`：

```text
A. store=True 先来一轮
200 id=56e54174-ceff-4a26-b237-6a6b48c735bb store=False

A2. 第一轮让模型记住7391，第二轮用previous_response_id问
200 '不知道'
```

服务端直接不认`store`这个字段。`previous_response_id`它倒是收，200也回，但上一轮的内容没接上：第二轮问它刚才让记的数字，它答`不知道`，响应里的`previous_response_id`也回`null`。这说明状态压根没存，收下这个ID只是为了不让客户端报错。

到工具往返时，这件事就露出来了。第一轮拿到一个`function_call`，第二轮只把结果和`previous_response_id`发过去，服务端回400：

```text
B. 只发工具结果 + previous_response_id
400 {"error": {"message": "No tool call found for tool output with call_id
 call_00_tLbTrqxlZioN3hwbOuB94420. (request_id: ...)", ...}}
```

它找不到那个调用，因为上一轮的条目在它那里不存在。同一个往返，把上一轮的`output`条目（含思考条目）连同结果一起发回，就通了：

```text
C. 整份回传上一轮的 output 条目（含 reasoning），无 previous_response_id
200 'The current directory contains two files: `a.txt` and `b.txt`.'
```

这两条摆在一起，说明的是同一件事：**“有状态”不是协议的一个字段，是服务端的一个承诺**。字段可以接受，承诺可以没有。客户端如果按“发ID就行”来写，在这一类端点上会撞墙；反过来，无状态的写法（每轮整份发回）在哪都能跑，只是每轮要多传一份历史，账单不一定更贵。适配层选择哪一种，得看它面对的服务端到底兑现了什么。这本书的实现选了无状态，因为那样三套协议走的是同一条路。



## 思考放在哪

思考（Reasoning）在三套协议里的位置，比正文更能看出设计取向。Chat把它塞进`message.reasoning_content`，或者流里的`delta.reasoning_content`，这个字段不在OpenAI的公开规范里，是推理模型厂商自己加的扩展；好处是兼容老客户端，坏处是“有没有、叫什么”全看厂商。Messages把它做成一种内容块`{"type":"thinking","thinking":...,"signature":...}`，和正文并列，签名跟着思考走。Responses把它升格成`reasoning`条目，除了文字还有`encrypted_content`。

要不要把思考发回去，三家姿态不同。Messages的`signature`是给服务端校验用的，它的用途是证明“这段思考确实是模型当时生成的，没被客户端改过”，在原生实现里篡改签名会400。Responses的`encrypted_content`更直白，服务端用它解出原始思考：条目本身只有摘要，真东西在密文里。Chat这边最简单，把`reasoning_content`原样放回助手消息就行，服务端认不认另说。

我们的端点这三点都测了。把思考块整个删掉、只留工具调用，第二轮200；把签名改成`deadbeef`，也200。也就是说，这个兼容层不校验签名。**别把这条当成通用结论**：原生Anthropic会拒，这一处属于“文档这么说，我们的端点没这么做”，写客户端的人得按严的那边准备。

思考计费这件事要单独说一句。思考的词元算在输出里：上面那条Chat响应，`completion_tokens`是200，其中`reasoning_tokens`130；Messages那边`output_tokens`103，其中`thinking_tokens`31。所以“让模型少想一点”省的是钱。时间也省：第六章量过，思考压着首字延迟，不想就更快出字。

三家都有控制思考的参数，只是名字和效果不同。Messages和Chat认`{"thinking":{"type":"disabled"}}`，Responses用`reasoning.effort`调力度。实测前两个真能关掉，第三个收了参数，思考词元却没跟着走。同一个问题，七种问法各发一次，脚本是`thinking.py`，结果在`data/thinking.json`：

```text
问法                       状态  输入  思考
chat 默认                   200    43    20
chat thinking=disabled    200    17     0
messages 默认               200    43    18
messages thinking=off     200    17     0
messages budget=1024      200    43    41
responses 默认              200    43    27
responses effort=low       200    43    31
```

这里有个奇怪的地方：关掉思考之后，同一个问题的输入词元从43掉到17，少了26个。问题一个字没改，少掉的这26个在服务端那边，多半是模板里那段“先想再答”的话不再拼进去了。文档没有写这一层，我们只能量到差值在这里，机制是猜的。这件事对账有影响：同一个任务，开不开思考，账面上的差别不止在输出那一栏。

关于力度的那个参数也值得记一笔：`effort`收了，200也回了，思考词元31对27，只差4个，看不出规律。这和`store`一样，属于“字段收了、语义没跟上”。写适配层时最怕的就是这种，代码跑得通，效果没有，测的时候还测不出来。



## 本地模型与兼容

本地推理服务几乎都提供一份“OpenAI兼容”的接口，于是很容易得出一个印象：只要客户端会Chat Completions，接哪个模型都一样。这个印象一半对，而且正在变得更复杂：Ollama从0.14起又在`/v1/messages`上提供了一份Anthropic兼容，LM Studio也跟进了，原因很实际，Claude Code只认那个形状。**兼容层跟着客户端走，不跟着协议走；兼容的是线上形状，不是行为**。

这一章本想拿一个真的本地模型来对比，但这台机器上跑不起来：没有GPU，模型权重也下载不下来（这一步在这台机器上是不通的，试过几种源都超时）。所以这一节不给本地模型的实测数字，只做一件能做的事：自己写一个本地网关（Gateway），让它说Chat Completions，转身用Messages去问上游。

这个网关两百多行，做三件事：`gateway.py`把Chat请求翻译成Messages请求，收到Messages的流就翻译回Chat的`chunk`，最后把`[DONE]`补上。翻译表就是逐项对比那张表的反向走一遍：`system`提到顶层，工具定义换成`input_schema`，`role=tool`的消息合成一条用户消息里的`tool_result`块，`stop_reason`映射回`finish_reason`。

写这个网关的第一版，第二轮就400了。原因就是前面提过的那条：Chat里两个工具结果是两条`role=tool`消息，我照着翻成了两条用户消息，Messages要求角色交替，两条连着就违规。把连续的`tool_result`合并进同一条用户消息之后，通了。这个坑不是我编出来的例子，是先踩了才补的。

通了之后，Agent那边一行都没改，只把`OPENAI_BASE_URL`指向`http://127.0.0.1:8765/v1`：

```text
$ OPENAI_BASE_URL=http://127.0.0.1:8765/v1 \
    python3 agent.py --provider chat "Run python3 test_stats.py ..."
[tool] bash({"command": "ls -la"})
[tool] bash({"command": "python3 test_stats.py 2>&1 | tail -50"})
...
[total] chat: 4 turns, input 3101 (cached 2176),
        output 341 (thinking 0), cost 0.0003
```

四轮修好，结果和直连一样。但最后那个`thinking 0`是假的：模型明明想了，网关翻译回来的`chunk`里没有`completion_tokens_details`，上层就以为它没想。**兼容层丢字段，上层就会算错账**，而账错了不会报警，只会让“这一版比上一版便宜”这种结论站不住。还有一处更隐蔽：Chat的思考只有一段文字，没有签名，网关往Messages那边翻时只能把`signature`留空。这一家用不上签名，换个真会校验的上游，多半过不去。

这件事放到本地模型上同样成立。llama.cpp、Ollama、vLLM各自都有一张自己的翻译表，表写得多全，取决于版本和开关。有几件事最容易漏：工具调用要不要显式打开、一轮多个调用支不支持、`usage`里那几个分项给不给、思考放在哪个字段、`finish_reason`会不会老实回`tool_calls`。前面几件只要有一件没做到，客户端就会出错或者算错账；最后一件没做到，循环就会把“要调工具”当成“说完了”。这些都没法在这台机器上测，所以本书不给具体的开关名和版本号，只留一句：判断一个端点兼不兼容，唯一的办法是拿自己的客户端去撞一遍。把要撞的几件事排成一张表，每行都能自己回答：

| 要检查的               | 不满足会怎样                      |
| ---------------------- | --------------------------------- |
| 工具调用要不要显式打开 | 模型只回文本，循环以为任务做完了  |
| 一轮支不支持多个调用   | 第二个调用被丢掉，或者直接400     |
| `usage`给不给分项      | 缓存、思考都记成0，账目凭空变便宜 |
| 思考放在哪个字段       | 思考被当成正文，或者整段丢失      |
| 结束原因报不报         | 分不清“说完了”和“被截断”          |
| 流中间的错误怎么报     | 半截正文被当成完整回答            |

开源项目Pi的`pi-ai`把这些差异做成了开关：`supportsStore`、`supportsDeveloperRole`、`supportsReasoningEffort`、`supportsFinishReason`。它一个库要接很多家，开关表就是它的检查表，比这里全，可以照着抄。



## 一层薄适配层

到这里，差别都看清了，可以做减法。`adapters.py`的想法很简单：把三套协议压成一个`Turn`，循环只跟`Turn`打交道。整层的位置和形状就是下面这张图：循环在上面，只认四样东西；适配层在中间，三张翻译表；底下才是三套不同的线上形状。

<img src="../images/ch07/layers.png" alt="layers" width="622" />

适配层内部那个`Turn`里放五样，循环真正拿来判断的是前四样。实际还记了首字时刻、整轮耗时、事件数和错误原文，打印和排错时才用，循环不看：

```python
class Turn:
    def __init__(self):
        self.text = ""        # 正文
        self.thinking = ""    # 思考，协议不给就是空串
        self.calls = []       # [{"id":..,"name":..,"arguments":{..}}]
        self.finish = "end"   # end / tools / truncated / error
        self.usage = {"input": 0, "output": 0, "cached": 0, "thinking": 0}
```

这五样是三家能对齐的最小集合。正文和思考都是字符串，工具调用统一成列表、参数统一成对象，结束原因压成四个值，用量统一成“输入含缓存、命中多少单列”，它不进循环的判断，只拿去记账。循环看见的永远是这个形状，它不知道底下是`choices`还是`content`块。

三个`Provider`各自实现三个方法：`setup`把内部形状的工具定义翻成自己的schema，`ask`发一轮用户消息，`tool_results`把工具结果翻回去再发一轮。Chat那边最省事，工具定义套一层`function`，结果是一条`role=tool`消息。Messages那边要记住两件事：思考块要带着签名原样回传，一轮多个结果要合成一条用户消息。

```python
def tool_results(self, pairs):
    self.messages.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": call["id"], "content": output}
        for call, output in pairs]})
    return self._round()
```

剩下的一家要自己攒条目。Responses的服务端不留状态，所以每一轮结束，把`output`里的`reasoning`、`message`、`function_call`条目一条条存进`self.items`，下一轮整份发回去：

```python
elif kind == "response.output_item.done":
    item = ev.get("item") or {}
    if item.get("type") in ("reasoning", "message", "function_call"):
        self.items.append(item)      # 服务端不留状态，条目得自己攒
```

收流的解析也各有各的形状，但都能压到同一个骨架上：`_stream`负责计时和逐条读事件，`_handle`负责把这一家的事件翻成`Turn`的字段。三个`_handle`加起来一百三十行，是整个适配层里唯一需要“懂协议”的地方。三个类从`class`到最后一个方法分别是86、92、75行；整个文件四百行，去掉注释和空行三百三十多行。写这一层踩过的坑，按疼的程度排是这样。

第一个是**参数解析的时机**。Chat的参数是字符串，流式下被切成几十片，`{"command": "rm`这种半截随时会出现。解析必须放在`finish_reason`之后，只做一次；放在循环里，要么抛异常，要么吞掉异常去猜。Messages和Responses的`input`在非流式下已经是对象，看着省事，但流式下`partial_json`照样是碎片，拼装规则一模一样。

第二个是**用量的口径**。前面用量那张表就是这个坑：`input_tokens`不含缓存，适配层把它加回来，三家的“输入”才可比。这件事很容易漏，因为代码不报错，只是每个月的账单对不上。

第三个是**工具结果的合并**。Chat是N条消息，Messages是1条消息里的N个块。适配层如果按“一个结果一条消息”写，Messages那边第二轮必炸。网关那版就是这么炸的。

第四个是**结束原因的映射**。三套的取值没有任何一个重合，映射表要写全，尤其别忘了`length`、`max_tokens`、`incomplete`这三条，它们都表示“被截断”，在第二章和第六章都吃过这个亏。表里没见过的值映射到`error`，别兜底成`end`：兜成`end`，上层就会以为任务做完了。

第五个是**别把扩展字段当标准**。`reasoning_content`不是规范的一部分，`thinking`块在有的兼容层里根本不返回。适配层要能接受“这一家就是没有思考”，而不是崩掉。



## 出错了怎么办

协议谈完，还有一件天天遇到的事：请求失败。失败分三类，处理方式不同，分界线是请求走到了哪一步：连接还没建起来，连接建起来但服务端只回了错误码，响应头之后正文流到一半。

第一类连响应都没有：DNS失败、连接超时、TLS握手失败，都值得退避重试。这里有一个容易忽略的风险：POST超时的时候，请求可能已经在服务端执行完了，重试等于再执行一遍。对`bash`这种有副作用的工具，重试要谨慎；实在要重试，得让工具本身幂等，或者带上请求ID让服务端去重。

第二类是连接建起来之后的普通HTTP错误，看状态码就能分类。401和403是密钥问题，重试一百次也一样；400是请求本身有问题，比如模型名写错，实测两边都回400并且把支持的名字列出来；404是路径不对；429是限流；500、502、503、504是服务端的问题。前三种重试没意义，429和5xx值得再试一次。

模型名写错这一条，两套协议的错误体形状也不一样，这也是“协议”的一部分：

```text
chat  400 {"error": {"message": "The supported API model names are
          deepseek-flash, deepseek-v4-pro, but you passed deepseek-nope.
          ...", "type": "invalid_request_error"}}
msg   400 {"type": "error", "error": {"type": "invalid_request_error",
          "message": "The supported API model names are deepseek-flash,
          deepseek-v4-pro, but you passed deepseek-nope. ..."}}
```

两边的差别在外层：Chat把错误放在顶层的`error`里，Messages外面还套了一层`type`。适配层要是只解析一种，另一种的错误信息就只剩一个状态码，用户看到的是“400”，不知道错在哪。

重试的策略没什么玄机：失败之后等一会儿再试，每次等得更久，等多久有上限，再加一点随机。这叫指数退避（Exponential Backoff），随机那部分叫抖动（Jitter）。抖动不是装饰，理由下面用两组数说。

这一段是实测的，脚本是`retry.py`，两组输出原样存进`data/retry.txt`。写一个会抽搐的服务器，第一次回429带`Retry-After: 2`，第二次回429，第三次回503，第四次正常：

```text
  第1次 429，等2.45秒（Retry-After=2）
  第2次 429，等1.74秒
  第3次 503，等3.90秒
成功：第4次，总共8.12秒，抖动开
服务器看到的请求时刻：[0.03, 2.48, 4.22, 8.12]
```

关掉抖动是另一组数：等2、2、4秒，总共8.05秒，跟抖动版的8.12秒几乎打平。拆开看差别在哪。第一次服务器说2秒，抖动版等了2.45秒，因为`Retry-After`是下限，抖动只往上加，绝不下探，不会把“等两秒”抖成1.14秒。后两次服务器没给值，客户端自己猜，基准是2秒和4秒，乘0.5到1.0的随机数，于是1.74和3.90都比对照组的2.00和4.00短。三笔加减下来两边差不多。所以抖动解决的不是快慢，是“别撞在一起”：一批客户端同时被限流，没有抖动，它们会在同一毫秒一起重试，把服务器再打一遍。

规范允许`Retry-After`两种写法：秒数和HTTP日期，`parse_retry_after`两种都认；认不出来的值退回自己的退避，不会崩。

第三类是响应头之后的失败，第六章讲过：HTTP 200已经发了，正文流了一半，服务器只能在流里塞一个错误事件；连接中途断掉，效果一样。这时候重试等于整段重发，而整段重发的语义是“上一次那半截作废”。所以退避重试只对“还没开始流”的错误有意义，流中间的错要交给上层的循环去决定，是丢掉重来还是收工。这一章的实现是把它标出来：三个`_handle`都接住`error`事件，把结束原因设成`error`，错误原文留在`Turn.error`里，至少不会把半截当成完整。



## 代码效果

同一个任务，修`demo/`里那个`median`的错，三套协议各跑一次，都是2026-12-10，都是干净的项目副本。完整日志在`data/runs.txt`，汇总在`data/runs.json`，`runs.py`重跑就能再生成一份：

| 协议             | 轮数 | 工具调用 | 输入 | 命中缓存 | 输出 | 思考 | 花费（美元） |
| ---------------- | ---- | -------- | ---- | -------- | ---- | ---- | ------------ |
| Chat Completions | 5    | 5        | 4637 | 3456     | 641  | 33   | 0.0006       |
| Messages         | 4    | 4        | 3191 | 2176     | 360  | 33   | 0.0004       |
| Responses        | 5    | 5        | 4723 | 3584     | 685  | 47   | 0.0006       |

三次都修好了，`test_stats.py`最后都打印`all tests passed`。轮数5、4、5的差别不是协议造成的，是模型的随机性：它每次走的路径都不一样，有的先`ls`，有的直接跑测试。Messages那次少一轮，输入就少一千多，这个差别来自轮数，不是消息的写法。这种差别在前面几章一直存在，所以这里只能说“三套协议跑同一个任务，结果与成本在同一量级”，不能说“哪套更省”。

真正一样的是成本结构。三次花费0.0006、0.0004、0.0006，输入里七成上下命中缓存，输出都是几百词元。这三次里，协议没有改变任务结果和成本量级；它改变的是**你要写多少代码**：直连一套协议，客户端里到处是这一家的字段名；加一层适配层，换协议改的是适配层里的一个类。

有一处小差别值得提。三次的第一轮都给了两个调用（先是`ls -la`，再是跑测试），我们的循环是串行执行的，两个都跑完才一起回。三套协议都支持一次给多个：Chat是`tool_calls`数组，Messages是`content`里多个`tool_use`块，Responses是`output`里多条`function_call`条目。第十五章讲并行时才真正用起来，这一章只是按顺序跑。



## 对照

**Claude Code**只认Anthropic家的形状。它的网关文档列了三种上游：Messages、Bedrock的InvokeModel、Vertex的rawPredict，名字不同，形状都是Anthropic的；Chat Completions和Responses它不认。Anthropic的文档说它不支持把Claude Code路由到非Claude模型，那是立场，不是技术：Ollama、LM Studio、vLLM都能披一层Messages的皮接它，今天拿Claude Code跑本地模型是通的。**Codex**反过来只认Responses：2026年2月，`openai/codex`把`wire_api = "chat"`删了，配置里再写`chat`直接报错，网关不支持`/responses`就接不上。但Codex不靠`previous_response_id`续接：DeepSeek那个专门为Codex加的Responses接口是完全无状态的，Codex照样能用，说明每轮历史是客户端自己带全的。两家各押一边，结果是两家的客户端都写得很“深”：把自家协议的细节用足，比如Claude Code拿思考签名当一道校验。

**Pi**走的是第三条路，自己写了一层`pi-ai`，把不同厂商的接口统一成一套内部形状。它的`packages/ai/src/types.ts`里有一个`KnownApi`，2026-12-10数下来是十一套：`openai-completions`、`openai-responses`、`anthropic-messages`这三套跟本章对得上，此外还有`google-generative-ai`、`google-vertex`、`google-interactions`三套Google的，`mistral-conversations`，`bedrock-converse-stream`，两个Responses的变体（Azure和Codex），以及它自己的一套`pi-messages`。这一章没展开的Google和Mistral都在里面。这就是这一章写的适配层，只是它维护得更久、覆盖得更多。这条路的好处是换模型不用改业务代码，坏处是适配层本身成了要维护的东西：每加一家，翻译表就多一张，十一套就是十一张，每家用一次新功能，就得跟着改一次。**mini-swe-agent**走的是第四条路：不用协议，让模型在正文里写bash命令，客户端用正则把命令抠出来执行。工具调用这一整套在它那里不存在，代价是命令得靠模型自觉按格式写。

**网关**是这条路的产品化形态。OpenRouter、LiteLLM这类服务把翻译表放到中间，客户端只说一种协议，模型随便换，它们顺便还管密钥、计费、路由、重试。这一章写的`gateway.py`是它的最小版本，两百多行，只翻译一套协议，但已经把“兼容”的代价演示清楚了：翻译表能翻形状，翻不了语义，字段一丢，上层就瞎。

有一条判断可以带走：协议之争最后落在“谁替你保存状态”。Responses的有状态设计省重传，不省输入，但对服务端的要求最高；Messages和Chat Completions都是无状态，客户端每轮发全量，好处是换谁都能跑。三种选择没有优劣，只有你愿意把复杂度放在哪一边。



## 本章小结

三套协议说的是同一件事，只是拼法不同：`system`在消息里还是在顶层，内容是字符串还是块，工具调用是数组里的字符串还是内容块里的对象，事件有没有名字，结束原因怎么命名。这一章用一个同时提供三种协议的端点，把这些差别在同一个模型上量了一遍，所以量到的是协议的成本，不是模型的差别。

最实用的一条是口径：Messages的`input_tokens`不含缓存命中，另外两家含。三家的真实输入一模一样（652个词元），报出来的数字差了一百多。适配层不把这层抹平，账就是错的。

最该记住的一条是“字段存在不等于语义存在”。`store: true`被忽略，`previous_response_id`被收下但不接上下文，`reasoning.effort`收了但看不出效果。这三件事在这一章都实测到了，它们说明兼容层的承诺要看行为，不看字段名。

适配层本身很薄：一个`Turn`、三个类、三张翻译表。薄的好处和坏处都清楚：它能挡住的只有形状，挡不住字段缺失、语义偏差、计费口径。真正要换模型的时候，还是得拿自己的任务去撞一遍。

第二部分从这里开始。从第一章的几十行循环，到第六章的流、这一章的协议，这个Agent能跑完一个修bug的任务，也能对着三种协议说话。但它还待在终端里，输出是一行行`print`，用户只能看着文字滚过去。第二部分换个角度：给它做一个像样的界面。下一章先看终端本身是怎么工作的，从电传打字机讲到转义序列，再动手写一个会转圈的等待动画。
