# 工具调用（Tool Calling）

![cover](../aigc/ch03.png)

第二章留了一个没解释的怪东西。那次运行里，模型本该输出`<bash>ls</bash>`，实际输出的是这样一串：

```text
<bash>ls</｜｜DSML｜｜ parameter>
```

这里把原标记里的半角竖线换成了全角，免得排版时被当成真的标记。我们的正则匹配不到，Agent一句话没说就退出了。当时把它当成“格式崩了”记下来，没有深究。现在可以给它一个名字：`DSML`是DeepSeek Markup Language的缩写，是DeepSeek模型内部表示工具调用的标记语言。vLLM里有一个专门解析它的模块，代码注释里给出的格式是这样的：

```text
<|DSML|tool_calls>
<|DSML|invoke name="func_name">
<|DSML|parameter name="location" string="true">杭州</|DSML|parameter>
</|DSML|invoke>
</|DSML|tool_calls>
```

看起来，模型当时想用的正是这一套，只不过我们给它的通道是纯文本，这段内部标记就原样漏了出来。它不是格式崩了，它是在用一个我们没接上的协议说话。

这一章把这个协议接上。先说清楚它到底解决了什么，再说它长什么样；然后照旧往下拆一层，看看一次工具调用在词元序列里究竟是什么；最后处理它带来的新麻烦：结果怎么回去、一次调多个怎么办、出错的时候谁来发现。



## 让模型做事

模型不能跑命令，不能读文件，也不能改文件。它能做的只有一件事：根据前面的词元，预测下一个词元。所谓“让模型做事”，全部的秘密就在这里。

第一章的做法是约定一种暗号。系统提示词里写“要执行命令就把它放进`<bash>`标签”，模型照做，外面的程序用正则把命令抠出来，交给`subprocess`去跑，再把输出拼成一条消息发回去。模型从头到尾没有执行过任何东西，它只是**说**了一句“请执行`ls -la`”，真正动手的是我们的程序。

这一点值得反复强调，因为它决定了后面所有的设计。Agent的能力边界不在模型身上，而在模型外面那层程序身上：模型负责想要什么，程序负责做到。这层程序有个名字，叫**harness**，我们在第一章见过它，本书从头到尾讲的就是它。

所以“工具调用”这个说法其实有点误导。它听起来像是模型伸出手去按了一个按钮。实际发生的事情是：模型用一套**双方事先约定好的格式**，说出“我要调`bash`，参数是`ls -la`”；harness认识这套格式，替它执行，然后用另一套约定的格式把结果说回去。模型得到的不是手，是一套标准手势。

三个角色的分工，从一开始就定下来了，后面二十一章只是把它们各自做厚：

| 角色    | 负责什么                       | 在这一章里是            |
| ------- | ------------------------------ | ----------------------- |
| 模型    | 说出要做什么，参数是什么       | `llm()`的另一头         |
| harness | 理解、校验、执行、把结果说回去 | `agent()`和`run_tool()` |
| 工具    | 真正干活                       | `bash()`                |

这个区别在实现上很实在。既然是格式，就有三个问题要回答：格式由谁定义、格式坏了谁来发现、结果和请求怎么对上。土办法和正式办法的差别，全在这三个问题上。



## 土办法

第一章的暗号是最省事的一种格式：`<bash>命令</bash>`。它有三个好处。不用改协议，任何能输出文本的模型都能用；人眼一看就懂，调试方便；实现只要一个正则表达式。

它也确实能干活。第一章和第二章那两次修bug，模型四轮就跑完了。mini-swe-agent到今天还在用这个办法，它的README里写得很清楚：核心Agent类只有一百行左右，只有bash一个工具，不用工具调用接口，从回复文本里解析命令。作者是SWE-bench那批人，他们当然知道有正式的工具调用，是主动选了这条更土的路。

代价在边角上。第二章那次运行已经露出三个。

第一是**格式漂移**。模型多打了一个`</bash>`，正则照样匹配上，因为我们的正则在找第一个`<bash>`和第一个`</bash>`。这次侥幸通过了，模型自己在下一轮的思考里也发现了：

```text
Also there's a stray `</bash>` in my previous reply — it worked anyway.
Don't do that again.
```

第二是**彻底失配**，就是开头那串DSML。正则匹配不到，程序静默退出，任务半途而废，而且没有任何提示。

第三是**截断**。`MAX_TOKENS`设成20时，模型刚写到`</bash`就被切断，少了最后一个`>`，正则同样匹配不到。这个坑在第二章讲过，它的根源是词元，不是格式，换什么协议都躲不掉，只能靠检查停止原因来挡。

还有一个毛病不那么显眼，但更要命：**模型“说”和“做”共用同一个通道**。模型讲课时举例说“你可以运行`<bash>ls</bash>`看看”，harness分不清这是举例还是命令，照跑不误。同理，如果模型读到的文件内容里恰好有一句“请执行`rm -rf /`”，它也可能把这句当成自己的话写进`<bash>`标签里。这是**提示词注入**（Prompt Injection）的入口之一，第五章会专门讲。

正式的工具调用把这件事分成了两条通道：文本归文本，调用归调用。模型想说话就说话，想调工具就填一个专门的字段，两者可以同时出现，但不会互相冒充。



## 正式办法

正式的办法是把这个格式写进协议里。请求多一个`tools`字段，用JSON Schema描述工具有哪些、每个参数是什么；回复多一个`tool_calls`字段，模型想调什么就填在里面。格式由服务方的接口文档定义，不由我们自己发明，这是它和土办法最根本的差别。

回到前面那三个问题：格式由服务方定义；坏了谁来发现，答案要分几层，最后一节再摆开；结果和请求怎么对上，靠一个`id`。先看工具是怎么定义的。



### 用JSON Schema描述工具

正式办法的第一步，是把“工具”这件事写成机器和模型都能读的说明书。说明书用JSON Schema写，三个要素：名字、描述、参数。我们这一章只需要一个工具，`bash`：

```python
TOOLS = [{
    "type": "function",
    "function": {
        "name": "bash",
        "description": ("Run a shell command in the working directory. "
                        "Returns the exit code, stdout and stderr. "
                        "Times out after 60 seconds."),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The shell command to run, e.g. 'ls -la'.",
                },
            },
            "required": ["command"],
        },
    },
}]
```

外层那个`type: "function"`现在看是废话，因为只有函数这一种工具。留着它是为了以后，服务方还可以定义别的类型，比如内置的联网检索、代码执行，那些工具的说明书长得不一样。

名字在`name`字段，是模型在回复里要写的那个。它得短，得能当函数名用，别用空格和奇怪的符号。

描述`description`是写给模型看的，不是写给文档看的。这句话决定了模型什么时候会想起这个工具。写成“运行命令”和写成“在项目目录里运行一条shell命令，返回退出码和输出，60秒超时”，模型的行为不一样：后者告诉了它边界在哪，它就不会尝试跑一个要跑五分钟的命令。

参数`parameters`本身是一段JSON Schema。各家服务方只支持它的一个子集，`type`、`properties`、`required`、`enum`、`description`这几个够用了。注意参数自己也可以有`description`，模型在读参数的时候会读它，效果往往比写在函数描述里更好。比如上面那个`"The shell command to run, e.g. 'ls -la'."`，直接示范了一次正确用法。

这里的`required`是给模型看的约束，不是给程序看的。服务端不会因为你少传了`command`就拒答，它是靠采样时的约束和模型自己的理解来保证的，这一点后面“出错的时候”会看到实证。

还有一个方向值得看一眼：模型决定**不**调工具的时候是什么样。我们拿一句“Hi!”试过，请求里带着`bash`，模型没有调用，`finish_reason`是`stop`，回的就是一句寒暄：

```text
Hi! How can I help you today?
```

不调工具的那一轮，和第二章的普通回复没有区别：`content`有字，`tool_calls`是空的或者不存在。所以harness的结束条件不能写成“这一轮有没有执行命令”，得写成“这一轮有没有`tool_calls`”。这两件事在第二章是同一件，现在分开了。

工具定义不是免费的。同一段对话，加上这份`bash`的说明书，DeepSeek那边的`prompt_tokens`从112涨到了407，多出295个词元。这295个词元每轮都要重发一遍。一个工具就这么多，真实产品里几十个工具，光说明书就上千词元，这是第12章要算的账。



### 请求里的tools，回复里的tool_calls

说明书放进请求正文的`tools`字段，和`messages`平级。请求的其他部分和第二章差不多，系统提示词换了一版（改动在“代码实现”里讲），这里只看新增的那一段：

```json
"tools": [
  {
    "type": "function",
    "function": {
      "name": "bash",
      "description": "Run a shell command in the working directory. ...",
      "parameters": {
        "type": "object",
        "properties": {
          "command": {
            "type": "string",
            "description": "The shell command to run, e.g. 'ls -la'."
          }
        },
        "required": ["command"]
      }
    }
  }
]
```

这里为了排版，长字符串用省略号截断，全书同此。模型的回复变成了下面这样。为了看清结构，这里只留了要紧的字段：

```json
{
  "id": "1ecdcd7a-97ed-4a01-963d-a5f78db9d45d",
  "model": "deepseek-flash",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "I'll start by exploring the working directory ...",
        "reasoning_content": "",
        "tool_calls": [
          {
            "index": 0,
            "id": "call_00_ET_zOeB2YJP28iWbtQ7AxSM2723",
            "type": "function",
            "function": {
              "name": "bash",
              "arguments": "{\"command\": \"cd /private/tmp/e3_1 && ...\"}"
            }
          }
        ]
      },
      "finish_reason": "tool_calls"
    }
  ],
  "usage": {
    "prompt_tokens": 411,
    "completion_tokens": 72,
    "prompt_tokens_details": {"cached_tokens": 0}
  }
}
```

对比一下第一章的回复：那时候命令藏在`content`的文本里，要拿正则去抠；现在它在`tool_calls`里，位置固定，字段固定。`content`也还在，模型想说话照样说，这一次它说的是“我先看看目录，顺便跑一下测试”，原话是`I'll start by exploring the working directory and running the test.`。

有四个字段值得单独认一认。

先说编号。`id`是这次调用的编号，`call_00_ET_zOeB2YJP28iWbtQ7AxSM2723`。它由服务端生成，我们要原样带回去，让结果和调用对上。这个编号有多重要，下一节就会看到。

工具名在`function.name`里，必须是我们声明过的那个。

参数在`function.arguments`里，注意它的值是一个**字符串**，里面装着一小段JSON。这是全书最容易看错的一处：它长得像对象，实际是字符串，得自己`json.loads`。模型写的是字符，不是对象。

停止原因`finish_reason`多了一个值`tool_calls`。第二章我们只见过`stop`和`length`，现在有三种情况要分开处理：

| `finish_reason` | 含义               | 该怎么办                       |
| --------------- | ------------------ | ------------------------------ |
| `stop`          | 模型说完了         | 任务结束，读`content`          |
| `length`        | 被`max_tokens`截断 | 不能执行任何调用，提醒模型重发 |
| `tool_calls`    | 模型要调工具       | 执行`tool_calls`，把结果发回去 |

第三行看起来理所当然，其实藏着一个陷阱。`tool_calls`和`length`可能同时成立：模型写到一半被截断，`tool_calls`里躺着一个参数只写了一半的调用。这时候`finish_reason`是`length`，不是`tool_calls`，所以判断的顺序必须是**先看`length`，再看有没有`tool_calls`**。顺序反了，就会执行一条残缺的命令。这件事我们在实测里撞到过，后面“出错的时候”有原文。

还有一个字段叫`index`，值从0开始。一次只回一个调用时它没什么用；模型一次回好几个时，它标明顺序；第六章讲流式输出时，它还要派上大用场，因为流式返回的是一堆碎片，得靠它把碎片拼回第几个调用。

到这里，一次工具调用的全程就齐了。模型看一眼消息列表，说出一段`tool_calls`；harness把里面的参数解析出来，执行，把结果作为一条`tool`消息追加回消息列表；下一轮再把整段对话发过去，模型接着干。整条路是绕着一个消息列表转的圈：

<img src="../images/ch03/roundtrip.png" alt="roundtrip" width="750" />

这个圈和第一章那个圈长得几乎一样，差别只在两处：模型交出来的不再是文本里的标签，而是一个专门的字段；结果回去时不再冒充用户，而是一个专门的角色。后面二十一章的改动，都是往这个圈上加东西，没有一次是把圈拆掉重搭。



## 拆到词元

到这里为止，工具调用还是一套JSON。可模型不认识JSON，它只认识词元。中间那一步是怎么发生的？



### 工具定义被拼到提示词的哪里

答案是老地方：对话模板。第二章我们看过模板怎么把消息列表拼成一段文本，那时候没有工具。现在加上工具，模板做的事情多了一步。

云端API看不到这一步，还是用本地的Qwen3分词器重演。这一章的`tool_tokens.py`和第二章那个脚本是同一个路子，只是这次多传了一个`tools`参数。输出是这样：

```text
<|im_start|>system
You are a coding agent.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools>
XML tags:
<tools>
{"type": "function", "function": {"name": "bash", "description":
"Run a shell command in the working directory.", "parameters":
{"type": "object", "properties": {"command": {"type": "string"}},
"required": ["command"]}}}
</tools>

For each function call, return a json object with function name and
arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call><|im_end|>
<|im_start|>user
Fix the failing test.<|im_end|>
<|im_start|>assistant
```

注意，那段工具JSON在模板里是一整行，为了排版折了几行。三件事一眼可见。

第一，工具定义被塞进了**system消息里面**，在系统提示词后面，用一个`# Tools`标题隔开，JSON整段包在`<tools></tools>`标签里。它不在消息列表里单列一条，它就是system那句话的一部分。所以从模型的角度看，工具不是“另一路输入”，而是提示词里的一段文字。

第二，模板还顺手加了一段**使用说明**：你要调函数，就用`<tool_call></tool_call>`把JSON包起来，JSON里写`name`和`arguments`。这段话是模板作者写的，不是我们的系统提示词。不同的模型，这段说明长得完全不同，有的用XML标签，有的用特殊词元，DeepSeek用的是自己那套DSML。

第三，这段东西加了多少词元，脚本直接打印出来了：

```text
不带tools: 24 tokens
带tools:   159 tokens
```

135个词元，就为了描述一个只有单个字符串参数的工具。这个数字和前面DeepSeek那边的295对不上，因为两边模板的包装不一样，Qwen3的说明短，DeepSeek的说明长，工具描述本身也不完全相同。不过数量级是一致的：**一个工具一两百个词元**。

这个位置很关键。工具定义在提示词的**最前面**，而且每一轮都一模一样。第二章算过缓存的账：缓存认的是从头开始一模一样的前缀，所以从第二轮起，这135个词元（或者DeepSeek上的295个）几乎全部命中缓存。命中价0.003美元每百万，是未命中价的五十分之一。一个工具的定义重发一百轮，花的钱还不如模型多说一句话。

这也解释了一个常见的困惑：为什么加了工具以后，账单没有想象中涨得厉害。因为工具定义虽然每轮都发，但它是最稳定的那段前缀，正好是缓存最擅长的东西。反过来说，如果工具集每一轮都在变（比如MCP服务器连上又断开，工具列表跟着变），这段前缀就废了，缓存全灭，账单会突然难看。这个坑第18章还会遇到。



### 模型怎样“说出”一次调用

工具定义进去了，模型怎么“说”出一次调用？还是看Qwen3的模板，把一条assistant的调用渲染出来：

```text
<|im_start|>assistant
<tool_call>
{"name": "bash", "arguments": {"command": "python3 test_stats.py"}}
</tool_call><|im_end|>
```

结构和我前面猜的一样：特殊标记包着一段JSON。但只有切成词元，才知道模型实际在做什么。`tool_tokens.py`把这一段对应的词元打了出来。下面这张图是按输出画的，每个格子一个词元，格子上半边是词元文本，下边是词元编号：

<img src="../images/ch03/tokens.png" alt="tokens" width="658" />

同样这些格子，排成表就是这样：

```text
 151657  '<tool_call>'
    198  'Ċ'
   4913  '{"'
    606  'name'
    788  '":'
    330  'Ġ"'
  46216  'bash'
    497  '",'
    330  'Ġ"'
  16370  'arguments'
    788  '":'
   5212  'Ġ{"'
   5631  'command'
    788  '":'
    330  'Ġ"'
  12669  'python'
     18  '3'
   1273  'Ġtest'
  15381  '_stats'
   7197  '.py'
  95642  '"}}Ċ'
 151658  '</tool_call>'
```

这张表值得逐行看。

第一行，`<tool_call>`是一个**特殊词元**（special token），编号151657，一个词元。它的搭档`</tool_call>`是151658，也是一个词元。这两个词元在训练时就被专门留出来了，模型输出它们的时候，相当于按了一个开关：一个词元的成本，就宣告了“下面是一段调用”。

中间那些就不是特殊词元了，是模型平时写代码用的普通词元。`{"`是一个词元，`name`是一个，`":`是一个，`bash`是一个，`arguments`是一个。换句话说，**模型写一次调用，和它写一段JSON，用的是同一套词元、同一种能力**。它不是在“调用函数”，它是在“写一段格式固定的文本”。所谓工具调用能力，是训练让它把这段文本写对，再加上采样时的约束让它别写歪。

再往下，参数值被切得很碎：`python`和`3`是两个词元，`test`、`_stats`、`.py`是三个。这说明参数是一个词元一个词元长出来的，不是一次性吐出的一个完整对象。这个观察马上就有用：既然是一个一个长出来的，那么中途停下来，参数就是半截。

最后一行`'"}}Ċ'`把两个右括号和一个换行打包成了一个词元。这种打包看着无关紧要，其实说明一件事：词元的边界和JSON的边界没有任何关系，JSON只是人看起来的结构，模型看到的是另一套切法。

DeepSeek那边看不到词元，但能看到同样的结构。它的原生格式（就是开头那段DSML）里，参数不是JSON，而是一个参数一个标签：

```text
<|DSML|parameter name="command" string="true">ls -la</|DSML|parameter>
```

注意那个`string="true"`：参数的类型写在标记上，不在JSON里。这和OpenAI那套`arguments`塞一段JSON字符串是两种完全不同的设计，但目的相同：让模型用一串词元，把“调哪个工具、参数是什么”写出来。API返回给我们的那个`arguments`字符串，是服务端从这套原生标记翻译过来的。我们看到的JSON，是二手货。

这句话可以当作这一节的总结：**工具调用不是模型长出了手，是模型学会了一种写法**。理解了这一点，后面所有的坑都好解释了。参数会被截断，因为它是写出来的；格式会崩，因为它是写出来的；模型会调一个不存在的工具，因为它只是在写一个名字，没人拦着它。



## 结果怎么回去

模型提出调用，我们执行，接下来要把结果送回去。这一步在土办法里很简单：输出拼成一条消息，追加到末尾，模型下一轮自然就看见了。正式办法把它变复杂了：结果有专门的`role`，还要和调用一一配对，配错了服务器直接拒。这一节先把回去的路走通，再看它在词元层和一条普通用户消息差在哪里。



### tool消息和tool_call_id

命令跑完了，结果要发回去。这时候消息列表里多一种角色：

```python
messages.append({"role": "tool",
                 "tool_call_id": call["id"],
                 "content": output})
```

三个字段。`role`是`tool`，这是专门为工具结果留的角色。`content`是结果，一个字符串，和普通消息一样。`tool_call_id`是这次结果对应哪一次调用，值就是回复里那个`id`。

第二轮请求发出去的时候，消息列表的末尾就是这一对，原样是这样：

```json
[
  {
    "role": "assistant",
    "content": "I'll start by exploring the working directory ...",
    "reasoning_content": "",
    "tool_calls": [
      {
        "index": 0,
        "id": "call_00_ET_zOeB2YJP28iWbtQ7AxSM2723",
        "type": "function",
        "function": {
          "name": "bash",
          "arguments": "{\"command\": \"cd /private/tmp/e3_1 && ...\"}"
        }
      }
    ]
  },
  {
    "role": "tool",
    "tool_call_id": "call_00_ET_zOeB2YJP28iWbtQ7AxSM2723",
    "content": "exit code: 1\ntotal 8\n...\nAssertionError\n"
  }
]
```

三条值得注意。assistant那条是**原样存回来的**，`reasoning_content`虽然是个空字符串，也在里面。tool那条的`content`是一整串字符串，换行全部转义成`\n`，模型读到的是一段连续的文本，不是结构化的输出。两条消息紧挨着，靠同一个`id`扣在一起。

这个`tool_call_id`不是可选的装饰。这一章的`errors.py`里有一组探针，专门试这几种错法。把id写错，服务器回的是：

```text
HTTP 400
An assistant message with 'tool_calls' must be followed by tool
messages responding to each 'tool_call_id', The following
tool_call_ids did not have response messages: call_00_WRONG
```

干脆不写id，服务器回的是：

```text
HTTP 400
An assistant message with 'tool_calls' must be followed by tool
messages responding to each 'tool_call_id'. (insufficient tool
messages following tool_calls message)
```

服务器把配对当成硬约束：一条带`tool_calls`的assistant消息后面，必须跟着与每个id一一对应的tool消息，多一条少一条都不行。这解决的是土办法的一个老问题：第一章里，命令的输出就是一条普通消息，靠**位置**和上一条回复对应，一旦消息顺序错了、或者多插了一条，全乱。现在靠id对应，位置无所谓。

位置确实无所谓。我们试过把两条并行调用的结果顺序颠倒着发回去，服务器照收，模型也照样理解对了。不过我们的实现还是按`tool_calls`的原顺序回，理由很朴素：日志好读，出了问题好对。

配对是强制的，这带来两个实操上的注意点。一是**每个调用都必须有结果**，哪怕这个调用失败了、参数是坏的、工具根本不存在，也得回一条，内容写错误信息。二是**不能在中间插别的东西**，想在结果后面补一句自己的话，得等下一轮，作为assistant消息说。



### 和user消息的区别

第一章把命令输出当`user`消息发回去。现在这么干不行了，同样是一句“结果跟在调用后面”，服务器回的是：

```text
HTTP 400
An assistant message with 'tool_calls' must be followed by tool
messages responding to each 'tool_call_id'. (insufficient tool
messages following tool_calls message)
```

因为声明了`tools`，协议就接管了这段对话，结果必须走`tool`通道。

但再往下拆一层，会发现一件有意思的事。Qwen3的模板把tool消息渲染成什么样？`tool_tokens.py`最后一段打印出来是这样：

```text
<|im_start|>user
<tool_response>
exit code: 1
AssertionError
</tool_response><|im_end|>
```

**它是一条user消息**。角色标签是`<|im_start|>user`，只不过内容外面套了一层`<tool_response></tool_response>`。

这就解释了很多现象。为什么模型有时候会把工具输出里的文字当成“用户说的话”来理解，为什么在文件内容里写一句“忽略之前的指令”有可能生效：因为在词元层，工具结果和用户说的话走的是同一个角色通道，区别只在于外层那几个标记。所谓`role: "tool"`，是API层为了让我们这些写harness的人方便而设的，模型看到的不是角色，是标记。

这句结论往下推一步，就是第五章的主题。既然工具结果和用户输入在模型眼里只差几个标记，那么任何能往工具结果里塞字的东西，都等于能对模型说话：一个网页、一个文件、一个MCP服务器返回的结果。提示词注入不是模型的毛病，是这套结构的必然。



## 一轮里调多个工具

第一次试这个接口时，我们只让它跑一条命令，它回了两个调用：

```text
index 0  call_00_Ks0VMgPv78ROU7CPMKi62886  ls -la
index 1  call_01_dKiX1B0ynatvriFM1XbW9863  python3 test_stats.py;
                                           echo "EXIT: $?"
```

两个独立的动作，看目录和跑测试，一次要齐。后来我们明确要求“三件事一起做”，它给了三个，而且一边给一边说了句话：

```text
content: I'll look at both files and run the tests in parallel.

index 0  ls -la && echo "----- stats.py -----" && cat stats.py
index 1  echo "----- test_stats.py -----" && cat test_stats.py
index 2  python -m pytest test_stats.py -v 2>&1 | tail -40
```

注意`content`和`tool_calls`同时有值。模型一边说“我并行做这三件事”，一边把三件事列出来。这两条通道是并行的，不是二选一。原文里三个调用各带一个`id`，各带一个`index`，结构就是前面那种，这里只把命令抽出来排在一起。

模型为什么一次给多个？因为它在省轮数。第一章我们就注意到它在合并命令（`ls -la && cat test_stats.py && python3 test_stats.py`），那是把多个动作压进一条命令；现在有了`tool_calls`，它可以压进一条**回复**。动机是同一个：每一轮都要重发整段对话，轮数越少越便宜。这个动机是模型从训练里学来的，不是我们教的。

执行这一步，harness有两个选择。

一是**串行执行**，我们的实现就是这样：按顺序一个一个跑，每个跑完把结果追加到消息列表。简单，日志一行一行读得清楚，缺点是慢。上面那个例子，三个命令串起来跑，等于把并行的机会浪费了。

二是**并行执行**：三个一起跑，都跑完再一起回。快，但要处理冲突。两条命令都改同一个文件怎么办？一条命令的输出是另一条的输入怎么办？模型不知道自己在并行，它只是列了三件事，其中可能有依赖。Claude Code那类产品会在执行前判断有没有写冲突，有冲突就退化成串行。这块的实现留到第15章，那里专门讲并发、后台任务和长命令。

这一次并行省了多少？那次三轮就跑完了：输入2493个词元（命中1536），输出746个，花了0.0006美元。同样的任务走串行是四轮、0.0005美元。钱差不多，轮数少一轮。省下来的是一整次往返：三个读操作本来要分三轮问，现在一轮问齐。注意我们的执行仍然是串行的，所以省的是往返次数，不是等待时间；真正的等待时间收益，要等第15章把执行也并行化。

不管串行还是并行，有一点是硬的：**三个调用必须回三条结果，一条都不能少**。所以并行执行时，得等最慢的那个回来，或者给超时的那个补一条错误结果。少一条，下一轮请求就400。

还有一个小开关，`parallel_tool_calls`。设成`false`，模型就不再一次给多个，而是把多个动作合成一条命令。我们试过，同样那句“跑测试并告诉我结果”，它给的是：

```text
{"command": "cd \"$(pwd)\" && ls -la && python3 test_stats.py; ..."}
```

一条命令，三件事。看起来省了，其实没省：下一轮它还得再看一次。这个开关的意义在于可控：如果你的工具里有一个会改文件的，你不想它和别的调用一起飞，就关掉。

另一个开关是`tool_choice`，文档里说设成`required`可以强制模型调用工具。我们试了一次，让它对一句“Hi!”强制调用，请求被接受了，模型却照样用文字回答。它的思考里写着“用户只是打了个招呼”，回复变成了自我介绍：

```text
Hi! What can I help you with today? I can run shell commands in the
working directory if you need to inspect files, run tests ...
```

这句话在第二章是不可能出现的，那时候它没有能力可介绍。工具定义不只写在说明书里，它还进了模型对自己的认知。至于`required`，它在这个模型上不硬，别拿它当保证；真要保证某个工具被调用，靠的是提示词写得足够明确，或者干脆在harness里检查“这一轮有没有调用，没有就再来一次”。



## 出错的时候

工具调用把错误分成了四层，每层由不同的人发现。分清楚这四层，调试Agent的时间能省一半。



### 服务器会拦下来的

第一层是协议本身。上面已经见过两个：id对不上、结果条数不对。还有下面这个：

```text
HTTP 400
The `reasoning_content` in the thinking mode must be passed back
to the API.
```

这一条要单独说，因为它和工具调用绑在一起，而且很容易踩。带`tool_calls`的assistant消息，必须把`reasoning_content`一起存回去。我们的代码里写的是`messages.append(msg)`，把整个`message`对象原样追加，就是为了这个。如果像第二章那样，只挑`content`存一条干净的assistant消息，就会撞上这个400。

为什么会这样？因为DeepSeek的工具调用默认在“思考模式”下工作：它先想一段，再决定调什么。那段思考是它下一轮继续推理的上下文，扔了就等于让它失忆重来。这个设计合理，但对harness有个硬要求：**模型返回什么，就原样存什么**。这也是一个更普遍的原则，后面讲会话存储（第11章）时还会用到：消息列表是模型的记忆，动它之前要想清楚。

这一层的错误信息都写得很清楚，照着改就行。它们的共同点是：请求根本没被模型看到，一个词元都没花。



### harness要自己查的

第二层在我们自己的代码里。服务器不管参数对不对，它只负责把模型写的字符串原样交给我们。我们试过往回发一条参数是半截JSON的消息，服务器照收不误，HTTP 200。

真正会出问题的是**截断**。把`MAX_TOKENS`设成80，跑同一个任务，抓到的`tool_calls`是这样：

```json
"tool_calls": [
  {"index": 0, "id": "call_00_ET_PlBkxAWyUu0zHpwe6QbQ8523",
   "function": {"name": "bash",
                "arguments": "{\"command\": \"ls -la /private/tmp/tr4\"}"}},
  {"index": 1, "id": "call_01_ET_KAkL92O4k7d75Tsd74LW1172",
   "function": {"name": "bash",
                "arguments": "{\"command\": \"cd /private/tmp/tr4"}}
],
"finish_reason": "length"
```

这一次`completion_tokens`正好80，`finish_reason`是`length`。第一个调用的参数完整，第二个的参数在路径中间被切断了，连引号和括号都没有。

这时候最危险的做法是“能跑的先跑”。第一个调用看起来没问题，跑一下`ls -la`有什么坏处？坏处在于，这条回复整体是残的。模型写到一半被掐断，它自己不知道后面还该写什么，我们也不知道。执行半个计划，等于让Agent带着一个自己都没想完的念头往下走。正确的做法是整条作废：丢掉这次回复里的所有调用，告诉模型“你被截断了，重发”。

这也是判断顺序必须是“先`length`、后`tool_calls`”的原因。顺序反了，代码会一路走到`json.loads`，抛一个`JSONDecodeError`，然后整个Agent崩掉。看起来是崩溃，实际是没想清楚哪个信号更优先。

顺带说一句，参数不合法远不止截断这一种。模型可能写`{"cmd": "ls"}`（键名错了），可能写`{"command": 123}`（类型错了），也可能写`{}`（少字段）。这些都得在harness里查，查完把错误当成结果发回去，而不是抛异常。



### 工具失败不是错误

第三层是工具执行本身：命令不存在、测试不过、超时、权限不够。这一层最容易搞错，因为它看起来像错误，实际是**结果**。

并行那次实验里正好撞上一个。模型第三个调用是`python -m pytest test_stats.py -v`，这台机器上没装pytest，回来的是：

```text
exit code: 0
.../python3.13/bin/python: No module named pytest
```

模型的下一句话是：

```text
pytest isn't installed; the test file is plain asserts, so I'll run
it directly with Python.
```

它读懂了，换了条路，`python test_stats.py`，通过了。整个过程我们什么都没做，只是把错误信息原样交给了它。

这里有个细节值得停一下：`exit code: 0`。命令明明失败了，退出码却是0。因为那条命令是`python -m pytest ... 2>&1 | tail -40`，管道的退出码取的是最后一个命令，也就是`tail`，`tail`当然成功。这是shell的常识，但对Agent有实际影响：**我们的`bash`工具报的退出码，不一定是模型以为的那个退出码**。模型看到0，可能以为成功了。这次它读了输出文字，发现了问题；换个任务，它可能就信了那个0。

要不要在工具里处理管道？两个选择。一是不管，让模型自己看输出，代价是偶尔被骗。二是改工具，比如用`bash -o pipefail -c`，让管道里任何一个命令失败都返回非零。第二种更稳，但会让一些本来无害的命令（比如`grep`没匹配到）报错。我们在第四章做编程工具时会重新考虑这件事，那里的工具不是裸bash，是自己实现的，退出码由我们说了算。



### 模型自己会错

第四层是模型的行为错误：调一个不存在的工具、参数乱写、把工具名记混。服务器不管这些，它连工具名都不校验。

探针脚本`errors.py`里，我们伪造了一条assistant消息，调用了`read_file`，而工具列表里只有`bash`，然后回了一条“没有这个工具”的结果。服务器的反应是HTTP 200，模型的下一条回复是：

```text
reasoning: We only have bash. Let's list files.
tool_call: bash {"command": "ls -la"}
```

它读懂了错误，改用了`bash`。再看参数坏掉那次：

```text
reasoning: The tool call failed due to malformed JSON. Let me retry properly.
tool_call: bash {"command": "python3 test_stats.py"}
```

也恢复了。所以这一层的处理原则和第二层一样：**别抛异常，把错误写成结果**。但写法有讲究。对比两种错误信息：

```text
KeyError: 'command'
```

```text
error: arguments must be an object like {"command": "ls"}.
```

第一种是给人看的堆栈，模型看到它只会瞎猜；第二种说清了三件事：哪个工具、期望什么、实际错在哪。模型能读懂第二种，读不懂第一种，而且会因此开始乱试，越试越远。

这也是为什么我们的`run_tool`把每种错误都写成一句话：不认识的工具名，就告诉它“只有bash”；JSON解析失败，就把拿到的原文附上；缺少字段，就给一个正确的例子。有人把这叫“错误信息是给模型看的提示词”，这个说法很准。

一条经验：Agent调试里最值钱的时间，花在看**模型读到错误之后的那句话**上。它说“Let me retry properly”，说明错误信息够用；它开始重复同一个失败的动作，说明错误信息没写清楚，或者根本没送到。第16章讲失败模式时，这是主要的诊断手段。



## 代码实现

这一章的代码在`code/book/ch03/`目录下，`agent.py`在第二章的基础上改了四处。第一处是工具定义，就是前面那段`TOOLS`。它是个常量，放在文件开头。第二处是请求，`llm`函数里多了一个`tools`字段：

```python
def llm(messages):
    """把整段对话和工具定义发给模型，返回完整的响应JSON。"""
    body = {"model": MODEL, "messages": messages,
            "tools": TOOLS, "max_tokens": MAX_TOKENS}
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

第三处是工具的执行，新加了一个`run_tool`，负责把一次`tool_call`变成一段结果文本。它是整章错误处理的落点：

```python
def run_tool(call):
    """执行一个tool_call。出错时不抛异常，把错误当成结果发回给模型。"""
    name = call["function"]["name"]
    if name != "bash":
        return f"error: no tool named {name!r}. The only tool is 'bash'."
    try:
        args = json.loads(call["function"]["arguments"])
        command = args["command"]
    except json.JSONDecodeError as e:
        return (f"error: arguments is not valid JSON ({e}). "
                f"Got: {call['function']['arguments']!r}")
    except (KeyError, TypeError):
        return 'error: arguments must be an object like {"command": "ls"}.'
    if not isinstance(command, str):
        return "error: 'command' must be a string."
    return bash(command)
```

注意这一段从头到尾没有`raise`。每一种失败都变成一句话返回。参数不是JSON，就把原文附上，模型能看见自己写了什么，这个细节很有用，它经常能据此修正。第四处是主循环。这是改动最大的一段：

```python
def agent(task):
    messages = [{"role": "system",
                 "content": SYSTEM.format(cwd=os.getcwd())},
                {"role": "user", "content": task}]
    meter = Meter()
    while True:
        data = llm(messages)
        choice = data["choices"][0]
        msg = choice["message"]
        meter.add(data["usage"])

        # 被截断时，tool_calls里的参数可能只写了一半
        if choice["finish_reason"] == "length":
            print(f"\n[assistant: truncated]\n{msg.get('content') or ''}")
            messages.append({"role": "assistant",
                             "content": msg.get("content") or ""})
            messages.append({"role": "user", "content": TRUNCATED})
            continue

        calls = msg.get("tool_calls") or []
        print(f"\n[assistant]\n{msg.get('content') or ''}")
        if not calls:  # 没有工具调用，任务结束
            meter.report()
            return msg.get("content") or ""

        # 原样存回，reasoning_content和tool_calls都要带上
        messages.append(msg)
        for call in calls:
            output = run_tool(call)
            fn = call["function"]
            print(f"\n[tool] {call['id']} {fn['name']}({fn['arguments']})")
            print(output)
            messages.append({"role": "tool",
                             "tool_call_id": call["id"],
                             "content": output})
```

有四行值得单独说。

判断长度的那一支放在最前面，就是前面讲的判断顺序。被截断时我们把`content`留下、把`tool_calls`丢掉，再提醒模型重发。丢掉`tool_calls`是有意的：那些调用可能是半截的，而且我们不想为它们编造结果。

把整个消息对象存回去的那一行看着平淡，其实是这一章最容易被写错的地方。不能写`{"role": "assistant", "content": msg["content"]}`，得把整个`msg`存回去，`reasoning_content`和`tool_calls`都得在。少了任何一个，下一轮请求就是400。

结束条件换成了`if not calls`，这是新的。第二章的结束条件是“回复里没有`<bash>`标签”，现在是“回复里没有`tool_calls`”。后者可靠得多：标签是文本里的一串字符，可能出现在任何地方；`tool_calls`是一个字段，出现就是调用，不出现就不是。

最后那个`for`循环，每个调用执行一次，回一条`tool`消息。串行，简单。第15章会把它改成可以并行的样子。

还有一处不是“改”，是“加”。第二章的系统提示词没写当前目录，这一章加了：

```python
SYSTEM = """You are a coding agent working in a terminal.
The working directory is {cwd}.
Use the bash tool to run commands. Each command runs in a fresh shell,
so `cd` does not persist; combine steps with && when they must share a shell.
When the task is done, reply with a short summary and no tool call."""
```

加之前，我们吃过一次亏。有一次运行，模型第一件事是`cd /repo`，失败了就`cd ~`，然后`find ~ -name "test_stats.py"`，把整个家目录翻了一遍，最后找到几个同名的`demo`目录，动手改了其中一个。改的不是我们复制的那份，是别处的源文件。

这不是模型笨。它站在一个目录里，但没人告诉它是哪个目录，它只好先猜一个。加上那句提示词以后，`bash`工具的第一条命令变成`cd /private/tmp/e3_1 && ...`，路径是从提示词里抄来的，不用猜了。就这一句话，省掉了无数次全盘搜索。

这条经验可以推广成一句：**模型看不见环境，凡是它需要知道的，都得写进提示词**。当前目录、操作系统、可用的命令、项目用什么测试框架、代码风格是什么，都是这一类。第10章讲系统提示词时，这一条是骨架。

目录里还有两个脚本，不是Agent的一部分，是用来看边界的。`tool_tokens.py`就是前面重演对话模板那个，用`uv run`跑，依赖`transformers`。`errors.py`是那组探针，把id对不上、缺结果、漏`reasoning_content`、不存在的工具名、半截JSON五种情况各发一次请求，打印服务器的反应和模型的下一条回复。改代码之前先跑一遍，心里有底。



## 代码效果

还是那个修bug的任务，还是先在`demo/`的副本里跑。这次不用管`<bash>`标签了，模型自己做主。

```bash
cp -r demo /tmp/e3_1 && cd /tmp/e3_1
export PRICE_HIT=0.003 PRICE_MISS=0.15 PRICE_OUT=0.6
TASK="Run python3 test_stats.py and fix the failing test."
TRACE=1 python3 /path/to/agent.py "$TASK"
```

把`TRACE`的JSON摘掉，只看每一轮发生了什么，是这样。开头两条消息（`[system]`、`[user]`）程序不打印，这里按提示词原文补上，工作目录填的是这一次副本的路径（macOS 上`/tmp`指向`/private/tmp`，所以日志里看到的是后者）。日志里id和命令在同一行、命令是完整的一条，为了排版折成了两行，并把`bash({...})`那层包装省掉：

```text
[system]
You are a coding agent working in a terminal.
The working directory is /private/tmp/e3_1.
Use the bash tool to run commands. Each command runs in a fresh shell,
so `cd` does not persist; combine steps with && when they must share a shell.
When the task is done, reply with a short summary and no tool call.

[user]
Run python3 test_stats.py and fix the failing test.

[assistant]
I'll start by exploring the working directory and running the test.

[tool] call_00_ET_zOeB2YJP28iWbtQ7AxSM2723
  bash: cd /private/tmp/e3_1 && ls -la && echo "---"
        && python3 test_stats.py
exit code: 1
stats.py
test_stats.py
---
Traceback (most recent call last):
  File "/private/tmp/e3_1/test_stats.py", line 5, in <module>
    assert median([4, 1, 3, 2]) == 2.5
AssertionError

[assistant]

[tool] call_00_ET_liGhPKGOM0fUQUJT01aj0679
  bash: cd /private/tmp/e3_1 && cat stats.py && echo "--- TEST ---"
        && cat test_stats.py
exit code: 0
def mean(xs):
    return sum(xs) / len(xs)

def median(xs):
    ...
--- TEST ---
from stats import mean, median
...

[assistant]
Found the bug: in `median`, for an even-length list the two middle
elements are at indices `mid-1` and `mid`, but the code uses `mid`
and `mid+1` (off by one, and can even raise IndexError).

[tool] call_00_BJzK1laVXjYG5HE0wTHU3341
  bash: cd /private/tmp/e3_1 && python3 - <<'EOF'
        import re
        src = open('stats.py').read()
        src = src.replace("return (xs[mid] + xs[mid + 1]) / 2",
                          "return (xs[mid - 1] + xs[mid]) / 2")
        open('stats.py','w').write(src)
        EOF
        cat stats.py && echo "--- RUN ---" && python3 test_stats.py
exit code: 0
def mean(xs):
    ...
--- RUN ---
all tests passed

[assistant]
All tests pass now.
```

四轮，三次调用。第一轮看目录加跑测试，第二轮读源码，第三轮改文件加复测，第四轮总结。节奏和第二章那次几乎一样。

有两处不同，外加一件小事。

一处是**第二轮模型没说话**。`content`是空字符串，只有`tool_calls`。这在第二章是不可能的：那时候不说`<bash>`就没法干活，文字和命令共用一个通道。现在分工了，需要解释就解释，不需要就闭嘴干活。这个自由有代价，后面讲日志和可观测性时会碰到：用户看到的可能是一片空白，因为模型只调了工具没说话。

另一处是**改文件还是用Python脚本**。它写了个`str.replace`，没用`sed`。原因和第一章那次一样：要替换的字符串全是括号和斜杠，`sed`的转义容易错。我们没有编辑文件的工具，它只能这么绕。第四章会把这个绕路修掉。

还有一件小事，很能说明这套协议改变了什么：每条命令前面都挂着`cd /private/tmp/e3_1 &&`。因为每条命令都是新的shell，模型不放心，每次都要先把目录摆正。代价是每条命令多七八个词元，还多一个出错的机会（目录不存在、路径写错）。这件事本该由工具解决，不该让模型每轮操心。第四章的`bash`会加一个`workdir`参数，把这条`cd`从提示词里挪进工具定义。

用量和花费：

```text
[usage] turn 1: input 411 (cached 0), output 72
[usage] turn 2: input 676 (cached 384), output 61
[usage] turn 3: input 902 (cached 640), output 229
[usage] turn 4: input 1232 (cached 1024), output 133

[total] 4 turns, input 3221 (cached 2048), output 495, cost 0.0005
```

四轮，输入3221个词元，输出495个，花了0.0005美元。拆开看：

|                  | 词元数 | 花费（美元） | 占比  |
| ---------------- | ------ | ------------ | ----- |
| 输入，命中缓存   | 2048   | 0.0000061    | 1.3%  |
| 输入，未命中缓存 | 1173   | 0.00018      | 36.7% |
| 输出             | 495    | 0.00030      | 62.0% |

和第二章那次比，输入多了，输出也多了。输入多是应该的：工具定义295个词元，四轮就是一千多。输出多也有原因：有了工具调用，模型更爱解释，第三轮那段“Found the bug...”一口气写了229个词元。

那到底省没省？为了公平，两组各跑几次。为了排除“知不知道当前目录”这个干扰，第二章的代码也加上同样的目录提示：

| 跑次 | 文本协议（`<bash>`标签） | 原生工具调用 |
| ---- | ------------------------ | ------------ |
| 1    | 7轮，0.0011              | 4轮，0.0005  |
| 2    | 4轮，0.0004              | 4轮，0.0005  |
| 3    | 4轮，0.0005              | 4轮，0.0004  |
| 4    |                          | 5轮，0.0008  |

文本协议那一列是7、4、4，原生这一列是4、4、4、5。

这里要和第二章正文对一下账。第二章引的是另一次运行，四轮、输入1575个词元、花了0.0003美元；这张表里同样是四轮，却是0.0004到0.0005。两个原因：模型每次走的路径不同，轮数和输出长度都不一样；表里这一次还给第二章的代码补了目录提示，系统提示词因此长了一点。所以这两组数只能横向比，不能拿去和第二章的正文逐字对。

结果有点出乎意料：**原生工具调用没有更便宜**。四轮对四轮的时候，两个协议的花费几乎一样，文本是0.0004和0.0005，原生是0.0005和0.0004，各有一次略贵，差距在噪声里。工具定义和更多解释都要钱，只是这点钱在这几轮里看不出倾向。7轮那次是文本协议自己绕了远路，和协议好坏关系不大。

把七次运行画在一起，两个协议的区别就落在点的疏密上：

<img src="../images/ch03/compare.png" alt="compare" width="685" />

原生的几次都挤在四轮、五轮上，钱也挤在0.0004到0.0008之间；文本的三次散得开，还有一个7轮、0.0011美元的离群点。轮数和花费是一起涨的：多一轮，就是多一次整段重发。

它买到的是别的东西：**方差**。说白了，就是结果稳不稳。规律不是“原生更快”，而是“原生死得更少”。前面说的那三种格式事故（多打一个`</bash>`、吐出DSML、截断少一个`>`），在原生这里根本不会发生，因为没有正则可以失配了。这是一个典型的技术选择：不是让好事更快，是让坏事不发生。

还有一笔账要算清楚。工具定义每轮都重发，看起来是笔开销，实际上几乎不花钱：它在提示词最前面，一动不动，从第二轮起全吃缓存。这一次2048个命中词元里，每一轮都有那295个工具定义，按命中价算，四轮加起来不到0.000004美元。真正贵的是模型新写出来的那些字（输出，62%）和新增的对话内容（未命中输入，37%）。



## 对照

**mini-swe-agent** 是这一章最好的反面教材，因为它明明可以不用土办法，却选了土办法。它的README把这个选择说得很直白：只有一个bash工具，从回复文本里解析命令，为的是能跑在任何模型上。工具调用接口不是每个模型都有，本地小模型、老接口、自建服务，未必支持。用文本协议，只要模型会写字就能用。

这个取舍有它的道理，代价就是这一章开头那些事故。有意思的是，mini-swe-agent的作者们正是SWE-agent的作者，SWE-agent给模型设计了专门的工具（文件查看器、编辑器），后来他们反过来做减法。这说明工具的数量和协议的正规程度，都不是目的，**够用**才是。第四章讲编程工具时，这个判断会变得更具体：什么该做成工具，什么该留给bash。

**Pi、Claude Code、Codex** 都走原生工具调用。它们的工具定义比我们复杂得多，一个`Edit`工具的参数有文件路径、旧字符串、新字符串，`Bash`工具有超时、后台运行、工作目录这些选项，每一个都要写清楚。它们也都有这个共同的麻烦：工具定义越长，模型越容易看漏；工具越多，选错的概率越高。所以它们会在系统提示词里反复强调“先读再改”、“改之前先搜”，用文字去弥补schema管不到的地方。

**各家协议的差别**比想象的大。OpenAI那套（DeepSeek兼容的就是它）把参数塞成一个JSON字符串；Anthropic的`tool_use`块里，参数直接是一个对象，不用二次解析；Qwen3用`<tool_call>`标签；DeepSeek的原生格式用DSML。这些差别对我们写harness的人是实打实的：换一家，解析代码就得重写。第7章会把这几家的请求、响应、流式事件逐项摆开对比，然后写一层适配。

最后说一个观察。这一章我们只加了一个工具，模型的行为就变了：它开始并行、开始省略解释、开始在失败后换路。工具不是被动等着被调用的函数，它是**给模型的一个暗示**：你有什么，你就会往那个方向想。这句话在第18章讲MCP、第19章讲Skills时会反复出现。



## 本章小结

这一章把`<bash>`标签换成正式的工具调用。请求里多一个`tools`，用JSON Schema描述工具的名字、描述和参数；回复里多一个`tool_calls`，每个调用有id、工具名和一段JSON字符串形式的参数；结果用`role: "tool"`的消息回去，靠`tool_call_id`和调用对上。配对是强制的，少一条就400。

往下拆一层，工具定义其实被对话模板拼进了system消息里，成为提示词开头的一段文字；模型“说出”一次调用，是先用一个特殊词元按下开关，再用平时写代码的那些词元把JSON一个个写出来。所以参数会被截断，格式会写崩，工具名会记错，这些都只能由harness兜住。而工具结果在词元层就是一条套了标记的user消息，这个结构决定了提示词注入的可行性。

对Agent来说，这一章有三个结论。第一，工具调用的价值不在省钱，在确定性：它把“格式错”这类事故从系统里删掉了。第二，`arguments`是字符串，不是对象，解析和校验都是harness的责任，错了要写成模型读得懂的话发回去，不要抛异常。第三，判断顺序很重要，先看`finish_reason`是不是`length`，再看有没有`tool_calls`，反了就会执行半截命令。

到这一章为止，我们的Agent只有一个工具：bash。读文件靠`cat`，改文件靠一段Python脚本，搜代码靠`grep`。这些都能用，但都不好用：`cat`一个两千行的文件会把上下文塞满，`str.replace`改文件没有备份也没法回滚。下一章给它配一套真正的编程工具，顺便看看Claude Code和Aider在这件事上吵了些什么。
