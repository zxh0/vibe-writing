# 编程工具（Coding Tools）

![cover](../aigc/ch04.png)

第三章的日志里有个细节，当时没在意：模型每敲一条命令，前面都挂着`cd /private/tmp/e3_1 &&`。它读文件用`cat`，改文件用heredoc喂一段`str.replace`，找东西靠`ls`和`grep`拼起来。每一条命令都是完整的，但每一条都要自己重新摆正目录、自己想办法把输出截短、自己判断退出码可不可信。

这不是模型笨。是我们只给了它一把锤子，然后要求它拧螺丝。`bash`什么都能干，正因为什么都能干，它对每一件事都没有形状：参数是一整条字符串，输出是给人看的，错误只剩一个退出码。模型每次都得把这些重新拼一遍，拼错的方式还各不相同。

这一章把常用的动作拆成专门的工具：读、写、改、跑、找文件、搜内容。每拆一个，都先问三个问题：这个动作对模型来说难在哪，工具的输出该长什么样，失败了怎么让它知道。工具不是把`bash`包一层那么简单，形状本身就是信息。



## 一个Coding Agent需要哪些工具

从任务反推最省事。一个修bug的任务，模型要做的事其实只有五类：

- 不知道文件在哪，只知道大概的名字，比如“测试文件”；
- 知道是哪个文件，要看内容；
- 知道要改什么，动手改；
- 改完要验证，跑一遍；
- 知道一段代码长什么样，但不知道它在哪个文件里。

五类动作，对应六个工具：`glob`找文件名，`read_file`读内容，`write_file`和`edit`写，`bash`跑，`grep`搜内容。`write_file`和`edit`分开，是因为整文件重写和局部替换的风险完全不同，这个区别值一个工具的位置。

<img src="../images/ch04/tools.png" alt="tools" width="682" />

这六个工具夹在模型和系统之间，模型只说“读这个文件”，工具负责变成一次磁盘读取，再把结果整理成模型能用的形状。每个框第二行写的是它的输出：`glob`给路径列表，`read_file`给行号和原文，`grep`给`path:line:text`，`edit`返回替换了几处。把这些输出的形状定下来，模型才不用每次自己解析`ls`和`cat`的原始文本。

对照一下真实产品。Pi的内置工具一共八个，默认只开四个：`read`、`write`、`edit`、`bash`，另外四个`grep`、`find`、`ls`、`powershell`要手动打开。它的文档把理由写得很直白：这四个是覆盖95%编程任务的原语，工具越多，系统提示里的开销越大，模型越容易糊涂，版本之间越容易坏。

Claude Code走另一条路。截至2026年底的官方工具参考里，光文件与搜索这一档就有`Read`、`Write`、`Edit`、`MultiEdit`、`NotebookEdit`、`Glob`、`Grep`、`LS`八个，再往上还有`Bash`、`WebFetch`、`WebSearch`、`Task`、`TodoWrite`这些，一二十个。

两个产品差了四五倍，但底层那三件事是一样的：读文件带行号，改文件靠字符串替换，搜内容调ripgrep。差别只在“要不要把某件事单独做成一个工具”。这一章选六个，不是因为六个最优，是因为六个刚好能把每一类讲清楚，也刚好够在最后一节讨论“太多了会怎样”。

有一个原则从头贯到尾：**工具的输出是给模型看的，不是给人看的**。同一条信息，人看和模型看要的形状不一样。人看`ls -la`很舒服，模型看一列路径更省词元；人看`cat`出来的代码很自然，模型需要行号才能在下一步引用。后面每个工具的输出格式，都是照这句话设计的。



## 读文件

用`cat`也能读，但它漏了三样东西。

第一，没有行号。行号不是给人查的，是给下一步用的：模型要改第10行，得先能说出“第10行”。没有行号，它只能说“把`return (xs[mid] + xs[mid + 1]) / 2`这一行改掉”，而这个字符串在文件里可能出现两次（后面讲`edit`时会看到，这正是最常见的失败）。

第二，没有边界。`cat`一个五千行的文件，就是五千行全塞进上下文。一行业务代码平均三四十个字符，五千行大概二十万字符、五六万词元，一次请求就去掉上下文窗口的一大块。

第三，没有错误语义。文件不存在时`cat`往stderr写一句，退出码1；是目录时又是一句；是二进制时吐一屏乱码。模型拿到这三种情况，都得自己从文本里猜发生了什么。

专门写一个`read_file`，三样都补上。输出长这样：

```text
     1	def mean(xs):
     2	    return sum(xs) / len(xs)
     3	
     4	def median(xs):
     5	    xs = sorted(xs)
     6	    n = len(xs)
     7	    mid = n // 2
     8	    if n % 2 == 1:
     9	        return xs[mid]
    10	    return (xs[mid] + xs[mid + 1]) / 2
```

行号右对齐占六位，后面跟一个制表符，再是原文。右对齐是为了让行号成一条竖线，模型复制整段时不会把行号当成代码的一部分；六位是因为一百万行以内都够，再长的文件也不该一次读。制表符而不是空格，是因为有些文件的行首本来就有空格，用空格隔开会分不清哪几个是行号。

分段靠`offset`和`limit`两个参数，默认一次两千行。这个数字不是随便定的：Claude Code的`Read`默认也是两千行，Pi的所有工具都截到两千行。两千行Python大约六到八万字符、两三万词元，一次能装进请求，又不至于吃掉半个上下文窗口。超出的部分在末尾标出来：

```text
  2001	line 2000 = 4000
... (1000 more lines; use offset=4001)
```

这句提示很重要。它告诉模型三件事：还有内容、有多少、怎么拿。少了这句，模型会以为文件到这儿就结束了，改完发现别处还有一半。

单行太长也要截。压缩过的JavaScript、一整行的JSON、base64，一行能有几十万字符。我们的上限是两千字符，超出部分写成`... (3000 more chars)`。为什么按字符不按字节：对模型有意义的是字符数，一个中文字符算一个，不是三个。

二进制文件直接拒：

```text
error: bin.dat looks like a binary file (256 bytes).
```

判断方法是看前4096字节里有没有`\x00`。PNG、ELF、zip的头部都有空字节，4096字节够覆盖绝大多数格式的头。不拒的话，模型会拿到一屏替换字符，白花词元还看不懂。

这里有个容易忽略的点：**行号是“这一次读”的行号**。模型读完文件，中间插入一行，后面的行号全变。所以行号不能缓存，每次改完都要重读。这一点在`edit`那一节还会回来。



## 改文件

改文件有四种主流办法，每一种的失败方式都不一样。先说清楚四种，再说为什么我们选第三种。

**整文件重写**。让模型把改完的整个文件吐出来，覆盖原文件。最直观，模型不需要懂任何格式。失败方式有三种：模型偷懒，写到一半来一句`# ... rest of the file unchanged`，剩下的真没了；文件超过`max_tokens`，写到一半被截断，文件变成半截；改一个字符也要重发整个文件，大文件上贵得离谱。

**行号替换**。告诉模型“把第8到10行换成这些”，或者只给一个行号让它插。省词元，模型也不用复制原文。失败方式是行号漂移：模型数错一行，改到隔壁函数上；或者前面刚插了一行，它还用旧行号。最麻烦的是这种错误经常不报错，改完测试还能过，只是改错了地方。

**字符串替换**。给一段原文，给一段新文，找到原文替换掉。这是现在的主流：Claude Code的`Edit`、Pi的`edit`、Aider的SEARCH/REPLACE块，都是这个思路。它把“定位”这件事交给了最擅长复制的模型：你只要把要改的那几行原样抄过来，不用数行号，也不用算偏移。

**diff**。让模型输出统一diff，`-`行删、`+`行加、`@@`标位置。最省词元，改动形状也最清楚。失败方式是格式本身：上下文行对不上、`@@`头的行数算错、缩进被吃掉。Aider的排行榜专门把“格式正确率”单列成一栏，就是因为这个格式对模型的要求最高。

我们选字符串替换，理由和主流一样：**它把失败变成了显式的**。找不到就是不匹配，不唯一就是不唯一，两种情况都能在替换之前查出来，文件一个字都不动。行号替换做不到这一点，它总能找到一个“第10行”，改错了也不吭声。

实现只有十几行：

```python
n = text.count(old_string)
if n == 0:
    return f"error: old_string not found in {path}..."
if n > 1:
    return f"error: old_string appears {n} times in {path}..."
p.write_bytes(text.replace(old_string, new_string, 1).encode("utf-8"))
```

先数出现次数，零次和多次都拒，正好一次才动文件。多次时把次数告诉模型，它自己会加几行上下文再试。这就是“错误当结果”的用法：不抛异常，把可操作的信息发回去。



### 几种失败情况

失败不是一种，是四种。前三种在`demo/`上都能复现。

**片段不唯一**。让模型改`xs[mid]`，这个词在文件里出现两次：

```text
error: old_string appears 2 times in stats.py.
Include more surrounding lines so it is unique.
```

**缩进多一个空格**。模型抄原文时手一抖，行首多打了一个空格：

```text
error: old_string not found in stats.py.
Read the file and copy the exact text, including indentation.
```

**缩进少两个空格**。这个最危险，它不报错：

```text
edited stats.py: replaced 1 occurrence
```

三件事摆在一起看，区别只在`old_string`在文件里出现了几次、对没对齐行首：

<img src="../images/ch04/editfail.png" alt="editfail" width="672" />

为什么？因为字符串匹配不要求对齐行首。原文是`    return (xs[mid] + xs[mid + 1]) / 2`（四个空格），模型给的是`  return (...)`（两个空格），这两个空格照样能在行内找到，匹配从第三个字符开始，替换之后行首还留着原来那两个空格，缩进看起来没坏，内容却换成了模型给的那段。运气好的话结果正确，运气不好就悄悄改出一个缩进错误的文件，测试还可能过。

这条暗坑是字符串替换唯一的“不显式”失败。要堵住它，可以在匹配时要求`old_string`的首尾落在换行边界上，也就是把它当“整行片段”而不是“任意子串”。代价是模型得记住带上首尾换行，而它经常不带。我们选择不堵，把风险写进工具的说明里：抄原文时连缩进一起抄。这也是Claude Code的`Edit`在文档里反复强调“保留精确缩进”的原因。

**换行符不同**。这个坑我们踩过一次，值得单独说。第一版`edit`用的是`read_text`：

```python
text = p.read_text(encoding="utf-8")   # 会把 \r\n 悄悄转成 \n
...
p.write_text(text.replace(old, new), encoding="utf-8")   # 写回去全是 \n
```

Python的文本模式默认做通用换行转换，读进来`\r\n`就变成`\n`，写回去整个文件的换行符都变了。功能没错，但`git diff`里会出现几千行改动，全是这一处替换带出来的，代码评审的人会以为你重写了整个文件。更隐蔽的是，模型按`\n`拼的`old_string`能匹配上，它根本不知道自己动了换行。

改成按字节读写就没事了：`read_bytes().decode("utf-8")`读，`encode("utf-8")`写，中间一个字节都不碰。改完之后，同样是CRLF文件，模型按`\n`拼的片段会老老实实报`not found`：

```text
error: old_string not found in crlf.py.
Read the file and copy the exact text, including indentation.
```

模型收到这个错误，回头重读文件，看到行尾有`\r`，下次就会带上。让它看见真实的失败，比替它猜要好。

四种失败，前三种工具自己能判断，最后一种只能靠模型自觉。工具能做的，是把错误写得能指导下一步。

对比两种写法。一种是：

```text
error: edit failed
```

另一种是我们用的：

```text
error: old_string not found in stats.py.
Read the file and copy the exact text, including indentation.
```

第一种写法模型只能猜：是文件不对、片段不对、还是参数格式不对？它通常的反应是把同样的调用再发一遍，或者换一个更短的片段，两种都不解决问题。第二种写法把下一步动作写在错误里：重读文件、抄原文、连缩进一起抄。第三章那句话在这里又用上了：Agent调试里最值钱的时间，花在看模型读到错误之后的那句话上。它说“Let me read the file again”，说明错误信息够用；它原样重试，说明错误信息没写到点上。

写错误信息有个简单的标准：**模型读完这句话，下一步该做什么，是不用想的**。`not found`后面跟“重读文件、抄原文”，`appears 2 times`后面跟“加几行上下文”，都是这个标准。



## 跑命令

有了读、写、改、找，为什么还留着`bash`？

因为剩下的那类事不值得各做一个工具：跑测试、`git status`、装依赖、跑构建、看一眼进程。这些动作的共同点是“我不关心过程，只关心结果和退出码”，正好是`bash`的形状。真要给`pytest`做一个工具，参数会有几十个，描述会写成一页文档，还不如让模型自己敲命令。

老问题一个没少。工作目录每次都是新的，`cd`不持久，模型每条命令都得自己带上目录。这在第三章的日志里已经很明显，工具多了也没解决，因为每条命令仍然是一个新进程。想根治只有两条路：给`bash`加一个`cwd`参数，让模型每次显式指定；或者维护一个常驻的shell会话，`cd`就真的留下了。后者是Claude Code的做法，也是第十章讲终端时要展开的东西。

超时设六十秒。Agent会跑`npm test`、`pip install`，偶尔会挂住等输入，没有超时就是整个程序卡死。六十秒是折中：够跑完一次单元测试，不够跑完一次全量构建。真要跑长的，应该交给后台任务，那是第十五章的事。

输出必须截。一次`pytest`失败能吐几千行，一次`npm install`能吐几万行。我们的策略是两头留：开头八千字符，结尾四千字符，中间省略并注明省了多少。

```text
exit code: 0
1
2
3
...
1819
1820
18
... (96894 chars omitted) ...
334
19335
19336
20000
```

两头那个`18`和`334`，是截断正好落在行中间切出来的半行。按字符切就会这样，不碍事，模型看得出这是残缺的；按行切能避免，但要多存一遍全部输出再切开，代价不值。

为什么两头都留，只留一头不行？只留开头，最有用的一般在最后：Python的traceback最后一行是异常类型，pytest的失败列表在末尾，编译器的“N errors generated”也在末尾。只留结尾，开头那几行又常常是命令回显和文件清单，模型需要它来判断命令到底跑了什么。所以两头都留，中间砍掉。

结尾留的比例比开头少，是因为开头往往有“命令在干什么”的信息，而结尾的信息密度更高、更短。

退出码拼在第一行，`exit code: 0`或`exit code: 1`，不塞进正文里。模型扫一眼就知道成败，不用读完整段输出。这也是第三章说过的：退出码要交给模型，不要自己吞掉。

有一个坑在第三章提过，这里再说一遍，因为它和工具设计有关：`cmd | tail`的退出码是`tail`的，不是`cmd`的。模型很喜欢在命令末尾加`| head -50`，一加，失败的命令也返回0。工具层面能做的只有两件事：一是在描述里提醒别用管道截断，二是自己把输出截好，让模型没必要加管道。我们两件都做了。



## 找文件和搜内容

找文件名的工具解决的是“知道名字、不知道路径”。`find . -name "*.py"`其实也能干，但它的表达式语法对模型不友好：`-o`、`-a`、`-not`、括号转义，写错一个就走空。而且`find`不认`.gitignore`，`node_modules`里几万个文件全扫一遍。

我们的`glob`就走Python的`Path.glob`，按修改时间倒序排，最多给一百个：

```text
ch03/agent.py
ch02/agent.py
ch01/agent.py
... (N more files)
```

按修改时间排是有意的。模型找文件，多数时候找的是“刚改过的那个”或者“最近动过的测试”，最新在前，前几条就命中。按字母序排的话，它得从头翻。

搜内容的工具解决的是“知道内容、不知道文件”。这个工具我们没自己写，直接调ripgrep：

```python
cmd = ["rg", "--line-number", "--no-heading", "--color", "never",
       "--max-columns", "200", "--max-columns-preview",
       "--glob", "!.git", "-e", pattern]
```

这是本书第一次在Agent本体里用现成的库。理由在第一章的A原则里说过：目标是理解Agent，不是重写一个搜索器。ripgrep是这类工具里最快的，规则也最全：认`.gitignore`、跳二进制、跳过隐藏目录、多线程。自己写一个，最快也就是`os.walk`加正则，慢几十倍，还得自己处理编码和忽略规则。

这不是偷懒，是主流做法。Pi的`grep`包的就是`rg`，`find`包的是`fd`，机器上没有就自动下载一个二进制；Claude Code的`Grep`底层同样是ripgrep。没有人从零写搜索。

快多少？在本书仓库上搜同一个词，334个Python文件：

```text
grep -rn "词元" --include="*.py" .    0.717s
rg -n "词元" -t py .                  0.034s
```

二十倍。文件越多差得越明显，因为`rg`是多线程的，还提前把不该看的目录排除了。

忽略规则也有实际影响。同一个仓库，`find`数出334个`.py`，`rg`只看到327个，少的七个在被`.gitignore`挡住的目录里。给模型看构建产物和依赖里的代码，除了浪费词元没有别的作用。

输出格式是`path:line:text`：

```text
./stats.py:4:def median(xs):
./test_stats.py:1:from stats import mean, median
./test_stats.py:4:assert median([3, 1, 2]) == 2
```

这个格式和`grep -rn`几乎一样，所以“ripgrep的输出更适合给模型看”这句话容易引起误会：格式上没有本质区别，真正的差别在**范围和噪声**。`rg`默认不进`.gitignore`、不搜二进制、不打印文件名单独一行，模型拿到的每一条都是有效命中。

踩过一个坑，值得写下来。第一版没给`rg`传路径，命令是`rg -n pattern`。在终端里跑没问题，在Python里跑一条也搜不到，还不报错。原因是`rg`发现标准输入不是终端，就把标准输入当成要搜的内容，压根没去看当前目录。我们是从`subprocess`里调的，标准输入继承自父进程，正好不是终端。

修法很简单：命令末尾显式加一个`.`。

```python
cmd.append(".")
```

这条经验可以推广：调外部命令时，凡是“命令行里可以省略”的参数，都别省。省略的行为取决于运行环境，在终端里对，在程序里可能就错，而且错得安静。

结果也要有上限，我们设两百行。一个泛泛的模式，比如`import`，在稍大的仓库里能命中几千行。全塞给模型，既贵又没用，它真正需要的往往就是前几条。超出时在末尾标一句`... (N more lines)`，和`read_file`一个套路。

这两个工具值不值，取决于仓库有多大。本章那个修bug的项目只有两个文件，两次运行都没用到`grep`；后来做描述对比时，同一个项目跑了六次，也只有两次用到它。因为没有东西可找：`ls`一眼看完，两个文件都读进来也就三十行。

工具的价值和“找”的成本成正比。两个文件的项目，`glob`和`grep`是多余的；几万行的仓库，它们是唯一能让模型不瞎猜的东西。这也是为什么Claude Code和Pi都保留了搜索工具，哪怕Pi默认只开四个：真实项目里，“知道一段代码长什么样、不知道在哪个文件”是最常见的情况。



## 工具描述怎么写

六个工具都写完了，但决定它们好不好用的不是代码，是那段`description`。模型的全部信息都来自这里：它不知道你的实现，只知道你写的那几行英文。描述写得含糊，工具就等于不存在。

描述要回答三件事：

第一，什么时候用。`read_file`开头就是“Read a text file and return it with line numbers”，模型一看就知道这是读文件的，不用猜。

第二，什么时候不用。这一条最容易被漏掉。`write_file`的描述里我们加了一句“For a small change to an existing file, use edit instead”，因为模型天然倾向整文件重写，不提醒它就会拿新工具干旧活。`grep`里写“Narrow it with glob if there are many hits”，是在告诉它两个工具怎么配合。

第三，返回什么。`read_file`说“with line numbers”，`grep`说“as `path:line: text`”，`bash`说“Returns the exit code, stdout and stderr”。模型知道结果的形状，下一步才知道怎么用。

一组改前改后的对比，就拿`edit`来说。改前是一句话：

```text
Replace text in a file.
```

改后是四句：

```text
Replace one exact string in a file. old_string must appear exactly once:
include a few surrounding lines if it is not unique. Returns an error and
changes nothing if it is missing or appears more than once.
```

多出来的三句，每一句都在补一个失败模式：重复时怎么办（加几行上下文）、失败了会怎样（报错、不改文件）、匹配要多精确（exact）。这正是前面那一节列的四种失败。写描述的时候，脑子里过的就是“模型会怎么用错”。

再看`grep`的改前改后，差别更直白。改前：

```text
Search files.
```

改后：

```text
Search file contents with a regular expression (ripgrep syntax). Returns
matching lines as 'path:line: text'. Narrow it with glob if there are many
hits; at most 200 lines are returned.
```

四句话分别解决：搜什么（内容，不是文件名）、什么语法（正则，ripgrep那套）、返回什么形状、结果太多怎么办。少了最后一句，模型搜一个常见词，拿到两百行截断的结果，还会以为搜全了。

描述写长是有代价的，代价直接换算成钱。六个工具的定义一共884个词元，其中`read_file`一个就占339，因为它有三个参数、每个参数都带说明。这个数字在最后一节还会用到。所以描述要写全，但不能写成产品文档：每多一句，每一轮请求都要重发一遍。

名字也算描述的一部分。`read_file`比`cat`好，`grep`比`search`好，因为名字本身就在告诉模型这个工具干什么、对应它熟悉的哪个命令。Pi把工具叫`read`、`write`、`edit`、`bash`，Claude Code叫`Read`、`Write`、`Edit`、`Bash`，都是动词，都不带前缀。

写描述这件事，做过一轮实测。同一套工具，把`edit`的描述从四句砍成一句`Replace text in a file.`，跑同一个任务（把`stats.py`里的变量`mid`全部改名成`half`），各三次：

| 版本 | 运行 | 用到的工具 | 首次edit有没有带上下文 |
|---|---|---|---|
| 四句描述 | 1 | read_file, grep, edit, edit, read_file, bash | 第一次只带一行，第二次补 |
| 四句描述 | 2 | read_file, edit, bash, bash | 带了四行 |
| 四句描述 | 3 | bash, read_file, bash, edit, bash, bash | 带了四行 |
| 一句描述 | 1 | read_file, bash, read_file, edit, bash, bash | 带了四行 |
| 一句描述 | 2 | bash, bash, bash, bash | 完全没用edit |
| 一句描述 | 3 | read_file, grep, grep, edit, bash | 带了四行 |

六次里，模型一次也没有因为“片段不唯一”报错，每次都主动带了几行上下文。也就是说，那句“include a few surrounding lines”对这个模型不是必需的，它自己就会。这和我们写描述时的预期相反。

但另一件事对上了：一句描述的版本里，有一次（第二行那次）完全退回了`bash`，四次调用全是`bash`，用heredoc改文件，和新工具一点关系没有。四句描述的版本没有出现这种情况。样本只有六次，说明不了统计规律，但方向是清楚的：描述写得越像“一个能干的工具”，模型越愿意用它；写得越含糊，模型越倾向回到它最熟的那条路。

还有一层不在工具描述里，在系统提示词里。我们在系统提示里写了一句“Prefer read_file over `cat`, write_file or edit over `sed`, glob over `find`, and grep over `grep -r`”。第一次运行里，模型第一轮还是用了`bash`跑`ls`和测试，但第二轮就改成两个`read_file`并行，之后一路用新工具。这句指引是有用的，它把“有更好的工具”这件事从描述里提到了模型的行动准则里。



## 工具太多会怎样

六个工具不是白给的。第一章说过，工具定义要每轮重发。现在有了具体数字：同一段对话，不带工具是45个词元，一个`read_file`是384，六个工具是929。

```text
不带工具: 45
1 个工具: 384  (+339)  ['read_file']
2 个工具: 487  (+442)  ['read_file', 'write_file']
3 个工具: 633  (+588)  ['read_file', 'write_file', 'edit']
4 个工具: 723  (+678)  ['read_file', 'write_file', 'edit', 'bash']
5 个工具: 808  (+763)  ['read_file', 'write_file', 'edit', 'bash', 'glob']
6 个工具: 929  (+884)  read_file write_file edit bash glob grep
```

平均一个工具一百五十个词元。`read_file`最贵，因为它有三个参数，每个参数都带一句说明；`glob`最便宜，一个参数，一句话。画成柱子，增长几乎是线性的，每加一个工具就加一百多：

<img src="../images/ch04/cost.png" alt="cost" width="610" />

最后一根和第一根差了二十倍。

这笔账乘以轮数才是真的账。一个任务跑五轮，六个工具就是四千四百多个词元，每轮都在发同样的说明书。第三章算过，工具定义是最稳定的前缀，从第二轮起基本全吃缓存，所以钱不算多；但它占的是上下文的位置，和你的代码抢窗口。

比词元更麻烦的是选择。工具越多，模型越容易挑错，或者干脆退回最熟的那个。前面那张表里，一句描述的版本有一次全程`bash`，就是这个现象。六个工具的那次正式运行也一样，第一轮模型没有用`glob`，而是直接：

```text
[tool] bash({"command": "ls -la && python3 test_stats.py 2>&1 | head -50"})
```

它把三件事塞进一条命令：看目录、跑测试、截输出。这是它的老习惯，`bash`能一次干完，它就不想分三次。直到第二轮要读文件，它才想起`read_file`。

业界对“太多”的处理有三种。

一种是**合并**。Claude Code的`MultiEdit`把同一文件的多个替换合成一次调用，Aider允许一条回复里给多个SEARCH/REPLACE块。我们的`edit`一次只改一处，模型要改名一个变量，得连着调三四次，每次都要一轮往返。合并的代价是参数变复杂：`MultiEdit`的`edits`是一个数组，模型要把结构写对，比写一个字符串难。

一种是**按需加载**。Pi默认只开四个工具，其余的用命令行参数打开；更彻底的是它的扩展机制，工具本身按需注册。Claude Code也有`--allowedTools`这类开关和权限控制。这一层是第十九章讲Skills时会展开的思路：不用的东西不要放进上下文。

一种是**减法**。问一句“这个工具能不能用`bash`代替”。`ls`可以，`cat`可以，`find`可以，但都要模型拼命令、自己解析输出，省下的是工具定义，付出的是每轮的试错。Pi的答案是不给`grep`位置，让模型用`bash`调`rg`；我们的答案是给，因为这个任务太常见，值得一个形状固定的输出。

三种做法没有对错，取决于你的Agent主要干什么。一个只在单文件上改代码的Agent，四个工具够了；一个要在几十万行的仓库里找东西的Agent，`glob`和`grep`省下的往返远远超过它们的定义成本。

如果只让留四个，我们砍哪两个？砍`write_file`和`glob`。

`write_file`能干的活，`edit`能干一半（对已有文件），`bash`能干另一半（重定向写新文件）。新建文件不常见，值得为它省下两百多个词元。`glob`的活可以交给`grep`，ripgrep的`--files`模式就是列文件，`rg --files -g '*.py'`和`glob`的作用一样，多写几个字符而已。

留下的是`read_file`、`edit`、`bash`、`grep`，和Pi默认的四个几乎一样，只是把`write`换成了`grep`。差别在于我们更看重“找”这件事，Pi更看重“从头建一个文件”。这两种取舍都对，取决于你希望模型大部分时间在干什么。



## 代码实现

第四章的代码在`code/book/ch04/`目录下，`agent.py`在第三章的基础上改了三处：

1. `TOOLS`从一个元素变成六个，每个都是一段JSON Schema；
2. `run_tool`从“只认bash”变成一个分派，六个工具各自校验参数；
3. 每个输出都有上限，常量写在文件开头。

循环本身一行没动。这是第三章那句话的延续：加工具不是改循环，是在循环外面挂东西。

六个上限常量放在最前面，因为它们决定了所有工具的行为：

```python
MAX_READ_LINES = 2000        # 一次读多少行
MAX_LINE_CHARS = 2000        # 单行最多给多少字符
MAX_OUTPUT_HEAD = 8000       # 命令输出：开头留这么多字符
MAX_OUTPUT_TAIL = 4000       # 命令输出：结尾留这么多字符
MAX_GREP_LINES = 200         # 搜索最多给多少条
MAX_GLOB_FILES = 100         # 找文件最多给多少个
```

把它们放在一处，是因为这些数字要一起调。调小了模型老要续读，调大了上下文吃不消。

分派长这样，`run_tool`里是一串`if`：

```python
try:
    if name == "read_file":
        return read_file(args["path"], args.get("offset", 1), ...)
    if name == "write_file":
        return write_file(args["path"], args["content"])
    if name == "edit":
        return edit(args["path"], args["old_string"], args["new_string"])
    if name == "bash":
        return bash(args["command"])
    if name == "glob":
        return glob(args["pattern"])
    if name == "grep":
        return grep(args["pattern"], args.get("glob"))
except KeyError as e:
    return f"error: missing argument {e} for {name}."
```

三个细节。

第一，`args.get("offset", 1)`和`args["path"]`的区别是有意的。可选的参数用`get`给默认值，必填的参数直接用下标，缺了就让`KeyError`接住，转成一条错误结果发回给模型。这样“模型漏传参数”不会让程序崩，只会让它收到一句`missing argument 'path'`。

第二，最后的兜底是`no tool named ...`，把可用的工具名列出来。模型偶尔会编一个不存在的工具名（第三章见过），这句话能让它下一轮改对。

第三，分派用的是`if`链而不是字典。字典更“优雅”，但`if`链读起来和`TOOLS`列表的顺序一致，加一个工具就是加一段，不用维护两处映射。

工具函数本身都很短，最长的`read_file`也就二十行。这部分代码不值得逐行讲，值得讲的是里面几个决定：为什么用`splitlines`而不是`split("\n")`（前者认`\r\n`、`\r`、`\n`三种换行，后者只认一种）；为什么`write_file`要先`mkdir(parents=True)`（模型经常写一个还不存在的目录）；为什么`grep`的`returncode == 1`不算错误（那是“没匹配到”，不是失败）。



## 代码效果

还是那个修bug的任务，还是`demo/`的副本。先跑两次多工具版，再把同样的任务交给第三章的单`bash`版跑两次，同一天，同一个模型（DeepSeek-V4.1-Flash，2026年12月7日）：

| 版本 | 轮数 | 输入 | 其中命中缓存 | 输出 | 花费（美元） |
|---|---|---|---|---|---|
| 六个工具，第一次 | 5 | 7433 | 5504 | 552 | 0.0006 |
| 六个工具，第二次 | 5 | 7733 | 5760 | 671 | 0.0007 |
| 单个bash，第一次 | 5 | 4650 | 3328 | 510 | 0.0005 |
| 单个bash，第二次 | 4 | 3262 | 2048 | 542 | 0.0005 |

轮数一样，钱多了两成到四成，输入多了六成到一倍多。多出来的部分几乎全是工具定义：六个工具884个词元，五轮就是4420；单`bash`也有定义，295个词元，五轮1475；两者差2945，和输入差2783对得上（剩下的差额是系统提示词和读文件带行号的输出）。

也就是说，在这个任务上，**多工具没有省任何东西，只是把说明书变厚了**。

为什么？因为任务太小。整个项目两个文件，`ls`一眼看完，`cat`两个文件也就三十行。模型用`bash`一条命令就能干完的事，换成`read_file`要两条并行调用，换成`edit`要先把文件读进来。工具省的是“在大量文件里找东西”的往返，这个任务里没有东西可找。

看第一次运行的完整日志，能看清它每一轮在干什么。日志里的长行折了行，别的没动。先是环境：

```text
[tool] bash({"command": "ls -la && python3 test_stats.py 2>&1 | head -50"})
exit code: 0
total 8
drwxr-xr-x   4 zxh  wheel   128 2026-12-07 20:15 .
drwxrwxrwt 665 root  wheel 21280 2026-12-07 20:15 ..
-rw-r--r--   1 zxh  wheel   194 2026-12-04 17:02 stats.py
-rw-r--r--   1 zxh  wheel   156 2026-12-04 17:02 test_stats.py
Traceback (most recent call last):
  File "/private/tmp/d4_multi_1/test_stats.py", line 5, in <module>
    assert median([4, 1, 3, 2]) == 2.5
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError
```

第二轮读两个文件，一次并行：

```text
[tool] read_file({"path": "stats.py"})
     1	def mean(xs):
     2	    return sum(xs) / len(xs)
     3	
     4	def median(xs):
     5	    xs = sorted(xs)
     6	    n = len(xs)
     7	    mid = n // 2
     8	    if n % 2 == 1:
     9	        return xs[mid]
    10	    return (xs[mid] + xs[mid + 1]) / 2

[tool] read_file({"path": "test_stats.py"})
     1	from stats import mean, median
     2	
     3	assert mean([1, 2, 3, 4]) == 2.5
     4	assert median([3, 1, 2]) == 2
     5	assert median([4, 1, 3, 2]) == 2.5
     6	print("all tests passed")
```

第三轮改，一次替换：

```text
[tool] edit({"path": "stats.py",
  "old_string": "    return (xs[mid] + xs[mid + 1]) / 2",
  "new_string": "    return (xs[mid - 1] + xs[mid]) / 2"})
edited stats.py: replaced 1 occurrence
```

第四轮验证：

```text
[tool] bash({"command": "python3 test_stats.py"})
exit code: 0
all tests passed
```

第五轮总结。注意第三轮那个`old_string`：模型抄的是整行，四个空格一个不少。它读了带行号的输出，知道这一行在文件里长什么样，抄的时候连缩进一起抄了。这正是`read_file`和`edit`配套的意义：一个给坐标系，一个用坐标系。

再看单`bash`版第一次运行，同样是五轮，第二轮是`cat stats.py; echo "-----"; cat test_stats.py`，第三轮是heredoc里的`str.replace`。它也能干完，而且更便宜。区别在于：单`bash`的第三轮里，模型要自己写一段Python脚本来做替换，脚本里的字符串转义写错一个，就得重来；多工具版把这段脚本换成了一个参数，参数写错会收到一句明确的`not found`。

所以这一章的结论不是“多工具更快”，是**多工具把失败换成了可读的错误**。在小任务上，这笔交易不划算，因为失败本来就少；任务越大、文件越多、模型越容易手抖，这笔交易越值。



## 对照

**Pi** 是这一章最值得看的对照，因为它把“少”做到了极致。内置八个工具，默认只开四个：`read`、`write`、`edit`、`bash`。`grep`、`find`、`ls`三个要手动打开，打开之后也不是自己实现：`grep`包的是`rg`，`find`包的是`fd`，机器上没有这两个二进制就自动下载。所有工具的输出截到两千行或五十KB，截断时把完整输出存进一个临时文件，告诉模型去哪里找。

Pi的系统提示词是同类产品里最短的，整份六百多个词元。它的作者把理由写在文档里：系统提示词里的每一个词元，都在和用户的代码抢模型的注意力。

**Claude Code** 走的是另一头。文件与搜索这一档八个工具，加上`Bash`、`WebFetch`、`WebSearch`、`Task`、`TodoWrite`，一共一二十个。但每个工具的行为和我们写的很像：`Read`默认两千行、带行号、单行截到两千字符；`Edit`要求`old_string`唯一，还提供`replace_all`；`Grep`底层就是ripgrep；`Glob`按修改时间排序。这些数字不是巧合，是这类工具反复试出来的甜点。

**Aider** 的答案在“改”这一件事上。它不提供工具调用，而是让模型按格式输出编辑块：

```text
mathweb/flask/app.py
<<<<<<< SEARCH
from flask import Flask
=======
import math
from flask import Flask
>>>>>>> REPLACE
```

这就是字符串替换，只是把“替换”写成了文件里的文本，由Aider解析。它同时支持整文件（`whole`）、统一diff（`udiff`）、结构化补丁（`patch`）几种格式，按模型挑。匹配失败时它会用模糊匹配再试一次，还会去对话里提到的其他文件里找这段原文。

三家做法不同，有三件事是一样的：读文件给行号，改文件用字符串替换，搜内容调ripgrep。这三件事不是风格，是这一类任务的形状决定的。



## 本章小结

这一章把单个`bash`换成了六个工具：`read_file`、`write_file`、`edit`、`bash`、`glob`、`grep`。每一个都做了三件事：把输出改成给模型看的样子，把失败改成可读的错误，把长度截到可控的范围。

读文件的形状是行号加原文，分两千行一段，长行截到两千字符，二进制直接拒。改文件的形状是一段原文换一段新文，原文必须唯一，找不到和不唯一都报错、都不动文件。跑命令的形状是退出码在前、输出两头留。找文件和搜内容的形状是`path:line:text`，结果是按修改时间排或按命中排，都有上限。

四个失败里最值得记住的是“缩进少两个空格”：它不报错。字符串匹配不要求对齐行首，少几个空格照样能匹配到行内的一段，替换完看起来还对。这是字符串替换唯一的暗坑，其余三种失败都是显式的。

六个工具的定义是884个词元，五轮任务就是四千多。小任务上这笔钱不划算，实测里多工具比单`bash`贵两到四成，轮数一样。工具买到的是“失败有形状”，不是“跑得更快”。

下一章处理这套工具带来的新问题：它能读文件、能跑命令、能改文件，也就能删库、能读密钥、能把代码发到网上。一个能执行任意命令的程序，权限该给到哪一步。
