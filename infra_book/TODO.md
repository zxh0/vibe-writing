# TODO

全书未决事项与待办的记录处。定稿前删除本文件。

---

## 待写的新内容

| # | 事情 | 备注 |
|---|---|---|
| T1 | **训练和推理：一套还是两套基础设施。** 读者问：OpenAI、Anthropic一边提供API服务、一边研发下一代模型，是两套infra，还是一套共用？书里只零散碰到过，没有正面回答。打算在第九章“白天推理，夜里训练”前面加一节，暂名“一套还是两套” | 2026-12-14记录，见下面的细节 |

### T1 的细节

**书里已有的证据**（都已核对过）：

* 第九章：DeepSeek推理系统概览，白天全部节点做推理，夜里减少推理节点、拿去做研究和训练（唯一明确的“共用”证据）；“伸缩的代价”一节讲了切换成本（加载权重、前缀缓存丢失）。
* 第九章：Borg按优先级在同一批机器上腾挪任务（只用到摘要）。
* 第九章：OpenAI 2021年的7500节点Kubernetes是研究（训练）集群，不是API推理集群，算“有独立训练集群”的间接证据。
* 第十章：星际之门2025年9月23日的公告说，阿比林新增算力上“已启动早期训练与推理工作负载”。
* 第十章：OpenAI 2026年12月9日的能耗报告，统计不含训练，并说用的是租用而非自建的算力。
* 第八章：Anthropic同时用Trainium、GPU、TPU，但正文没有按训练和推理分开讲。

**动笔前要再查的**：

* OpenAI、Anthropic有没有公开说过训练和推理的算力怎么划分；
* Anthropic的几份算力公告（Google TPU、Project Rainier、Fluidstack）里，哪些写明了用于训练、哪些用于服务；
* 微软Fairwater的博客是否说明它跑训练还是推理。

**想写的要点**（多数是推断，写的时候要标明）：

* 大规模预训练要独占大集群几个月，对网络拓扑、故障恢复的要求和推理不同，多半是专门的集群；
* 推理集群有潮汐，闲时的算力可以拿去做研究、评测或小规模训练（DeepSeek明确这样做，OpenAI和Anthropic没见到公开说明）；
* 为什么很难完全共用：网络要求、作业时长、故障影响面、显存里的状态（权重、KV缓存）都不一样；
* 新园区在规划时兼顾两种用途，具体切分不公开。

---

## 待查待补（可以交给其他agent）

这一节列的是写作时没查到、或只查到间接来源的事。每一项写明了去哪里查、要带回什么、查到以后改哪里。

**给接手的agent**：先读`../CLAUDE.md`和本书的`CLAUDE.md`（尤其是“Facts and sources”和“Placeholders”两节）。规矩是：
* 只用一手来源（厂商官网、文档、论文、监管文件），查不到就照实写“没查到”，不要凭记忆补；
* 原文摘录存成`code/book/chNN/data/`下的Markdown，注明URL和读的日期；英文原文里有`$`的，放进`text`代码块，免得被公式检查误报；
* 改正文时，推断要标“按我的理解”，厂商一方的说法要标明是谁说的；
* 来源加进`chapters/appendix.md`，相应地更新`code/book/chNN/README.md`和本文件；
* 改完跑`python3 ../.claude/skills/check-prose/scripts/check.py .`和`check-formulas`，再用`awk '/^```/{c=!c;next} !c && /^[A-Za-z0-9`(]/' chapters/chNN_*.md`查段首，段首不能是英文、数字或代码。

### 一、正文里还空着的占位（必须补）

| # | 章 | 去哪里查 | 要带回什么 | 补到哪里 |
|---|---|---|---|---|
| #ch03-1 | 三 | Character.AI的推理优化博客，原URL `https://research.character.ai/optimizing-inference/` 已失效（本机代理也拒绝该域名）；可以在 `character.ai` 的博客或研究页上找，或用Wayback Machine找2024年6月的存档 | 博客标题“Optimizing AI Inference at Character.AI”和发表日期；多查询注意力、跨层共享KV缓存、局部注意力分别把KV缓存缩小了多少，缓存命中率，整体服务成本下降了多少倍 | `chapters/ch03_engine.md`里的占位；详见`code/book/ch03/README.md` |
| #ch08-1 | 八 | 美国商务部工业与安全局（BIS）的两份新闻稿：2022年10月7日关于先进计算和半导体出口管制的；2023年10月17日更新规则的。`bis.gov`本机时通时不通，也可以找《联邦公报》（federalregister.gov）上对应的规则 | 第一份：管制的对象和目的；第二份：用来划线的指标（总处理性能TPP、性能密度）及其阈值，以及想堵住的漏洞（比如A800/H800这类降规格的卡） | `chapters/ch08_hardware.md`“管制的细节”一节开头的占位；详见`code/book/ch08/README.md` |

### 二、正文已经写了，但来源是间接的或没读全（建议核对）

| # | 章 | 现状 | 去哪里查 | 查到以后 |
|---|---|---|---|---|
| V1 | 十一 | Google的定价页被代理拒绝，正文的定价比较里没有Gemini | `https://ai.google.dev/gemini-api/docs/pricing`，或Vertex AI的定价页 | 在“读懂定价表”各小节补上Gemini：输出和输入的倍数、缓存命中价、批处理折扣、长上下文（超过200K之类的分档）加价；本章小结一起改 |
| V2 | 七 | Google的缓存规则是从Google Cloud的Gemini平台页读的，`ai.google.dev`当时打不开 | `https://ai.google.dev/gemini-api/docs/caching` | 核对隐式缓存的折扣、最小token数、显式缓存的存储计费，和正文有出入就改 |
| V3 | 八 | Ironwood和Project Rainier的事实来自Google Cloud文档和Anthropic的公告，一手来源`blog.google`、`aboutamazon.com`被拒 | Google发布Ironwood的博客；亚马逊关于Project Rainier的文章 | 核对芯片数量、规格、上线时间 |
| V4 | 八 | 没找到英伟达官方的H20规格，正文没写具体数字 | 英伟达官网或可靠的官方渠道（数据手册、官方新闻稿） | 如果找到，在“管制的细节”一节用算力、显存带宽和容量说明它为什么适合decode；找不到就不动 |
| V5 | 九 | Borg（EuroSys 2015）和Jupiter Evolving（SIGCOMM 2022）只读了摘要 | research.google上的论文PDF | Borg：优先级、抢占、超额分配的具体做法，能加强“白天推理，夜里训练”和T1；Jupiter：核对正文引用的数字 |
| V6 | 一、六、七、九 | 早先引用的GitHub页面（DeepSeek推理系统概览、3FS的README、EPLB的README）当时没法复核，现在GitHub能打开了 | `github.com/deepseek-ai/open-infra-index`、`deepseek-ai/3FS`、`deepseek-ai/EPLB` | 逐条核对正文引用的数字和原话（节点数、token量、吞吐、成本、40GiB/s等） |
| V7 | 十 | Google Cloud的能耗博客没读；OpenAI 2026年12月9日报告的技术报告PDF没读，只读了介绍页 | `https://cloud.google.com/blog/products/infrastructure/measuring-the-environmental-impact-of-ai-inference`；`https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf` | PDF里如果有每次查询的token数、训练分摊的算法、测量边界的细节，可以加强“单次查询的能耗”一节 |
| V8 | 十三 | 蒸馏攻击是Anthropic一方的指控，没有查被点名的DeepSeek、Moonshot、MiniMax是否回应 | 三家公司的官方渠道 | 如有公开回应，在“蒸馏攻击”一节补一句，保持两边都有；没有就不动 |
| V9 | 六 | DeepSeek把decode从EP320缩到EP144，文档没解释，正文是推断 | DeepSeek后来的文档、论文或开源周资料 | 有官方解释就替换推断 |

### 三、要跑代码才能回答的（需要能访问DeepSeek API的机器）

| # | 章 | 问题 | 怎么做 | 补到哪里 |
|---|---|---|---|---|
| R1 | 七、一 | 短提示词的缓存门槛是多少；现在的缓存粒度是64还是128个token | 改`code/book/ch01/data/cache_probe.py`（顺便按O4挪到`code/book/ch01/`、改从环境变量读），在100到600个token之间多取几档，每档连发三次，看`prompt_cache_hit_tokens` | 第七章“默认开启的硬盘缓存”那段、第一章“再看命中”那段；数据存`code/book/ch01/data/` |

---

## 其他

| # | 事情 | 备注 |
|---|---|---|
| O1 | 后记 | 全书还没有 |
| O2 | 配图 | 没有`draw/`和`images/`；第一章的全景图还是代码块里的文字示意 |
| O3 | 封面 | 全书封面和13张章首图已在2026-12-14出图（`aigc/`，1600×900 WebP），站点脚本已接上封面；站点上`published`仍为空 |
| O4 | `code/book/ch01/data/cache_probe.py` | 脚本放在了`data/`下，接口地址和模型名写死；按约定应移到`code/book/ch01/`、从环境变量读 |
| O5 | 价格和档位出版前重核 | 第二、四、七、十一章的厂商价格、档位名、限流数字变化很快 |

### 封面设计（2026-12-14构思，待作者出图）

**总体思路**：借工业革命作比喻。这本书讲的是一座把电变成token的工厂；书名里的“拆解”，对应工业插画里的剖面图。全书封面画一座剖开的工厂，各章封面取工厂里的一个部件，风格统一。图交给Gemini画，16:9，出图后存成`aigc/front.png`和`aigc/chNN.png`（章节文件里已经引用了`../aigc/chNN.png`）。

**风格**：复古海报式扁平插画，色彩只用砖红、黄铜、炭灰、奶油白，发光的token用青蓝色点缀，是画面里唯一的冷色；线条干净，不要铜版画那样的密集排线；不画人，或者只画剪影。

**全书封面：剖开的Token工厂**

一座维多利亚时代的红砖工厂，正面剖开露出三层，从上到下对应全书的路线：

* 顶层（接入层）：小柜台窗口，信封形状的请求从这里送进来，旁边一台带指针的黄铜计数器（计费、限流）；
* 中层（推理）：皮带和齿轮带动的纺织机，把发光的丝线织成小方块（token），方块落到传送带上，送出工厂；
* 底层（硬件、机房、电力）：锅炉和蒸汽机，炉火通红，管道往上供能；
* 屋顶：高烟囱，冒出的蒸汽在空中散成小方块。

左侧或上方留白放书名。Gemini提示词：

```text
A 16:9 book cover illustration in a clean vintage poster style, flat
shapes, limited palette of brick red, brass gold, charcoal and cream,
with glowing cyan as the only accent color.

A single Victorian red-brick factory shown as a cutaway cross-section,
revealing three floors. Top floor: a small service window where paper
envelopes (requests) are passed in, next to a brass counter with a
dial. Middle floor: belt-driven loom machines with gears weaving
glowing cyan threads into small glowing cubes (tokens), which travel
out of the building on a conveyor belt. Ground floor: a steam boiler
with a warm orange fire, pipes rising to power the machines above.
A tall chimney releases steam that drifts into the sky as tiny
glowing cubes.

Simple composition, generous empty space on the left for a title,
no clutter, no people. Title text at upper left in bold vintage serif:
"Inside the LLM API", smaller subtitle below:
"The Infrastructure Behind Every Token".
```

如果Gemini把文字画坏，删掉最后两句只留白，书名后期自己加。

备选（推荐方案不满意时再试）：蒸汽机车开过铁路高架桥，车厢里装满发光的方块，背景是工厂和烟囱（最简单、有动感，但和分层结构对应得不紧）；或者一台华丽的黄铜机器掀开后盖，露出层层齿轮，一只手拿放大镜在看（最贴“拆解”，但偏静）。

**各章封面**（同一风格，每章一个场景，都可以带几个发光的青蓝色方块作为全书的线索）：

| 章 | 主题 | 场景 | 对应关系 |
|---|---|---|---|
| ch01 | 一个请求的旅程 | 蒸汽机车驶出车站，铁轨伸向远处的工厂 | 跟着一个请求出发 |
| ch02 | 接入层 | 车站检票口，旋转闸门，墙上挂着带指针的计数表 | 鉴权、限流、计费 |
| ch03 | 推理引擎 | 一台纺织机全速运转，几十根丝线同时织进同一匹布 | 一台机器同时服务很多请求（拼批） |
| ch04 | 路由与调度 | 铁路道岔和信号塔，几列火车被扳向不同的轨道 | 把请求送到哪台机器 |
| ch05 | PD分离 | 两个相邻的车间：左边纺纱，右边织布，中间用传送带相连 | prefill和decode分开做 |
| ch06 | 专家并行 | 邮件分拣房，一排标着不同编号的格子，信件被分到各个格子再汇总 | dispatch和combine |
| ch07 | KV缓存存储 | 货栈仓库，高高的货架上码着贴了标签的木箱 | 把算好的前缀存起来再取 |
| ch08 | 硬件 | 机床车间，一台车床正在加工黄铜零件 | 芯片 |
| ch09 | 网络与集群 | 电报局，墙上一大片电报线和接线板 | 机器之间的网络 |
| ch10 | 机房与电力 | 锅炉房或发电站，巨大的锅炉和冷却水塔 | 电和热 |
| ch11 | 成本 | 账房，桌上一本摊开的账簿、算盘或手摇计算器和一摞方块 | 一个token的账 |
| ch12 | 可靠性 | 锅炉上的压力表和安全阀，指针接近红线 | 过载和故障 |
| ch13 | 安全与合规 | 工厂大门的门卫室和检查站，栏杆、登记簿 | 安全检查和数据保留 |

出图时，每章的提示词可以沿用全书封面提示词的第一段（风格和配色），只替换第二段的场景描述，并去掉书名那句。

