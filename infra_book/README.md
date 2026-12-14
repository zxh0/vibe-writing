# 拆解大模型API

Inside the LLM API: The Infrastructure Behind Every Token

> 初稿：十三章都已有初稿，书名待定。工作草稿，随讨论随时改。

## 想法

每天都在调OpenAI、Claude、DeepSeek、Gemini的API，发一个HTTP请求，过一会儿token一个接一个流回来，按百万token计费。用起来很简单，可这个请求背后到底经过了什么：落到了哪台机器，和谁拼成一批，提示词的KV缓存存在哪里，为什么输出比输入贵好几倍，为什么缓存命中只收一成的钱，为什么Batch API能打五折，这些都看不见。

这些厂商大多不开源，但公开的资料其实不少，只是很零散：DeepSeek在Open Infra Week开源了推理和存储的核心组件，还公布过线上推理系统一天的成本账；Kimi发表了Mooncake论文；Anthropic和OpenAI写过几次详细的事故复盘；Google有大量关于TPU、数据中心网络和集群调度的论文；定价页面本身也是基础设施成本的投影。这本书把这些资料拼起来，沿着一次API请求走过的路，把LLM服务的基础设施从上到下拆一遍。

## 和其他几本的关系

工作区里几本书正好各管一层，这一本补上中间那层：

* [《自己动手写LLM推理引擎》](../toyllm_book1/)讲**一台机器**怎么把模型跑起来；
* 这本书讲**成千上万台机器**怎么把模型变成一个按token收费、7×24小时在线的服务；
* [GPU学习笔记](../xpu_book1/)和[从零设计TPU](../xpu_book2/)讲底下的**芯片**。

这本书不要求读过其他几本。读过第一本的人，看continuous batching、KV缓存和投机解码会更有体会；读过两本xpu的人，看硬件和网络那几章会更快。

## 写作原则

* **沿着请求走。** 全书的主线是一次API请求的旅程：接入层、调度层、推理集群、存储、硬件和机房，最后是贯穿始终的成本、可靠性和安全。每章讲一层，开头先说请求走到这里时遇到了什么问题。
* **每章一个锚。** 每章以一份具体的公开资料为锚，可以是一篇事故复盘、一篇论文、一个开源仓库或者一张定价表，先讲清它说了什么，再往外展开。
* **区分事实和推断。** 正文明确标注哪些是厂商官方公开的，哪些来自论文和开源实现，哪些是从定价、延迟等外部现象反推的。闭源厂商的内部细节，宁可说“不知道”，不编。
* **数字要能溯源。** 书里出现的吞吐、节点数、成本、价格都注明出处和时间。这个领域变化很快，数字必须带日期。
* **算账。** 能估算的就估算：一张卡一秒能出多少token，一百万token要花多少钱，缓存命中省了多少算力。让读者能自己从定价表倒推成本。
* **从现象出发。** 很多问题可以从用户看得到的现象讲起：首token延迟和后续token速度为什么不一样，长上下文为什么更贵，为什么高峰期会报429或者529，为什么同一个模型偶尔“变笨”。
* **开源实现作对照。** 闭源厂商的做法看不到，就用vLLM、SGLang、NVIDIA Dynamo、llm-d、Mooncake这些开源系统对照，说明同一个问题的一种可行解法。条件允许时在小规模上实测。
* **文风照着第一本写。** 行文以《自己动手写LLM推理引擎》为准：第一人称，平实口语，从具体的例子和算账讲起；章标题写成“中文（English）”，开头先接上一章、再说本章路线，结尾有本章小结。
* **正文用Markdown，配图用drawio。** 和工作区其他几本保持一致。

## 初步章节

1. 一次API请求的旅程：全景图，以及公开资料的地图
2. 接入层：SSE流式输出、按token限流、计费和多云分发
3. 推理引擎回顾：continuous batching、PagedAttention、前缀缓存、投机解码
4. 调度与路由：缓存感知路由、优先级分层、Batch API、异构硬件
5. PD分离：从DistServe、Splitwise到Mooncake和DeepSeek的部署
6. MoE与专家并行：DeepEP、EPLB，一个模型怎么变成一个分布式系统
7. KV缓存的分级存储：从HBM到内存、SSD和3FS，以及Prompt Caching的定价
8. 硬件：GPU、TPU、Trainium，为什么要混用，混用的代价是什么
9. 网络与集群：NVLink、InfiniBand、ICI，Kubernetes和Borg
10. 机房与电力：从兆瓦到吉瓦，单次查询的能耗
11. 成本账：从DeepSeek公布的“545%”读懂定价表
12. 可靠性：从OpenAI和Anthropic的事故复盘看系统
13. 安全与合规：安全分类器、数据保留和地域驻留

附录：公开资料索引，按厂商和可信度分级。

## 主要公开资料（待补全）

* **DeepSeek：** Open Infra Week开源的FlashMLA、DeepEP、DeepGEMM、DualPipe、EPLB、3FS，以及《DeepSeek-V3/R1推理系统概览》
* **Kimi：** Mooncake论文和开源仓库
* **Anthropic：** 2025年9月的质量下降事故复盘，Prompt Caching和Priority Tier文档，与AWS（Trainium）和Google（TPU）的算力合作公告
* **OpenAI：** Kubernetes扩展到7500节点的博客，2024年12月11日的故障复盘，PostgreSQL扩展的博客，Batch API和Priority processing文档
* **Google：** TPU历代论文，Jupiter网络和光交换论文，Borg论文，Gemini单次查询能耗测算
* **学术和开源：** Orca、vLLM（PagedAttention）、SGLang（RadixAttention）、Sarathi-Serve、DistServe、Splitwise、NVIDIA Dynamo、llm-d
* **其他：** Character.AI关于推理优化的博客

## 文档索引

* README.md：本文件，想法和写作原则
* [outline.md](outline.md)：大纲，分五部分共13章，另有一个附录，末尾有篇幅配额表
* [chapters/](chapters/)：各章正文，每章一个文件；目前都还只是框子，只有标题、锚资料和要点
* research.md：同类资料调研，以及本书的定位（待写）
