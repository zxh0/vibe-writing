# 拆解大模型API

<BookSubtitle book="infra" />

::: warning 初稿
书名待定。十三章都已有初稿，还会随讨论继续修改。源文件在仓库的
[infra_book/](https://github.com/zxh0/vibe-writing/tree/main/infra_book) 下，详细大纲见
[outline.md](https://github.com/zxh0/vibe-writing/blob/main/infra_book/outline.md)。
:::

![拆解大模型API](/infra/cover.webp)

## 这本书想做什么

每天都在调OpenAI、Claude、DeepSeek、Gemini的API，发一个HTTP请求，过一会儿token一个接一个流回来，按百万token计费。用起来很简单，可这个请求背后到底经过了什么：落到了哪台机器，和谁拼成一批，提示词的KV缓存存在哪里，为什么输出比输入贵好几倍，为什么缓存命中只收一成的钱，这些都看不见。

这些厂商大多不开源，但公开的资料其实不少，只是很零散：DeepSeek开源的推理和存储组件和公布的成本账，Kimi的Mooncake论文，Anthropic和OpenAI的事故复盘，Google关于TPU、数据中心网络和集群调度的论文，还有定价页面本身。这本书把这些资料拼起来，沿着一次API请求走过的路，从接入层、调度、PD分离、KV缓存一直拆到芯片、机房和成本账。

工作区里几本书正好各管一层：《自己动手写LLM推理引擎》讲一台机器怎么把模型跑起来，《GPU学习笔记》和《从零设计TPU》讲底下的芯片，这一本补上中间那层：成千上万台机器怎么把模型变成一个按token收费、7×24小时在线的服务。

## 目录

<BookToc book="infra" />
