# 各家的协议与适配层（API Protocols）

![cover](../aigc/ch07.png)

前六章的代码只认一套协议。这一章看看另外两家长什么样，再写一层把差别挡在外面。

## 三套主流协议

OpenAI的Chat Completions和Responses，Anthropic的Messages。

## 逐项对比

system放在哪、内容是字符串还是分块、工具调用和结果的格式、流式事件的种类、结束原因。

## 有状态还是无状态

Responses可以由服务器保存对话，另外两套每次都要发全量。各有什么好处。

## 思考

思考内容怎么返回、要不要发回去、怎么计费、和工具调用怎么交错。

## 本地模型

llama.cpp、Ollama、vLLM都提供OpenAI兼容的接口。“兼容”到底兼容到什么程度，实测一张表。

## 薄适配层

内部统一成一套消息、工具和事件，让Agent的其余部分不关心底下是哪家的模型。

## 出错了怎么办

限流、超时、服务器过载。哪些错误可以重试，退避怎么算。

## 代码实现

## 代码效果

## 对照

Claude Code只说Messages，Codex只说Responses，Pi自己做了一层pi-ai。网关（OpenRouter、LiteLLM）在中间做翻译。

## 本章小结
