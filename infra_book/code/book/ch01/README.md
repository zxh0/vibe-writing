# 第一章代码

* `ttft.py`：从外面量API的首token延迟和输出速度。对每种提示词长度发两次一模一样的流式请求，第一次缓存不命中，第二次命中。只用标准库，能连任何OpenAI兼容的接口。

配置都从环境变量读：

| 变量 | 含义 | 默认值 |
|------|------|--------|
| `OPENAI_BASE_URL` | 服务地址 | `https://api.deepseek.com` |
| `OPENAI_API_KEY` | API密钥 | 无，必填 |
| `MODEL` | 模型名 | 无，必填 |



## 已经跑过的

`待补#ch01-1`已经补上，数据来自一次真实的运行：

* 时间：2026年12月14日 11:08（北京时间），机器在国内的一条家庭宽带上
* 模型：`deepseek-flash`，服务端返回的版本是DeepSeek-V4.1-Flash
* 结果：`data/ttft.txt`（终端输出，正文原样引用）和`data/ttft.json`（每次请求的完整记录）

另外两份是不进正文的辅助数据：

* `data/rtt.txt`：对`/models`连测五次，量建连接和TLS握手的时间，用来把首token延迟里固定的那一块和prefill分开。
* `data/cache_probe.txt`和`data/cache_probe.py`：同一段提示词连发四次，看短提示词的缓存命中门槛。正文第七章引用了它的结论（一百多个token的提示词怎么重发都不命中，一千个token的从第二次起命中896个）。脚本用`OPENAI_API_KEY`，直接`python3 cache_probe.py`就能重跑。

三个口径，写正文时注意过：

* `deepseek-flash`默认开思考模式，`MAX_TOKENS = 200`在十次请求里全部用满，`ttft.json`里每次的`reasoning_tokens`都是200，也就是全部是思考的token，回答还没开始。表里的首token是第一个思考token，输出速度量的是思考的速度。
* 每种长度只测一次，单次运行的数字会抖，正文只讲趋势。
* 第二章的抓包用的是同一个模型，两个数字可以对起来看。



## 待写（不需要跑，由我补）

* 全景图：现在是代码块里的文本示意，以后画成`draw/ch01.drawio`。
