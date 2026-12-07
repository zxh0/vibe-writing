# 第三章代码

* `agent.py`：把第一章的`<bash>`标签换成正式的工具调用。请求里带`tools`，回复里读`tool_calls`，结果用`role: "tool"`的消息回去。只用标准库。
* `tool_tokens.py`：用Qwen3的分词器重演一次带工具的对话模板，看工具定义被拼到提示词的哪里、一次调用切成哪些token、工具结果回去时是什么角色。依赖`transformers`，用`uv run`运行。
* `errors.py`：五组探针，试id对不上、缺结果、漏`reasoning_content`、不存在的工具名、半截JSON这几种情况，打印服务器的反应和模型的下一条回复。
* `demo/`：和前两章一样的小项目。

`agent.py`的配置和前两章相同，都从环境变量读：

| 变量 | 含义 | 默认值 |
|------|------|--------|
| `OPENAI_BASE_URL` | 服务地址 | `https://api.deepseek.com` |
| `OPENAI_API_KEY` | API密钥 | 无 |
| `MODEL` | 模型名，可以用`/models`接口查 | 无 |
| `MAX_TOKENS` | 每轮最多生成多少个token | 4096 |
| `TRACE` | 设成1时打印每一轮的请求和响应正文 | 不打印 |
| `PRICE_HIT`、`PRICE_MISS`、`PRICE_OUT` | 每百万token的价格 | 0 |

在`demo/`的副本里跑：

```bash
cp -r demo /tmp/demo3 && cd /tmp/demo3
TASK="Run python3 test_stats.py and fix the failing test."
TRACE=1 python3 /path/to/agent.py "$TASK"
```

密钥和价格可以放在`code/book/.env`里，跑之前加载一次：

```bash
cd code/book && set -a && . ./.env && set +a
```

平常时段的价格是`PRICE_HIT=0.003 PRICE_MISS=0.15 PRICE_OUT=0.6`，高峰翻倍。

`tool_tokens.py`要下载分词器，国内网络先设镜像：

```bash
export HF_ENDPOINT=https://hf-mirror.com
uv run tool_tokens.py
```

想看参数被截断的样子，把`MAX_TOKENS`设成80左右。这时候`finish_reason`是`length`，`tool_calls`里的参数可能只写了一半，`agent.py`会整条作废、重新问一遍，不会执行半截命令。
