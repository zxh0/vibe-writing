# 第二章代码

* `agent.py`：在第一章的基础上，加了打印原始请求和响应的开关、停止原因检查、每轮的token用量和总花费。只用标准库。
* `chat_template.py`：用Qwen3的分词器重演对话模板，看消息列表怎样变成一段文本、再切成token。依赖`transformers`，用`uv run`运行。
* `demo/`：和第一章一样的小项目。

`agent.py`的配置都从环境变量读：

| 变量 | 含义 | 默认值 |
|------|------|--------|
| `OPENAI_BASE_URL` | 服务地址 | `https://api.deepseek.com` |
| `OPENAI_API_KEY` | API密钥 | 无 |
| `MODEL` | 模型名，可以用`/models`接口查 | 无 |
| `MAX_TOKENS` | 每轮最多生成多少个token | 4096 |
| `TRACE` | 设成1时打印每一轮的请求和响应正文 | 不打印 |
| `PRICE_HIT`、`PRICE_MISS`、`PRICE_OUT` | 每百万token的价格：输入命中缓存、输入未命中缓存、输出 | 0 |

运行方法和第一章一样，在`demo/`的副本里跑：

```bash
cp -r demo /tmp/demo2 && cd /tmp/demo2
TASK="Run python3 test_stats.py and fix the failing test."
TRACE=1 python3 /path/to/agent.py "$TASK"
```

密钥和价格可以放在`code/book/.env`里（这个文件被`.gitignore`挡住，不会提交），跑之前加载一次：

```bash
cd code/book && set -a && . ./.env && set +a
```

`.env`里现在是这三行：

```text
OPENAI_BASE_URL=https://api.deepseek.com
OPENAI_API_KEY=sk-...
MODEL=deepseek-flash
```

价格不写进`.env`，因为要按当时段手动挑：平峰`PRICE_HIT=0.003 PRICE_MISS=0.15 PRICE_OUT=0.6`，高峰翻倍。忘了设也能跑，只是`cost`打印成0。

想看截断的效果，把`MAX_TOKENS`设成20左右。注意这个值连一条完整命令都装不下，跑到后面会在“被截断”和“重发”之间打转，不是可用的配置。
