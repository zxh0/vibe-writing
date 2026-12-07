# 第四章代码

* `agent.py`：把第三章的单个`bash`换成一整套工具：`read_file`、`write_file`、`edit`、`bash`、`glob`、`grep`。循环没变，变的是工具表和分派。只用标准库，`grep`调外部命令`rg`。
* `tool_cost.py`：量工具定义占多少词元。同一段对话分别带0到6个工具各发一次请求，读`usage.prompt_tokens`。
* `plots.py`：把`tool_cost.py`的数字画成柱状图（`images/ch04/cost.png`），PEP 723，用`uv run`跑。
* `demo/`：和前几章一样的小项目。

`grep`工具依赖[ripgrep](https://github.com/BurntSushi/ripgrep)：

```bash
# macOS
brew install ripgrep
# 或者下载预编译包，解压后把 rg 放进 PATH
```

没装`rg`时，`grep`工具会返回一句错误，让模型改用`bash`里的`grep`，不会让程序崩。

`agent.py`的配置和前几章相同，都从环境变量读：

| 变量 | 含义 | 默认值 |
|------|------|--------|
| `OPENAI_BASE_URL` | 服务地址 | `https://api.deepseek.com` |
| `OPENAI_API_KEY` | API密钥 | 无 |
| `MODEL` | 模型名，可以用`/models`接口查 | 无 |
| `MAX_TOKENS` | 每轮最多生成多少个词元 | 4096 |
| `TRACE` | 设成1时打印每一轮的请求和响应正文 | 不打印 |
| `PRICE_HIT`、`PRICE_MISS`、`PRICE_OUT` | 每百万词元的价格 | 0 |

在`demo/`的副本里跑：

```bash
cp -r demo /tmp/demo4 && cd /tmp/demo4
TASK="Run python3 test_stats.py and fix the failing test."
TRACE=1 python3 /path/to/agent.py "$TASK"
```

密钥和价格可以放在`code/book/.env`里，跑之前加载一次：

```bash
cd code/book && set -a && . ./.env && set +a
```

平常时段的价格是`PRICE_HIT=0.003 PRICE_MISS=0.15 PRICE_OUT=0.6`，高峰翻倍。

几个上限写在`agent.py`开头，改的时候一起改：读文件一次2000行、单行2000字符、命令输出头8000尾4000、搜索200条、找文件100个。
