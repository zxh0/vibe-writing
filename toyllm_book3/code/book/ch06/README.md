# 第六章代码

* `stream.py`：最小的流式客户端。逐行读SSE，把碎片拼回完整回复，记下第一个字节、第一个词元、第一句正文的时刻。`--raw 8`只看前8行原始数据，`--tools`带上一个工具，`--cancel-after 12`在第12个chunk之后主动断开。
* `agent.py`：把第二章的聊天程序改成流式。和第三章同一套原生工具调用，只留一个`bash`，好把注意力放在流上。`--no-stream`是对照组，`--cut 20`模拟用户在第20个chunk按下Esc。
* `measure.py`：计时实验。四组不同长度的输入、两组不同长度的输出，每组跑两遍，结果写到`data/results.json`。
* `plots.py`：把`data/results.json`画成`images/ch06/timing.png`和`burst.png`（PEP 723，`uv run plots.py`）。
* `demo/`：和前几章一样的小项目，`stats.py`里`median`故意写错，留给Agent修。

`stream.py`不需要密钥以外的东西，随便在哪个目录跑：

```bash
python3 stream.py --raw 8 "用一句话说明什么是流式输出。"
python3 stream.py "用一句话说明什么是流式输出。"
python3 stream.py --tools "看看当前目录有什么文件"
```

`agent.py`要在工作目录里跑，它执行的是当前目录下的命令：

```bash
cp -r demo /tmp/demo6 && cd /tmp/demo6
python3 /path/to/agent.py "Run python3 test_stats.py and fix the failing test."
python3 /path/to/agent.py --no-stream "Run python3 test_stats.py and fix the failing test."
python3 /path/to/agent.py --cut 20 "Run python3 test_stats.py and fix the failing test."
```

计时实验要跑十几轮请求，每轮一两秒：

```bash
python3 measure.py 2      # 每个用例两遍
uv run plots.py
```

配置和前几章相同：

| 变量 | 含义 | 默认值 |
|------|------|--------|
| `OPENAI_BASE_URL` | 服务地址 | `https://api.deepseek.com` |
| `OPENAI_API_KEY` | API密钥 | 无 |
| `MODEL` | 模型名 | 无 |
| `MAX_TOKENS` | 每轮最多生成多少个词元 | 2048 |
| `PRICE_HIT`、`PRICE_MISS`、`PRICE_OUT` | 每百万词元的价格 | 0 |

关于`stream_options`：这一章的请求都显式带了`{"include_usage": true}`。实测DeepSeek不带这一项，最后一个chunk里也有`usage`；OpenAI的Chat Completions默认不带，要显式要。两家行为不一样，代码里开着它，两边都能拿到用量。
