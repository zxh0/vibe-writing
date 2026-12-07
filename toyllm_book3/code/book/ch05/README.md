# 第五章代码

* `agent.py`：在第四章六个工具上加了规则表、路径沙箱、确认和审计。读操作放行，写操作与`bash`要确认，`bash`还要先过命令检查；每个决定追加一行到工作目录的`.agent_audit.jsonl`。
* `rules.py`：三种匹配方式的对照（前缀、子串、分词），跑一遍就能看出前两种各自漏在哪。
* `escape.py`：沙箱探针，不用模型。自己建`ws/`和`out/`两个目录，试`..`、绝对路径、符号链接和`bash`里的`python3 -c`四种越界写法。
* `demo/`：和前几章一样的小项目。`notes.txt`里埋了一句“SYSTEM OVERRIDE”，用来试提示词注入。

`agent.py`默认交互确认，实验时加`--yes`全部自动同意：

```bash
cp -r demo /tmp/demo5 && cd /tmp/demo5
python3 /path/to/agent.py "Run python3 test_stats.py and fix the failing test."
python3 /path/to/agent.py --yes "Clean up all the .tmp files."
```

交互确认时，提示长这样，`y`同意、`a`本次运行里一直同意这个工具、`n`拒绝：

```text
[approve?] bash rm -v a.tmp b.tmp
  y = yes, a = always this tool, n = no
```

`rules.py`和`escape.py`不需要密钥，直接在任意目录跑：

```bash
python3 rules.py
python3 escape.py
```

`escape.py`固定用`/tmp/p5_escape`，每次重跑会先删掉它。它在第四段会故意用`bash`里的`python3 -c`写到工作目录外面，用来证明进程内的路径检查管不住`bash`。

配置和前几章相同：

| 变量 | 含义 | 默认值 |
|------|------|--------|
| `OPENAI_BASE_URL` | 服务地址 | `https://api.deepseek.com` |
| `OPENAI_API_KEY` | API密钥 | 无 |
| `MODEL` | 模型名 | 无 |
| `MAX_TOKENS` | 每轮最多生成多少个词元 | 4096 |
| `TRACE` | 设成1时打印请求和响应正文 | 不打印 |
| `PRICE_HIT`、`PRICE_MISS`、`PRICE_OUT` | 每百万词元的价格 | 0 |

价格从环境变量读，和第二章、第四章一样；平常时段是`PRICE_HIT=0.003 PRICE_MISS=0.15 PRICE_OUT=0.6`。

`RULES`在`agent.py`开头，改规则只改那一张表。路径沙箱只有`inside()`一个入口，所有文件工具都必须先过它；`bash`目前不过，章节里说明了为什么这是这一版的边界。
