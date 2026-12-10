# 第十一章代码

* `memory.py`：项目记忆的发现与拼装。从仓库根找到当前目录，每层取一份，从根往下拼，拼到字节预算为止。`--files`只列用了哪几个文件，`--budget`改预算。
* `agent.py`：循环。工具和第十章一样，多了两件事：启动时把记忆拼进系统提示词；每轮消息边跑边追加进一个 jsonl，退出以后还能接上。
* `sessions.py`：会话的存档与恢复。三种“历史不合法”的请求各发一次，把原始报错抄下来；再跑一遍中断后接着干和换个进程从头问的对比；输出在`data/sessions.txt`、`data/resume.json`。
* `bench.py`：同一个任务四组各三遍：不给记忆、给短记忆、给一份把规矩埋在末尾的长记忆、给一份过期记忆；结果在`data/results.json`、`data/results.txt`。
* `count.py`：同一份提示词加不同长度的记忆，各发一次请求读`prompt_tokens`；结果在`data/counts.json`。
* `plots.py`：把`data/counts.json`和`data/results.json`画成`images/ch11/cost.png`、`runs.png`（PEP 723，`uv run plots.py`）。
* `workspace/`：那个小工程，`stats.py` 加 `tests/`、`Makefile`、`docs/api.md`、`AGENTS.md`，也是这一章的 demo。
* `AGENTS.long.md`、`AGENTS.stale.md`：`bench.py` 用的两份记忆变体，长的那份把关键规矩放在末尾，过期的那份说测试在根目录。

`agent.py` 在工作目录里跑，它执行的是当前目录下的命令。先拷一份工程：

```bash
cp -r workspace /tmp/ws11 && cd /tmp/ws11
git init -q && git add -A && git -c user.email=a@b -c user.name=a commit -qm init
python3 /path/to/agent.py "给 stats.py 加一个 mode 函数"
python3 /path/to/agent.py --no-memory "同样的任务"
```

会话存到哪儿由`--session`定，恢复用`--resume`：

```bash
python3 /path/to/agent.py --session data/s.jsonl "先看一眼 stats.py，告诉我怎么跑检查"
python3 /path/to/agent.py --session data/s.jsonl --resume data/s.jsonl "好，按你说的加 mode"
```

量数据的三个脚本各跑一遍，结果写进`data/`：

```bash
python3 count.py
python3 bench.py
python3 sessions.py
uv run plots.py
```
