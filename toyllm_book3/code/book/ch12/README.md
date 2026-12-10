# 第十二章：上下文工程

本章不设`demo`。实验对象是一段会变长的对话历史，不是被改的项目；工作区那份小工程是从第十一章抄来的，用来让任务真的跑起来。

## 代码

* `agent.py`：带上下文管理的Agent。四种策略靠`--policy`选：`none`（不整理）、`crop`（裁剪旧的工具结果）、`compact`（超过阈值就压缩前面的对话）、`compact+note`（压缩时把笔记重新挂到末尾）、`compact+append`（笔记追加进历史）。
* `context.py`：裁剪、压缩、笔记的纯函数。切点只能落在assistant或user上，这条规矩在这里。
* `memory.py`：第十一章的项目记忆，原样搬过来。
* `workspace/`：被改的小工程，带`Makefile`、`docs/api.md`、`tests/`。

## 实验

* `bench.py`：同一件活儿（一次加三个函数），四种策略各跑两遍，看轮数、峰值、缓存命中、花费、过关。
* `grow.py`：一个五段的长任务，不整理上下文，看每轮重发多少、累计多少。
* `plan.py`：只换笔记的位置（挂在末尾不入历史 / 追加进历史），各跑两遍，量缓存命中率。
* `cache.py`：四个探针，重复、末尾追加、改中间、改开头，看前缀缓存从哪里断。
* `needle.py`：一句话埋在六千、三万、十二万词元的材料里的三个位置，看它还找不找得到。
* `summarydemo.py`：跑六轮真活儿再压缩一次，把摘要原文存下来，逐条查任务里的硬规矩还在不在。
* `plots.py`：把`data/`里的结果画成`images/ch12/`下的四张图（PEP 723，`uv run plots.py`）。

## 跑法

```
python3 bench.py            # 八次运行，写 data/results.json 和 results.txt
python3 grow.py             # 一次长任务，写 data/grow.json 和 grow.txt
python3 plan.py             # 四次运行，写 data/plan.json 和 plan.txt
python3 cache.py            # 六个探针，写 data/cache.json 和 cache.txt
python3 needle.py           # 九次请求，写 data/needle.json 和 needle.txt
python3 summarydemo.py      # 一次压缩，写 data/summary.txt
uv run plots.py             # 四张数据图
```

单独跑一个任务：

```
cd workspace && python3 ../agent.py --policy compact --window 4000 "给 stats.py 加一个 mode 函数"
```
