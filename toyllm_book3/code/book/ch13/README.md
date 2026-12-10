# 第十三章：检索

本章不设`demo`。实验对象是前十二章的全部Python代码，共86个文件；两个文件的项目没有检索可言。语料由`corpus.ROOT`指定，默认是`code/book/`，本章自己的目录自动排除。

## 代码

* `corpus.py`：把文件切成块，建一个TF-IDF词袋索引。`chunk_file()`只认行，顶层的`def`、`class`和装饰器行起新块，一块最多六十行；`tokenize()`拆驼峰、下划线，中文切二元组。
* `queries.py`：八道题，每题带答案文件、关键字和`judge()`。`chunk`字段是含答案的那段原文，用来量块召回。
* `agent.py`：三种找法的共用外壳。`run_rag(k)`检索后一次问完；`run_search()`给`grep`、`glob`、`read_file`；`run_map()`把repo map放进系统提示词，只给`read_file`。
* `repomap.py`：用`ast`扫一遍仓库，一个文件一行：路径、被import次数、docstring首行、函数签名、类和方法、常量字面值。预算12,000字符。
* `retrieval.py`：不请模型，只量检索。切块大小、建索引时间、查询时间、答案文件和第几块、答案块排第几。
* `bench.py`：六种配置乘八道题：`rag1`、`rag3`、`rag`（k=5）、`rag10`、`search`、`map`。
* `stuff.py`：把整份语料塞进一次请求，作为“不检索”的对照。`MAX_TOKENS`控制输出额度。
* `plots.py`：把`data/`里的结果画成`images/ch13/`下的两张图（PEP 723，`uv run plots.py`）。

## 实验

* `retrieval.py`：索引和召回。写`data/retrieval.json`和`retrieval.txt`。
* `bench.py`：第一遍六种配置，写`results.json`和`results.txt`；第二遍只跑`rag,search,map`三种主办法，结果另存为`results2.json`和`results2.txt`。
* `stuff.py`：输出额度三千词元跑一遍，存`stuff3k.json`；额度八千再跑一遍，存`stuff.json`。
* `plots.py`：`tradeoff.png`（每种办法每问多少输入词元）、`recall.png`（k从1到10，块召回和答题命中）。

## 跑法

```
python3 retrieval.py        # 八道题的检索质量，写 data/retrieval.*
python3 bench.py            # 六种配置乘八道题，写 data/results.*
python3 bench.py --modes rag,search,map   # 只跑三种主办法
MAX_TOKENS=8000 python3 stuff.py          # 整份语料塞进一次请求
uv run plots.py             # 两张数据图
```

单独问一题：

```
python3 agent.py --mode search "MAX_LINE_CHARS是多少？"
python3 agent.py --mode rag "MAX_LINE_CHARS是多少？"
python3 agent.py --mode map "MAX_LINE_CHARS是多少？"
```

## 账

三种办法记同一份账：答案、轮数、输入/输出词元、命中缓存与未命中、花费、用时，以及每次工具调用的名字和参数。价格和第十二章一样：命中0.003、未命中0.15、输出0.6，单位是美元每百万词元。`input`是各轮`prompt_tokens`相加，不是最后一轮的大小。

`data/results.json`里留着每条答案的原文。写章节时从同一份文件里抄，不跨运行拼；`seconds`会抖，命中与否不抖。
