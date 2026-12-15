# 第六章代码

* `ep_sim.py`：专家负载不均的模拟。256个路由专家、每个token选8个，专家的热度按对数正态分布给出并随时间漂移，比较固定放置、只重排、冗余专家、冗余但不更新四种放法，在32卡每卡9个槽位、144卡每卡2个槽位两种规模下的平均利用率。热度分布和漂移速度都是假设的，不对应真实的专家负载。只用标准库，随机数种子固定，输出是确定的。

```bash
cd infra_book/code/book/ch06
python3 ep_sim.py | tee data/ep_sim.txt
```

在一台2019款Intel MacBook Pro上大约要跑13秒。正文里的输出就是`data/ep_sim.txt`。改了脚本或参数就重跑，并把正文里的输出和引用的数字一起换掉。

正文里专家大小的账是手算的，用的是DeepSeek-V3的`config.json`（<https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json>）：`hidden_size`为7168，`moe_intermediate_size`为2048，61层里前3层是稠密层。



## 已补上的（2026年12月14日）

`#ch06-1`已补进正文。做法是把DeepEP仓库克隆下来，用`git show 1a0c8f6:README.md`取出2025年4月27日那一版README（V2之前），开头到Performance一节存在`data/deepep_readme_2025-04-27.md`。正文引用了两套kernel的说明，以及H800上普通kernel的瓶颈带宽和低延迟kernel的延迟。

这一章没有待补的项目了。



## EPLB复核（2026年12月15日）

EPLB的README重新取了一份，存成`data/eplb_readme_2026-12-15.md`。正文那一节的说法都对得上：冗余专家加启发式装卡、尽量把同组专家放在同一节点、分层和全局两种策略分别用于prefill（并行度较小）和decode（并行度较大）、负载预测不在仓库范围内而常用滑动平均。没有改正文。
