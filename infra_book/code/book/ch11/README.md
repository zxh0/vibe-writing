# 第十一章代码

* `cost.py`：只做算术，只用标准库。第一部分按DeepSeek推理系统概览的token量和R1的价格，重算理论收入和545%的成本利润率，看收入来自哪里；第二部分用概览给的每节点吞吐，反推prefill和decode各用了多少节点，把成本拆到输入和输出上；第三部分是一个计算器，按每卡每小时的价格、每秒的token数和利用率，算每百万token的成本。

```bash
cd infra_book/code/book/ch11
python3 cost.py | tee data/cost.txt
python3 cost.py 2.0 1850 0.5     # 只算一个组合
```

正文里的三段输出就是`data/cost.txt`。脚本里的数字都来自概览（统计窗口为北京时间2025年2月27日中午到28日中午），只有计算器表格里的吞吐和利用率是随手挑的几档。

正文里的价格来自2026年12月12日读的Anthropic定价页和OpenAI定价页（`developers.openai.com/api/docs/pricing.md`）。Google的定价页（`docs.cloud.google.com`）那天被本机代理拒绝，所以正文没有放Gemini的价格。价格变动很快，出版前请重新核对。

这一章没有待补的项目。
