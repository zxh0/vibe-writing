# 《DeepSeek-V3/R1推理系统概览》摘录

《Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview》，DeepSeek开源周（2025年2月）资料：
<https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md>

读于2026年12月15日，经GitHub的contents接口取回（`raw.githubusercontent.com`被本机代理拒绝）。Github上这份文件的英文是原话，下面是正文第一章、第五章用到的段落，按80列重排过。

## 部署单元

```text
Prefilling Phase [Routed Expert EP32, MLA/Shared Expert DP32]:
Each deployment unit spans 4 nodes with 32 redundant routed experts,
where each GPU handles 9 routed experts and 1 shared expert.

Decoding Phase [Routed Expert EP144, MLA/Shared Expert DP144]:
Each deployment unit spans 18 nodes with 32 redundant routed experts,
where each GPU manages 2 routed experts and 1 shared expert.
```

## 白天和夜里

```text
Additionally, due to high service load during the day and low load at night,
we implemented a mechanism to deploy inference services across all nodes
during peak daytime hours. During low-load nighttime periods, we reduce
inference nodes and allocate resources to research and training.

Over the past 24 hours (UTC+8 02/27/2025 12:00 PM to 02/28/2025 12:00 PM),
the combined peak node occupancy for V3 and R1 inference services reached
278, with an average occupancy of 226.75 nodes (each node contains 8 H800
GPUs). Assuming the leasing cost of one H800 GPU is 2 dollars per hour, the
total daily cost amounts to 87,072 dollars.
```

## 一天的流量和收益

```text
Within the 24-hour statistical period (UTC+8 02/27/2025 12:00 PM to
02/28/2025 12:00 PM), V3 and R1:

- Total input tokens: 608B, of which 342B tokens (56.3%) hit the on-disk
  KV cache.
- Total output tokens: 168B. The average output speed was 20-22 tokens per
  second, and the average kvcache length per output token was 4,989 tokens.
- Each H800 node delivers an average throughput of ~73.7k tokens/s input
  (including cache hits) during prefilling or ~14.8k tokens/s output during
  decoding.

The above statistics include all user requests from web, APP, and API. If all
tokens were billed at DeepSeek-R1's pricing, the total daily revenue would be
562,027 dollars, with a cost profit margin of 545%.
```

## 价格（括号里那条脚注）

```text
R1 Pricing: 0.14 dollars/M input tokens (cache hit),
0.55 dollars/M input tokens (cache miss), 2.19 dollars/M output tokens.
```

注：原文的美元金额在Markdown源码里带`$`，这里改写成“dollars”，免得公式检查误报；数字没有动。

## 实际收入为什么低

```text
However, our actual revenue is substantially lower for the following
reasons: DeepSeek-V3's pricing is significantly lower than R1, only a subset
of services are monetized (web and APP access remain free), nighttime
discounts are automatically applied during off-peak hours.
```
