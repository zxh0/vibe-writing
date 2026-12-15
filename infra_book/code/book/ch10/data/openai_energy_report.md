# OpenAI《Inference Water and Energy Use》摘录

Steven Chun, Robert Donnelly, Ali Mohammad, Renaud Gaubert，OpenAI，2026年12月9日。

* 原文PDF：<https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf>
* 读于2026年12月15日。PDF用`uv run --no-project --with pypdf`抽的文本，下面按小节摘，正文第十章“怎么和其他估算对比”一节引用。

## 摘要

```text
In July 2026, median electricity use was 0.33 watt-hours per query, and median
onsite water consumption was 0.002 milliliters per query. To derive these
estimates, we sampled 0.1% of queries, including text, image, and audio
requests, and traced each query to the servers that processed its inference
requests. We combined hourly GPU energy measurements with data center records
from three cloud providers covering more than a quarter of OpenAI's inference
capacity.
...
We estimate that generating the electricity to serve a query consumed a median
of 0.91 milliliters of water and produced a median of 0.15 grams of CO2-
equivalent emissions.
```

## 算进去的范围

```text
Our accounting includes not only accelerator (e.g., GPU) energy but also CPUs,
memory, networking, cooling, electrical losses, and idle or unavailable
capacity required to operate inference at scale.
```

## 租户，不是业主

```text
ChatGPT and Codex run on OpenAI's inference fleet: data centers around the
world filled with specialized chips (accelerators) that serve OpenAI models.
OpenAI does not own these data centers. We're tenants in data centers operated
by cloud service providers (CSPs), which operate the infrastructure and,
relevant for our purposes, own the energy and water data. We are grateful to
Google Cloud, Azure, and CoreWeave, whose willingness to share their data has
enabled this work.
```

## 样本

```text
We sample 0.1% of all ChatGPT and Codex queries made during July 2026.
...
Our energy and water dataset covers over 27% of our inference fleet capacity
and includes data from three of our major CSPs.
```

## 不含API流量

```text
We exclude API traffic, as it lacks a conception of a user query and thus is
unlike user-facing traffic in ChatGPT and Codex.
```

## 预训练摊销

```text
For this pretraining run, we estimate that as of October 7th, 2026, the
amortized per-query energy use is 2.43 Wh. This model was trained in a
closed-loop data center and consumed functionally zero water during its
training. Since pretraining is a one-time use of energy that is amortized
against all queries served during its lifetime — and since the model is still
active — this number will keep decreasing the longer the model is actively
serving traffic. ... the amortized per-query energy use has declined 34% month
over month since the model's release. ... we recommend against explicitly
combining it with inference energy and water usage.
```

电表从哪来：

```text
Recent model pretrains have occurred in sites where OpenAI has access to power
meters installed in the data centers. This means we are able to precisely
measure the energy consumed over the course of model pretraining.
```

## 效率改进

```text
we compared per-query energy and onsite water consumption from March of 2026 to
July of 2026. During this period, we observed a 27% reduction in mean per-query
total energy, despite the average number of tokens per query increasing over
that period. These primarily reflect efficiency gains at the software level, as
mean IT energy per query also dropped by 27%.
```

## 网格排放

```text
For our Google sites, we find that market-based emissions are 89% lower than
our location-based estimates.
```

正文没有用这条，因为它是市场口径和位置口径的差别，和“一次查询多少瓦时”不是一回事。
