# 第十章用到的原文摘录（2026年12月14日读）

引文照抄原文，“……”表示省略。

## #ch10-1：Google的论文

《Measuring the environmental impact of delivering AI at Google Scale》，arXiv:2508.15734，2025年8月21日提交。<https://arxiv.org/abs/2508.15734>，正文读的是<https://arxiv.org/html/2508.15734>。

> we find the median Gemini Apps text prompt consumes 0.24 Wh of energy
> a 33x reduction in energy consumption and a 44x reduction in carbon footprint for the median Gemini Apps text prompt over one year
> uses less energy than watching nine seconds of television (0.24 Wh) and consumes the equivalent of five drops of water (0.26 mL)
> the primary energy draw originates from the active AI Accelerator power (0.14 Wh, 58% of total) and the necessary host CPU & DRAM power (0.06 Wh, 25%). The energy consumed by provisioned idle machines and the data center overhead (PUE) each contribute 0.02 Wh (10% and 8% respectively). This suggests that a scaling of 1.72 would need to be applied to active AI accelerator energy consumption
> when applying a methodology aligned with a more narrow, existing approach (Figure 1), the calculated energy consumption is only 0.10 Wh per prompt.
> The comprehensive approach reveals a total energy consumption that is 2.4 times greater than the estimate from the existing approach
> it subsamples energy consumption data from the top 10% most energy-efficient data centers
> a median text prompt consumes 0.24 Wh of energy, generates 0.03 gCO2e, and consumes 0.26 mL of water
> operating at a fleet-wide average PUE of 1.09

## #ch10-2：星际之门

2025年1月21日，<https://openai.com/index/announcing-the-stargate-project/>（读的是中文版）：

> “星际之门”项目是一家新公司，打算在未来四年内投资 5,000 亿美元，为 OpenAI 在美国建设新一代人工智能基础设施。我们将立即开始投入 1,000 亿美元。
> “星际之门”的初始股权投资人包括软银、OpenAI、甲骨文和 MGX。软银和 OpenAI 是“星际之门”的主要合作伙伴，软银负责财务，OpenAI 负责运营。
> Arm、微软、英伟达、甲骨文和 OpenAI 是最初的主要技术合作伙伴。目前，从德克萨斯州开始的建设工作正在进行中

2025年9月23日，<https://openai.com/index/five-new-stargate-sites/>（中文版）：

> 新增基地将与得克萨斯州阿比林旗舰基地及 CoreWeave 合作项目发挥协同效应，使星际之门计划未来三年的规划容量突破 7 吉瓦，投资总额逾 4,000 亿美元。这使我们有望提前实现今年 1 月宣布的既定目标……在 2025 年底前完成 5,000 亿美元、10 吉瓦总投资承诺。
> 甲骨文于六月开始交付首批 NVIDIA GB200 机架。我们已利用新增算力启动早期训练与推理工作负载

## #ch10-3：Altman的博客和OpenAI的报告

《The Gentle Singularity》，2025年6月11日，<https://blog.samaltman.com/the-gentle-singularity>：

> the average query uses about 0.34 watt-hours, about what an oven would use in a little over one second, or a high-efficiency lightbulb would use in a couple of minutes. It also uses about 0.000085 gallons of water; roughly one fifteenth of a teaspoon.

《AI 要用多少水和电？》，2026年12月9日，<https://openai.com/index/how-much-water-and-electricity-does-ai-use/>（中文版；技术报告<https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf>未读）：

> 2026 年 7 月，ChatGPT 和 Codex 回答一次查询实际需要多少水和电
> 用电量：中位数：0.33 瓦时……平均值：2.9 瓦时……第 90 百分位数：2.7 瓦时
> 一次查询的统计范围包括一个请求及回答它所需的全部操作……还包括为处理该请求所需的冷却和备用设备
> 主要数据不包括训练……API 流量、数据中心建设或芯片制造
> 从 3 月到 7 月，尽管每次查询平均使用的 Token 更多，单次查询的平均用电量仍下降了 27%
> 不用水冷却可能需要更多电力，而发电又会在其他地方耗水
