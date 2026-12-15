# Ironwood和Project Rainier的原文摘录（2026年12月15日读）

## Google《Ironwood: The first Google TPU for the age of inference》

<https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/ironwood-tpu-age-of-inference/>，页面日期2025年4月9日，作者Amin Vahdat。第八、十章引用。

```text
Today at Google Cloud Next 25, we're introducing Ironwood, our
seventh-generation Tensor Processing Unit (TPU) -- our most performant and
scalable custom AI accelerator to date, and the first designed specifically
for inference.

It scales up to 9,216 liquid cooled chips linked with breakthrough
Inter-Chip Interconnect (ICI) networking spanning nearly 10 MW.

For Google Cloud customers, Ironwood comes in two sizes based on AI workload
demands: a 256 chip configuration and a 9,216 chip configuration.

When scaled to 9,216 chips per pod for a total of 42.5 Exaflops, ...

Ironwood perf/watt is 2x relative to Trillium, our sixth generation TPU
announced last year.

Ironwood offers 192 GB per chip, 6x that of Trillium, ...

Dramatically improved HBM bandwidth, reaching 7.37 TB/s per chip, 4.5x of
Trillium's.

Enhanced Inter-Chip Interconnect (ICI) bandwidth. This has been increased to
1.2 TBps bidirectional, 1.5x of Trillium's, ...
```

## AWS《AWS's Project Rainier: the world's most powerful computer for training AI》

<https://www.aboutamazon.com/news/aws/aws-project-rainier-ai-trainium-chips-compute-cluster>。附录里记的日期（2025年6月24日，10月29日更新）是另一个agent记下的，这次在页面正文里没有找到日期，未能复核。第八、九章引用。

```text
Project Rainier is now in use, featuring one of the world's largest AI
compute clusters with nearly half a million Trainium2 chips.

Anthropic is actively using Project Rainier to build and deploy its
industry-leading AI model, Claude, now on more than 1 million Trainium2
chips.

AWS collaborated with AI safety and research leader, Anthropic, on Project
Rainier, which features nearly half a million Trainium2 chips and provides
more than five times the compute power Anthropic used to train its previous
AI models.

Claude is expected to be on more than 1 million Trainium2 chips -- for
workloads including training and inference -- by the end of the year.
```

注意最后一句：“训练和推理都用”说的是Claude所在的全部Trainium2（超过100万块），不是专指Project Rainier那近50万块。
