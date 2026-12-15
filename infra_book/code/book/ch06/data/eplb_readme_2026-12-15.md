# EPLB的README摘录

Expert Parallelism Load Balancer：<https://github.com/deepseek-ai/EPLB>

读于2026年12月15日，经GitHub的contents接口取回（`raw.githubusercontent.com`被本机代理拒绝）。下面是正文第六章用到的段落，按80列重排过。

## 做法

```text
Because the load of different experts may vary depending on the current
workload, it is important to keep the load of different GPUs balanced. As
described in the DeepSeek-V3 paper, we adopt a redundant experts strategy
that duplicates heavy-loaded experts. Then, we heuristically pack the
duplicated experts to GPUs to ensure load balancing across different GPUs.
Moreover, thanks to the group-limited expert routing used in DeepSeek-V3, we
also attempt to place the experts of the same group to the same node to
reduce inter-node data traffic, whenever possible.
```

## 两种策略

```text
When the number of server nodes divides the number of expert groups, we use
the hierarchical load balancing policy to harness the group-limited expert
routing. We first pack the expert groups to nodes evenly, ensuring the loads
of different nodes are balanced. Then, we replicate the experts within each
node. Finally, we pack the replicated experts to individual GPUs to ensure
different GPUs are load-balanced. The hierarchical load balancing policy can
be used in prefilling stage with a smaller expert-parallel size.
```

```text
In other cases, we use the global load balancing policy that replicates the
experts globally regardless of expert groups, and pack the replicated
experts to individual GPUs. This policy can be adopted in decoding stage
with a larger expert-parallel size.
```

## 负载怎么预测

```text
The algorithm computes a balanced expert replication and placement plan
based on the estimated expert loads. Note that the exact method to predict
the loads of experts is out of this repo's scope. A common method is to use
moving average of historical statistics.
```
