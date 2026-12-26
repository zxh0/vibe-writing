# 第 19 章　今天的 TPU，以及回头看我们的设计

![cover](../aigc/ch19.webp)

> **系统上架（System & Pod Deployment）** 一颗芯片的诞生至此画上句号，而算力系统的故事才刚刚开始。通过测试的芯片被焊上加速板卡、接好液冷管路与光模块，成排装入服务器机架，再由横跨机房的彩色光纤通过光交换机（OCS）织成一张巨大的高速网络——从一粒沙子出发，最终汇聚成由上万颗 TPU 组成的超级计算机（Pod）。

> 本章要回答的问题：从第一代走到今天，TPU 变了什么、没变什么？我们的"从零设计"和 Google 的真实路径差在哪里？

## 本章目标

- 梳理 TPU 各代的关键变化和背后的驱动力
- 理解大模型推理时代对硬件的新要求
- 系统对比 TPU 与 GPU
- 回顾全书的设计决策

## 小节

### 19.1 一代代走来

- v1：推理，int8，DDR3
- v2/v3：训练，bf16，HBM，SparseCore，2D torus，pod，v3 起液冷
- v4：3D torus，OCS
- v5e / v5p：分出性价比和性能两条产品线
- Trillium（v6e）与 Ironwood（v7）
- 第八代：分成训练用的 8t 和推理用的 8i
- 每一代都对照"本书哪一章的哪个决策被改变了"

### 19.2 大模型推理时代

- FP8 等更低精度
- 更大的 HBM：KV cache 和超大模型
- chiplet：Ironwood 每颗芯片两个 chiplet，对编程模型的影响
- 推理又一次成为重点，回到第一代的出发点

### 19.3 第八代：重新做一遍决策

- 8t 继续走训练路线：3D torus，更大的 pod
- 8i 专做推理，正好对应第 15 章的需求清单：
  - 片上 SRAM 加到 384 MB，更多 KV 缓存留在片上（第 7 章）
  - 不用 3D torus，改用跳数更少的 Boardfly 拓扑（第 16 章）
  - SparseCore 换成集合通信单元 CAE（第 18 章）
- 与第 15 章我们自己给出的答案对照：猜对了什么，没想到什么
- 以上规格来自新闻和搜索摘要，写正文时逐条核对 Google 官方文档

### 19.4 TPU 与 GPU

- 同一个矩阵乘法的两种解法：专用脉动阵列 vs 通用 SIMT + Tensor Core
- 存储层次、编程模型、互连、软件生态的对比
- 两者在相互靠近：GPU 越来越专用，TPU 越来越可编程
- 与 xpu_book1 的总结章互相引用

### 19.5 回到第 2 章的目标

- 我们定下的目标，有哪些实现了，有哪些在后来被推翻
- 把全书的成绩单从头看一遍：每个决策带来了多少
- 我们的模拟器与真实芯片的差距

### 19.6 还没解决的问题

- 可编程性与效率的平衡
- 稀疏性
- 内存墙：算力增长远快于带宽增长

## 实验

- 用 Cloud TPU 文档的规格，为各代 TPU 画出 roofline 并叠在一起
- 在同一张图上加上几代 NVIDIA GPU

## 配图

- TPU 各代关键参数演变表（全部数据从官方文档核对）
- TPU 与 GPU 的架构对照
- 各代 roofline 叠图
- 从 v1 到 8i：推理芯片绕了一圈回来，什么变了

## 对照 Google

- Cloud TPU 各代系统架构文档
- [第八代 TPU 发布文章](https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/eighth-generation-tpu-agentic-era/)和 [8t、8i 技术详解](https://cloud.google.com/blog/products/compute/tpu-8t-and-tpu-8i-technical-deep-dive)
- Ironwood 规格：192 GB HBM，BF16 峰值约 2,307 TFLOPS，pod 9,216 颗芯片

## 与后续章节的联系

- 附录 A 用 Verilog 把核心部件真正写出来
