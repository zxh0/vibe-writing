# BIS出口管制两份规则的原文摘录

读于2026年12月15日。`bis.gov`这次能打开，但新闻稿的URL已经换代，从它链到的《联邦公报》原文更可靠，下面两份都是《联邦公报》的全文页（HTML另存后去标签，用grep取段落）。正文第八章“管制的细节”一节引用的就是这两段。

## 一、2022年10月7日宣布，10月13日刊登

* 《Implementation of Additional Export Controls: Certain Advanced Computing and Semiconductor Manufacturing Items; Supercomputer and Semiconductor End Use; Entity List Modification》，87 FR 62186
* <https://www.federalregister.gov/documents/2022/10/13/2022-21658/implementation-of-additional-export-controls-certain-advanced-computing-and-semiconductor>
* 生效日期（`effective_on`）：2022-10-07

管制的目的，原文摘要：

```text
In this rule, the Bureau of Industry and Security (BIS) is amending the
Export Administration Regulations (EAR) to implement necessary controls on
advanced computing integrated circuits (ICs), computer commodities that
contain such ICs, and certain semiconductor manufacturing items.
```

理由在同一文件的引言里：

```text
The restrictions implemented in this rule follow extensive United States
government consideration of the impact of advanced computing ICs,
"supercomputers," and semiconductor manufacturing equipment on enabling
military modernization, including the development of weapons of mass
destruction (WMD), and human rights abuses.
```

新增两个ECCN，3A090管芯片，4A090管装着这些芯片的计算机，对中国（PRC）出口需要许可证。3A090的划线条件，两个要同时满足：

```text
a. Integrated circuits that have or are programmable to have an aggregate
bidirectional transfer rate over all inputs and outputs of 600 Gbyte/s or
more to or from integrated circuits other than volatile memories, and any
of the following:
a.1. One or more digital processor units executing machine instructions
having a bit length per operation multiplied by processing performance
measured in TOPS, aggregated over all processor units, of 4800 or more;
```

规则自己的换算例子：

```text
For example, the threshold of 4800 bits x TOPS can be met with 600 tera
integer operations at 8 bits or 300 tera FLOPS at 16 bits.
```

Note里点名了受管的芯片类型：

```text
Integrated circuits specified by 3A090.a include graphical processing units
(GPUs), tensor processing units (TPUs), neural processors, in-memory
processors, vision processors, text processors, co-processors/accelerators,
adaptive processors, field-programmable logic devices (FPLDs), and
application-specific integrated circuits (ASICs).
```

## 二、2023年10月17日宣布，10月25日刊登，11月17日生效

* 《Implementation of Additional Export Controls: Certain Advanced Computing Items; Supercomputer and Semiconductor End Use; Updates and Corrections》，88 FR 73458
* <https://www.federalregister.gov/documents/2023/10/25/2023-23055/implementation-of-additional-export-controls-certain-advanced-computing-items-supercomputer-and>
* `effective_on`：2023-11-17

加性能密度的理由：

```text
First, to prevent technical workarounds, BIS is adding a performance density
parameter to the original control and including a new structure for the
control. A performance density parameter prevents the workaround of simply
purchasing a larger number of smaller datacenter AI chips which, if combined,
would be equally powerful as restricted chips.
```

新的3A090参数：

```text
The revised 3A090.a control parameter will control ICs with one or more
digital processing units having either: (1) a `total processing performance'
of 4800 or more, or (2) a `total processing performance' of 1600 or more and
a `performance density' of 5.92 or more. The new ECCN 3A090.b will control
ICs with one or more digital processing units having either: (1) a `total
processing performance' of 2400 or more and less than 4800 and a
`performance density' of 1.6 or more and less than 5.92, or (2) a `total
processing performance' of 1600 or more and a `performance density' of 3.2
or more and less than 5.92.
```

技术说明：算稠密矩阵，性能密度是总处理性能除以芯片面积，面积只算非平面工艺的逻辑die。

```text
3. For integrated circuits specified by 3A090 that provide processing of
both sparse and dense matrices, the `TPP' values are the values for
processing of dense matrices (e.g., without sparsity).
4. `Performance density' is `TPP' divided by `applicable die area'. For
purposes of 3A090, `applicable die area' is measured in millimeters squared
and includes all die area of logic dies manufactured with a process node
that uses a non-planar transistor architecture.
```

这次规则还把管制的目的地扩到了D:1、D:4、D:5里不在A:5、A:6的国家组，并征询IaaS提供商的意见；这两点正文没有展开。

## 三、正文用到的换算

* H100 SXM的FP8稠密算力1979 TFLOPS（第八章`data/chips.txt`），按8位算，总处理性能 $8 \times 1979 = 15832$ ，约为4800的三倍。
