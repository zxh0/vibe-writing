# 附录A：论文列表

正文里提到的论文，按第一次出现的先后排列，最后一列是它出现在哪一章。每一篇都附上arXiv编号，在arXiv网站上搜索编号就能找到原文。年份取的是论文第一次发布在arXiv上的时间，和正式发表的年份可能差一年。

| 年份 | 论文 | 说了什么 | 章节 |
| ---- | ---- | -------- | ---- |
| 2022 | 《Training Compute-Optimal Large Language Models》（arXiv:2203.15556） | Chinchilla法则：算力固定时，训练的词元数取参数量的20倍左右最划算 | 第一章、第四章、第六章、第十二章 |
| 2025 | 《SmolLM2: When Smol Goes Big -- Data-Centric Training of a Small Language Model》（arXiv:2502.02737） | SmolLM2的技术报告，本书的模型架构和数据配方都参照它 | 第一章 |
| 2020 | 《Scaling Laws for Neural Language Models》（arXiv:2001.08361） | 训练的计算量 $C \approx 6ND$ ；loss随参数量、数据量和算力按幂律下降 | 第一章、第十二章 |
| 2024 | 《The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale》（arXiv:2406.17557） | FineWeb和FineWeb-Edu，本书预训练用的语料 | 第二章 |
| 2019 | 《Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer》（arXiv:1910.10683） | T5，以及整理C4语料用的过滤规则 | 第二章 |
| 2021 | 《Scaling Language Models: Methods, Analysis & Insights from Training Gopher》（arXiv:2112.11446） | Gopher，以及它的过滤规则 | 第二章 |
| 2017 | 《Attention Is All You Need》（arXiv:1706.03762） | 最早的Transformer，有编码器和解码器两半 | 第四章 |
| 2019 | 《Root Mean Square Layer Normalization》（arXiv:1910.07467） | RMSNorm：只除以均方根，不减均值 | 第四章 |
| 2023 | 《GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints》（arXiv:2305.13245） | GQA：几个查询头共用一组键和值 | 第四章 |
| 2021 | 《RoFormer: Enhanced Transformer with Rotary Position Embedding》（arXiv:2104.09864） | RoPE：按位置旋转查询和键 | 第四章 |
| 2020 | 《GLU Variants Improve Transformer》（arXiv:2002.05202） | SwiGLU：带开关的前馈网络 | 第四章 |
| 2014 | 《Adam: A Method for Stochastic Optimization》（arXiv:1412.6980） | Adam优化器 | 第五章 |
| 2017 | 《Decoupled Weight Decay Regularization》（arXiv:1711.05101） | AdamW：权重衰减直接作用在参数上，不经过梯度 | 第五章 |
| 2020 | 《Language Models are Few-Shot Learners》（arXiv:2005.14165） | GPT-3；模型越大，学习率越小 | 第五章、第十二章 |
| 2023 | 《LIMA: Less Is More for Alignment》（arXiv:2305.11206） | 一千条精选的问答就能做好SFT，质量比数量重要 | 第七章 |
| 2023 | 《UltraFeedback: Boosting Language Models with Scaled AI Feedback》（arXiv:2310.01377） | 本书DPO用的偏好数据 | 第八章 |
| 2022 | 《Training language models to follow instructions with human feedback》（arXiv:2203.02155） | InstructGPT，RLHF的三步：SFT、奖励模型、PPO | 第八章 |
| 2017 | 《Proximal Policy Optimization Algorithms》（arXiv:1707.06347） | PPO | 第八章 |
| 2023 | 《Direct Preference Optimization: Your Language Model is Secretly a Reward Model》（arXiv:2305.18290） | DPO：绕过奖励模型，直接在成对的回答上训练 | 第八章 |
| 2025 | 《DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning》（arXiv:2501.12948） | 用可验证的奖励做强化学习，练出思考模型；先冷启动再强化学习 | 第九章 |
| 2024 | 《DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models》（arXiv:2402.03300） | GRPO，以及它用的KL估计 | 第九章 |
| 2025 | 《Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?》（arXiv:2504.13837） | 强化学习让pass@1涨，可 $k$ 很大时，pass@k反而不如强化学习之前 | 第九章 |
| 2024 | 《DeepSeek-V3 Technical Report》（arXiv:2412.19437） | DeepSeek-V3的后训练从DeepSeek-R1蒸馏推理能力，老师和学生一样大 | 第十章 |
| 2015 | 《Distilling the Knowledge in a Neural Network》（arXiv:1503.02531） | logit蒸馏：学生学老师的完整概率分布 | 第十章 |
| 2016 | 《Sequence-Level Knowledge Distillation》（arXiv:1606.07947） | 序列级蒸馏：老师写出回答，学生在上面训练 | 第十章 |
| 2021 | 《LoRA: Low-Rank Adaptation of Large Language Models》（arXiv:2106.09685） | LoRA：冻住原来的权重，只训练旁边一条低秩的支路 | 第十一章 |
| 2020 | 《Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning》（arXiv:2012.13255） | 预训练过的模型，微调只需要在一个很小的子空间里调整 | 第十一章 |
| 2024 | 《LoRA Learns Less and Forgets Less》（arXiv:2405.09673） | 和全量微调比，LoRA学会的少，忘掉的也少 | 第十一章 |
| 2023 | 《QLoRA: Efficient Finetuning of Quantized LLMs》（arXiv:2305.14314） | QLoRA：基座量化到4位，只训LoRA | 第十一章 |
| 2019 | 《ZeRO: Memory Optimizations Toward Training Trillion Parameter Models》（arXiv:1910.02054） | ZeRO：把优化器状态、梯度、权重依次切给各张卡；每个参数16字节的记账法 | 第十二章 |
| 2020 | 《PyTorch Distributed: Experiences on Accelerating Data Parallel Training》（arXiv:2006.15704） | PyTorch的DDP：梯度分桶，边反向边通信 | 第十二章 |
| 2023 | 《PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel》（arXiv:2304.11277） | FSDP，PyTorch里ZeRO第3阶段的实现 | 第十二章 |
| 2019 | 《Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism》（arXiv:1909.08053） | 张量并行：把一层里的矩阵按行、按列切给几张卡 | 第十二章 |
| 2018 | 《GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism》（arXiv:1811.06965） | 流水线并行：按层切，用微批次减少空等 | 第十二章 |
| 2024 | 《Chinchilla Scaling: A replication attempt》（arXiv:2404.10102） | 重新拟合Chinchilla的loss公式，原来第三种方法的常数有误 | 第十二章 |
| 2025 | 《Qwen3 Technical Report》（arXiv:2505.09388） | Qwen3；基座模型的MMLU（5-shot）和GSM8K（4-shot）分数 | 第十三章 |
| 2020 | 《Measuring Massive Multitask Language Understanding》（arXiv:2009.03300） | MMLU：57个科目的四选一题 | 第十三章 |
| 2019 | 《HellaSwag: Can a Machine Really Finish Your Sentence?》（arXiv:1905.07830） | HellaSwag：四个结尾选一个，错的结尾经过对抗过滤 | 第十三章 |
| 2019 | 《PIQA: Reasoning about Physical Commonsense in Natural Language》（arXiv:1911.11641） | PIQA：物理常识，两个做法选一个 | 第十三章 |
| 2018 | 《Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge》（arXiv:1803.05457） | ARC：小学到初中的科学选择题 | 第十三章 |
| 2021 | 《Training Verifiers to Solve Math Word Problems》（arXiv:2110.14168） | GSM8K：小学数学应用题 | 第十三章 |
| 2021 | 《Evaluating Large Language Models Trained on Code》（arXiv:2107.03374） | HumanEval和pass@k的估计方法 | 第十三章 |
| 2023 | 《Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena》（arXiv:2306.05685） | MT-Bench，让大模型当裁判，以及裁判的偏好 | 第十三章 |
| 2024 | 《Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference》（arXiv:2403.04132） | Chatbot Arena：人两两比较，用Bradley-Terry模型排名 | 第十三章 |
| 2024 | 《Lessons from the Trenches on Reproducible Evaluation of Language Models》（arXiv:2405.14782） | 评测的分数为什么常常复现不出来 | 第十三章 |

## 其他资料

不是论文，或者不在arXiv上，但正文提到过的：

- Broder在1997年的论文《On the Resemblance and Containment of Documents》：最小哈希（第二章）
- Karpathy的nanoGPT：Tiny Shakespeare这个例子就出自这里（第一章）
- 同样从头训练小模型的开源项目和书：MiniMind、nanochat，以及Raschka的《Build a Large Language Model (From Scratch)》（前言）
