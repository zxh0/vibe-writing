# 附录：公开资料索引

本附录按厂商列出全书引用的公开资料，每条标注类型（官方博客、事故复盘、论文、开源仓库、文档）、日期和可信度。

## DeepSeek

* 《DeepSeek-V3 Technical Report》（arXiv:2412.19437），2024年12月，MTP的接受率和加速见5.4.3节（论文，第三章）
* DeepSeek-V3的`config.json`：<https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json>（开源实现，2026年12月读，第三章）
* 《Day 6: One More Thing, DeepSeek-V3/R1 Inference System Overview》，开源周（2025年2月）资料，统计窗口为北京时间2025年2月27日中午到28日中午：<https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md>（官方公开，第一章）
* 限速与隔离文档：<https://api-docs.deepseek.com/zh-cn/quick_start/rate_limit>（文档，2026年12月14日读，第二章：并发限制、`user_id`隔离、请求保活机制）
* 错误码文档：<https://api-docs.deepseek.com/zh-cn/quick_start/error_codes>（文档，2026年12月14日读，第二章：429和503的说明，402余额不足）
* 上下文硬盘缓存文档：<https://api-docs.deepseek.com/zh-cn/guides/kv_cache>（文档，2026年12月14日读，第七章：缓存前缀单元、落盘时机、用量字段、保留时长）
* 《DeepSeek API 创新采用硬盘缓存，价格再降一个数量级》，2024年8月2日：<https://api-docs.deepseek.com/zh-cn/news/news0802>（官方公开，2026年12月14日读，第七章：64个token的存储单元、命中价、隔离；第一章：128K输入的首token延迟从13秒降到500毫秒）
* 模型和价格页：<https://api-docs.deepseek.com/zh-cn/quick_start/pricing>（文档，2026年12月14日读，第七章：缓存命中价是未命中价的五十分之一；第九、十一章：高峰和空闲时段的划分，空闲时段的价格是高峰时段的一半）

## Kimi

* Mooncake的README（传输引擎的带宽、支持的引擎、Kimi K2的PD分离数据）：<https://github.com/kvcache-ai/Mooncake>（开源实现，2026年12月读，第五章）

## Anthropic

* 《A postmortem of three recent issues》，2025年9月17日：<https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues>（事故复盘，第一、二章）
* 限流文档：<https://platform.claude.com/docs/en/api/rate-limits>（文档，2026年12月读，第二章）
* 错误码文档：<https://platform.claude.com/docs/en/api/errors>（文档，2026年12月读，第二章）
* 流式输出文档：<https://platform.claude.com/docs/en/build-with-claude/streaming>（文档，2026年12月读，第二章）
* 数据驻留文档：<https://platform.claude.com/docs/en/manage-claude/data-residency>（文档，2026年12月读，第二章）
* 服务档位（Priority Tier，已标为旧功能）：<https://platform.claude.com/docs/en/api/service-tiers>（文档，2026年12月读，第四章）
* 批处理文档：<https://platform.claude.com/docs/en/build-with-claude/batch-processing>（文档，2026年12月读，第四章）

## OpenAI

* 2024年12月11日故障的状态页和复盘：<https://status.openai.com/incidents/ctrsv3lwd797>（事故复盘，第一章）
* 限流文档：<https://developers.openai.com/api/docs/guides/rate-limits>（文档，2026年12月读，第二章）
* 错误码文档：<https://developers.openai.com/api/docs/guides/error-codes>（文档，2026年12月读，第二章）
* 提示词缓存文档：<https://developers.openai.com/api/docs/guides/prompt-caching>（文档，2026年12月读，第二章）
* 数据驻留文档：<https://developers.openai.com/api/docs/guides/data-residency>（文档，2026年12月读，第二章）
* 批处理文档：<https://developers.openai.com/api/docs/guides/batch>（文档，2026年12月读，第四章）
* Flex处理文档：<https://developers.openai.com/api/docs/guides/flex-processing>（文档，2026年12月读，第四章）
* Fast mode文档（原Priority processing）：<https://developers.openai.com/api/docs/guides/priority-processing>（文档，2026年12月读，第四章）
* Scale Tier介绍：<https://openai.com/api-scale-tier/>（官方页面，2026年12月读，第四章）

## Google

* Gemini API限流文档：<https://aistudio.google.com/docs/rate-limits>（文档，2026年12月读，第二章）
* Gemini批处理文档：<https://aistudio.google.com/docs/batch-api>（文档，2026年12月读，第四章）
* Vertex AI的区域和全局端点：<https://docs.cloud.google.com/vertex-ai/generative-ai/docs/learn/locations>（文档，2026年12月读，第二章）
* 《Ironwood: The first Google TPU for the age of inference》，2025年4月9日（4月23日更新）：<https://blog.google/innovation-and-ai/infrastructure-and-cloud/google-cloud/ironwood-tpu-age-of-inference/>（厂商博客，2026年12月15日读，第八、九、十章：两种Pod规模、42.5 EFLOPS、每瓦性能是Trillium的两倍、9216个芯片的Pod接近10兆瓦、第一个专为推理设计的TPU）

## 云平台

* Azure的部署类型：<https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/deployment-types>（文档，2026年12月读，第二章）
* AWS Bedrock的跨区域推理：<https://docs.aws.amazon.com/bedrock/latest/userguide/cross-region-inference.html>（文档，2026年12月读，第二章）
* AWS《AWS activates Project Rainier》，2025年6月24日（10月29日更新）：<https://www.aboutamazon.com/news/aws/aws-project-rainier-ai-trainium-chips-compute-cluster>（厂商博客，2026年12月15日读，日期未在页面正文里复核，第八、九章：近50万块Trainium2、算力是Anthropic训练上一代模型的5倍多、Claude跑在超过100万块Trainium2上，用于训练和推理）

## 政府和监管文件

* 美国商务部工业与安全局（BIS）《Implementation of Additional Export Controls: Certain Advanced Computing and Semiconductor Manufacturing Items; Supercomputer and Semiconductor End Use; Entity List Modification》，2022年10月7日宣布，87 FR 62186：<https://www.federalregister.gov/documents/2022/10/13/2022-21658/implementation-of-additional-export-controls-certain-advanced-computing-and-semiconductor>（监管文件，2026年12月15日读，第八章：3A090和4A090、600GB/s互连和4800总处理性能两个条件）
* BIS《Implementation of Additional Export Controls: Certain Advanced Computing Items; Supercomputer and Semiconductor End Use; Updates and Corrections》，2023年10月17日宣布、11月17日生效，88 FR 73458：<https://www.federalregister.gov/documents/2023/10/25/2023-23055/implementation-of-additional-export-controls-certain-advanced-computing-items-supercomputer-and>（监管文件，2026年12月15日读，第八章：总处理性能和性能密度、3A090.a和3A090.b的阈值、堵“小芯片拼起来”的漏洞）

## 学术论文和开源系统

* 《Efficient Memory Management for Large Language Model Serving with PagedAttention》（arXiv:2309.06180），2023年9月（论文，第一章）
* 《Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving》（arXiv:2407.00079），2024年6月（论文，第一章）
* “Orca: A Distributed Serving System for Transformer-Based Generative Models”，OSDI 2022，2022年7月：<https://www.usenix.org/conference/osdi22/presentation/yu>（论文，第三章）
* 《SGLang: Efficient Execution of Structured Language Model Programs》（arXiv:2312.07104），2023年12月（论文，第三章）
* 《Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve》（arXiv:2403.02310），2024年3月（论文，第三章）
* 《Fast Inference from Transformers via Speculative Decoding》（arXiv:2211.17192），2022年11月（论文，第三章）
* 《GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints》（arXiv:2305.13245），2023年5月（论文，第三章）
* SGLang v0.4发布博客，2024年12月4日：<https://lmsys.org/blog/2024-12-04-sglang-v0-4/>（官方博客，第四章）
* SGLang路由器README：<https://github.com/sgl-project/sglang/tree/main/sgl-router>（开源实现，2026年12月读，第四章）
* NVIDIA Dynamo路由器文档：<https://docs.nvidia.com/dynamo/components/router>，代价函数见<https://docs.nvidia.com/dynamo/dev/knowledge-base/modular-components/router/routing-concepts>；README：<https://github.com/ai-dynamo/dynamo>（开源实现，2026年12月读，第四章）
* llm-d路由器架构文档：<https://github.com/llm-d/llm-d-router/blob/main/docs/architecture.md>（开源实现，2026年12月读，第四章）
* 《DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving》（arXiv:2401.09670），2024年1月，OSDI 2024（论文，第五章）
* 《Splitwise: Efficient generative LLM inference using phase splitting》（arXiv:2311.18677），2023年11月（论文，第五章）
* vLLM的PD分离文档：<https://docs.vllm.ai/en/latest/features/disagg_prefill.html>（开源实现，2026年12月读，第五章）
* NVIDIA Dynamo的PD分离文档：<https://docs.nvidia.com/dynamo/dev/knowledge-base/concepts/system-architecture/disaggregated-serving>（开源实现，2026年12月读，第五章）
* DeepSeek-V3的配置文件：<https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/main/config.json>（模型配置，2026年12月读，第六章）
* Mixtral-8x7B的配置文件：<https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/raw/main/config.json>（模型配置，2026年12月读，第六章）
* 《DeepSeek-V3 Technical Report》3.4节“Inference and Deployment”，以及2.1.2节和3.2.2节的限节点路由和带宽：<https://arxiv.org/html/2412.19437>（论文，2026年12月读，第六章）
* EPLB的README：<https://github.com/deepseek-ai/EPLB>（开源实现，2026年12月读，第六章）
* DeepEP的README：<https://github.com/deepseek-ai/DeepEP>（开源实现，2026年12月读，第六章；旧版说明待核实，见`code/book/ch06/README.md`）
* NVIDIA GB200 NVL72产品页：<https://www.nvidia.com/en-us/data-center/gb200-nvl72/>（厂商产品页，2026年12月读，第六章）
* 《DeepSeek-V3 Technical Report》摘要（总参数671B、每token激活37B）：<https://arxiv.org/abs/2412.19437>（论文，2026年12月读，第七章）
* 3FS的README（集群配置、6.6TiB/s读吞吐、KV缓存的40GiB/s）：<https://github.com/deepseek-ai/3FS>（开源实现，2026年12月读，第七章）
* Anthropic的提示词缓存文档：<https://platform.claude.com/docs/en/build-with-claude/prompt-caching>（厂商文档，2026年12月12日读，第七章）
* OpenAI的提示词缓存文档：<https://developers.openai.com/api/docs/guides/prompt-caching>（厂商文档，2026年12月12日读，第七章）
* Google Cloud Gemini平台的上下文缓存概览：<https://docs.cloud.google.com/gemini/platform/models/capabilities/context-caching?hl=zh-cn>（厂商文档，中文页为机器翻译，2026年12月12日读，第七章）
* Mooncake Store的设计文档：<https://kvcache-ai.github.io/Mooncake/design/store/mooncake-store.html>（开源实现，2026年12月读，第七章）
* LMSYS博客《SGLang HiCache》，2025年9月10日：<https://lmsys.org/blog/2025-09-10-sglang-hicache/>（开源实现，2026年12月读，第七章）
* NVIDIA H100产品页：<https://www.nvidia.com/en-us/data-center/h100/>（厂商产品页，2026年12月读，第七章）
* 《Auditing Prompt Caching in Language Model APIs》（arXiv:2502.07776），2025年2月，ICML 2025（论文，第七章）
* Anthropic《A postmortem of three recent issues》，2025年9月17日：<https://www.anthropic.com/engineering/a-postmortem-of-three-recent-issues>（厂商博客，2026年12月12日重读，第八章用其中的TPU精度和编译器bug）
* Anthropic《Expanding our use of Google Cloud TPUs and Services》，2025年10月23日：<https://www.anthropic.com/news/expanding-our-use-of-google-cloud-tpus-and-services>（厂商公告，2026年12月12日读，第八章）
* 《Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures》（arXiv:2505.09343），2025年5月，ISCA 2025（论文，第八章）
* 《TPU v4: An Optically Reconfigurable Supercomputer for Machine Learning with Hardware Support for Embeddings》（arXiv:2304.01433），2023年4月，ISCA 2023（论文，第八章）
* Google Cloud的TPU7x（Ironwood）文档：<https://docs.cloud.google.com/tpu/docs/tpu7x>（厂商文档，2026年12月读，第八章）
* AWS Trn2实例页：<https://aws.amazon.com/ec2/instance-types/trn2/>（厂商产品页，2026年12月读，第八章）
* NVIDIA GB200 NVL72规格表、H100规格表（同前，2026年12月重读，第八章）
* OpenAI《Scaling Kubernetes to 7,500 nodes》，2021年1月25日：<https://openai.com/index/scaling-kubernetes-to-7500-nodes/>（厂商博客，2026年12月12日读，第九章）
* 《Large-scale cluster management at Google with Borg》，EuroSys 2015：<https://research.google/pubs/large-scale-cluster-management-at-google-with-borg/>（论文，2026年12月12日读摘要，第九章）
* 《Jupiter Evolving: Transforming Google's Datacenter Network via Optical Circuit Switches and Software-Defined Networking》，SIGCOMM 2022：<https://research.google/pubs/jupiter-evolving-transforming-googles-datacenter-network-via-optical-circuit-switches-and-software-defined-networking/>（论文，2026年12月12日读摘要，第九章）
* 《Insights into DeepSeek-V3》的第5节（多平面胖树、表3成本、IB和RoCE的延迟和端口数）：<https://arxiv.org/html/2505.09343>（论文，2026年12月12日读，第九章）
* Microsoft《Inside the world's most powerful AI datacenter》，2025年9月18日：<https://blogs.microsoft.com/blog/2025/09/18/inside-the-worlds-most-powerful-ai-datacenter/>（厂商博客，2026年12月12日读，第十章）
* Anthropic《Anthropic invests $50 billion in American AI infrastructure》，2025年11月12日：<https://www.anthropic.com/news/anthropic-invests-50-billion-in-american-ai-infrastructure>（厂商公告，2026年12月12日读，第十章）
* Anthropic《Build AI in America》，2025年7月21日：<https://www.anthropic.com/news/build-ai-in-america>（厂商政策报告的摘要页，2026年12月12日读，第十章）
* NVIDIA H100产品页的热设计功耗（同前，2026年12月12日重读，第十章）
* Anthropic定价页：<https://platform.claude.com/docs/en/about-claude/pricing>（厂商文档，2026年12月12日读，第十一章：输入输出价格、缓存倍数、批处理、长上下文）
* OpenAI定价页：<https://developers.openai.com/api/docs/pricing>（厂商文档，2026年12月12日读，第十一章：标准、Fast、Ultrafast、批处理和后台完成窗口的价格，长上下文的272K分档）
* DeepSeek推理系统概览（同前，第十一章重算收入、反推prefill和decode的节点数）
* OpenAI 2024年12月11日故障的复盘（同前，2026年12月12日重读，第十二章：根因、DNS缓存、时间线、恢复和改进措施）
* Anthropic《A postmortem of three recent issues》（同前，2026年12月12日重读，第十二章：受影响的比例、为什么评测没有发现、改进措施）
* OpenAI《将 PostgreSQL 扩展至支持 8 亿 ChatGPT 用户》（Scaling PostgreSQL to power 800 million ChatGPT users），2026年1月22日：<https://openai.com/index/scaling-postgresql/>（厂商博客，2026年12月12日读中文版，第十二章）
* Anthropic状态页：<https://status.claude.com/>（官方状态页，2026年12月12日读过去30天的可用性和最近的事故，第十二章）
* Anthropic《Constitutional Classifiers: Defending against universal jailbreaks》，2025年2月3日：<https://www.anthropic.com/research/constitutional-classifiers>（研究博客，配套论文arXiv:2501.18837，2026年12月13日读，第十三章）
* Anthropic《Next-generation Constitutional Classifiers: More efficient protection against universal jailbreaks》，2026年1月9日：<https://www.anthropic.com/research/next-generation-constitutional-classifiers>（研究博客，配套论文arXiv:2601.04603，2026年12月13日读，第十三章）
* Anthropic《Detecting and preventing distillation attacks》，2026年2月23日：<https://www.anthropic.com/news/detecting-and-preventing-distillation-attacks>（厂商报告，Anthropic一方的说法，2026年12月13日读，第十三章）
* Anthropic隐私中心《How long do you store my organization's data?》：<https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data>（厂商帮助文档，2026年12月13日读，第十三章）
* OpenAI审核接口文档：<https://developers.openai.com/api/docs/guides/moderation>（厂商文档，2026年12月13日读，第十三章）
* OpenAI数据控制文档：<https://developers.openai.com/api/docs/guides/your-data>（厂商文档，2026年12月13日读，第十三章）
* 《Measuring the environmental impact of delivering AI at Google Scale》（arXiv:2508.15734），2025年8月21日：<https://arxiv.org/html/2508.15734>（论文，2026年12月14日读，第十章）
* OpenAI《“星际之门”(Stargate) 项目正式启动》，2025年1月21日：<https://openai.com/index/announcing-the-stargate-project/>（厂商公告，2026年12月14日读中文版，第十章）
* OpenAI《OpenAI、甲骨文与软银为扩展星际之门 (Stargate) 计划宣布新增五处 AI 数据中心》，2025年9月23日：<https://openai.com/index/five-new-stargate-sites/>（厂商公告，2026年12月14日读中文版，第十章）
* Sam Altman《The Gentle Singularity》，2025年6月11日：<https://blog.samaltman.com/the-gentle-singularity>（个人博客，2026年12月14日读，第十章）
* OpenAI《AI 要用多少水和电？》，2026年12月9日：<https://openai.com/index/how-much-water-and-electricity-does-ai-use/>（厂商报告的介绍页，2026年12月14日读中文版，第十章）
* OpenAI《Inference Water and Energy Use》（Steven Chun等，2026年12月9日）：<https://cdn.openai.com/pdf/inference-energy-and-water-use.pdf>（厂商报告的技术报告PDF，2026年12月15日读，第十章：抽样0.1%、覆盖27%以上的推理容量、0.002毫升现场用水、0.91毫升发电用水、0.15克碳排放、预训练摊销2.43瓦时）
* DeepEP的README，2025年4月27日的版本（提交1a0c8f6）：<https://github.com/deepseek-ai/DeepEP/blob/1a0c8f6/README.md>（开源实现，2026年12月14日读，第六章）
* 英伟达8-K，2025年4月15日提交：<https://www.sec.gov/Archives/edgar/data/1045810/000104581025000082/nvda-20250409.htm>（监管文件，2026年12月14日读，第八章）
* 英伟达2026财年第一季度财报，2025年5月28日：<https://www.sec.gov/Archives/edgar/data/1045810/000104581025000115/q1fy26pr.htm>（监管文件，2026年12月14日读，第八章）
* 英伟达2026财年第二季度CFO评论，2025年8月27日：<https://www.sec.gov/Archives/edgar/data/1045810/000104581025000207/q2fy26cfocommentary.htm>（监管文件，2026年12月14日读，第八章）
