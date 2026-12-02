# SGLang 部署大语言模型 — 讨论总结

> 来源：2026-12-01 与 Muse 的讨论（与 vLLM 对比提出：部署是写 Python 引包还是用 CLI、实际场景怎么做、测评时该用哪种形态）。
> 说明：本主题在讨论中主要作为 vLLM 的对照项展开，深度不及 vLLM 那篇；本文如实收录讨论结论，未展开的部分单独标注。

## 1. 部署方式：同样是 CLI 为主、Python 为辅

和 vLLM 的结论一致：**部署成服务用 CLI，离线/嵌入才写 Python**。

- **CLI Serving（主流）**，两种写法等价：
  - 新版：`sglang serve <MODEL_PATH> --host 0.0.0.0 --port 30000`
  - 经典：`python3 -m sglang.launch_server --model-path <MODEL_PATH> --host 0.0.0.0 --port 30000`
  - 起的是 OpenAI 兼容的 HTTP 服务，调用方按 OpenAI 协议接入，默认端口 30000。
- **Python 引包**：
  - 离线引擎：`import sglang as sgl`，用 `sgl.Engine(...)` 在进程内做批量推理；
  - 前端 DSL：SGLang 的结构化生成前端（把多轮、约束生成等编排写成程序），适合嵌进自己的应用逻辑做离线/嵌入式调用，不适合拿来对外提供标准 API 服务。

按场景选形态（与 vLLM 通用）：

| 场景 | 形态 |
|---|---|
| 个人试跑一个模型 | CLI，venv/conda 环境直接起 |
| 单机正式服务 | Docker 官方镜像，CLI 作入口 |
| 生产集群 | K8s 等编排，仍是 CLI + 参数/环境变量 |
| 离线批量推理、数据合成、内部评测 | Python 引包 |

## 2. 多卡与部署参数（与 vLLM 同构的部分）

讨论中确认的共性：单卡放不下时同样走张量并行，SGLang 对应参数是 `--tp-size`（vLLM 是 `--tensor-parallel-size`）；其余部署考量与 vLLM 共用同一张清单——显存预算（权重 + KV Cache + 运行时）、量化（FP8 / INT4 等预量化权重）、上下文长度与并发的权衡、chat template 与 tool/reasoning 解析器对齐、运维与安全。具体原理（TP 按头分卡、KV 头上限、调度三参数）见 vLLM 部署文档第 4、5、8 节，此处不重复。

SGLang 自身被业界常提的特色是 RadixAttention（基于基数树的前缀 KV 复用，对多轮对话、共享 System Prompt、Few-shot 等重复前缀场景友好）与结构化输出/约束解码的前端能力——这两点在本次讨论中只被顺带提及，未做实测对比，选型时应以自己场景的压测为准（方法见模型测评文档）。

## 3. 与 vLLM 怎么选（讨论结论）

- 两者都是目前主流的开源推理引擎，都提供 OpenAI 兼容接口、连续批处理与多卡并行，不存在“一个能部署、一个不能”的差别，差别在生态、特性侧重与对具体模型/硬件的优化节奏。
- 选型不要看宣传数字，用同一套评测方法实测：在相同模型、相同显卡、相同输入/输出长度与并发梯度下，对比 TTFT、TPOT、系统 Throughput 与 P99（见模型测评文档第 4 节的固定条件原则）。
- 如果已经围绕其中一个建了部署与评测链路（如本文档集的 EvalScope 链路），切换引擎的收益要大于迁移成本才值得动。

## 4. 与测评的衔接（讨论中的明确结论）

要用 EvalScope 这类工具测 SGLang 部署的模型，**必须用 CLI Serving 形态**：

```text
SGLang (CLI 起服务) -> OpenAI 兼容接口 http://localhost:30000/v1/... -> EvalScope 连接口测能力与 TPS
```

这样测出的 TTFT / TPOT / TPS 才是真实 API 调用时的性能；用 Python 离线引擎测到的是进程内批量吞吐，与线上不是一回事。这条与 vLLM 完全一致，也是“云模型和本地模型用同一套题、同一套打分”的前提：不管后端是 vLLM、SGLang 还是云厂商 API，对评测框架都只是一个 OpenAI 兼容地址 + 模型名。
