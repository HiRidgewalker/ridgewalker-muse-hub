# 大语言模型测评 — 讨论总结

> 来源：2026-12-01 与 Muse 的讨论。需求原话：手里有多个不同参数量、不同 TPS 的模型，想按场景选型；公开评测太宽、不够具体；需要比较成熟、支持自定义指标、同时能测云模型和本地模型、且能力与 TPS 都能测的框架/平台。

## 1. 结论先行

- **主选一个：EvalScope（ModelScope）**——成熟、一站式，能力评测 + 自定义数据集/指标 + 内置性能压测 + Web Dashboard，且云模型与本地模型走同一套接入。
- **应用层场景再补 Promptfoo** 做第二层（Prompt / RAG / Agent 业务逻辑的断言与 CI 回归）。
- OpenCompass 能力评测最严谨（中文尤其强），但 TPS 要外挂工具，不符合“一套搞定”；纯 SaaS 评测平台不做主引擎：本地模型往往要暴露数据和接口，且其 TPS 测的是平台到服务的链路，不客观。

## 2. 框架对比（讨论版）

| 工具 | 成熟度/定位 | 云模型 | 本地模型 | 自定义场景/指标 | 标准跑分 | TPS 压测 |
|---|---|---|---|---|---|---|
| **EvalScope** | ModelScope 主推，一站式，带 Dashboard | ✅ OpenAI API 格式 | ✅ ModelScope / 本地服务 | ✅ 自定义数据集、模型、指标，内含 OpenCompass 等后端 | ✅ MMLU/C-Eval/GSM8K 等 | ✅ 内置 perf：TTFT/TPOT/Throughput |
| **OpenCompass** | 上海 AI Lab，100+ 数据集 | ✅ 多家 API | ✅ HF / LMDeploy / vLLM | ✅ 自定义数据集/Evaluator，支持 LLM-as-judge | ✅ 最全 | ❌ 弱，要外挂 |
| **Promptfoo** | MIT 开源，应用层评测 | ✅ 多家 API | ✅ Ollama / vLLM / HTTP / 脚本 | ✅✅ 最强，YAML 定义场景与断言 | ❌ 不是跑分工具 | ⚠️ 只有单次 latency/cost，无并发曲线 |
| lm-evaluation-harness | 学术标准 | ⚠️ 有限 | ✅ HF/vLLM | ⚠️ 自定义麻烦 | ✅ | ❌ |
| DeepEval / Ragas / Inspect AI | 分别偏应用测试 / RAG / Agent | — | — | 按各自领域 | — | ❌ |

## 3. 统一接入：公平的前提

不管云还是本地，全部转成 **OpenAI 兼容接口** 再测，题库和打分规则完全不变，只换地址与模型名：

- 云模型：直接填厂商的 `--api-url` + `--api-key`，`--eval-type openai_api`；
- 本地模型：用 vLLM / SGLang 起 CLI 服务（如 `http://localhost:8000/v1/chat/completions`），评测框架连这个口。

这也要求本地部署必须用 Serving 形态而非离线引包（见 vLLM / SGLang 部署文档）。

## 4. TPS 不能只看一个数

讨论中定的口径——固定条件、分开看指标：

| 指标 | 含义 |
|---|---|
| TTFT | 首 token 延迟，决定“多久开始出字” |
| TPOT / ITL | 每个后续 token 的间隔；单用户 TPS ≈ 1 / TPOT |
| 系统 Throughput | 并发下全系统总 tokens/s |
| E2E P50/P95/P99 | 端到端延迟分布，看尾部不看平均 |
| Goodput | 满足 SLO 前提下的有效吞吐 |

可比性条件：固定输入/输出长度、固定并发梯度、测前 warmup。云模型测到的是 API + 网络延迟且受限流影响，并发不要扫太高；本地模型才能测到不同并发下的真实系统 Throughput。性能工具方面：EvalScope 内置 perf 起步够用；更专业的压测有 GuideLLM、`vllm bench serve`、AIPerf（GenAI-Perf 的后继；LLMPerf 已归档）。

## 5. 自定义指标的四种做法

1. **确定性校验**：精确匹配、正则、JSON Schema、代码 pass@k、工具调用正确性——能用规则判的不要用模型判。
2. **文本指标**：BLEU / ROUGE / F1、embedding 相似度。
3. **LLM-as-Judge**：给裁判模型一份 rubric（如正确性 0–5、是否幻觉、格式、语气），适合开放题；裁判本身要校准。
4. **自定义 Python 业务函数**：把业务规则写成打分函数接进框架。

场景题库建议：每个核心场景 100–300 题，每题带 id、场景标签、输入、期望输出/参考答案、难度；每个场景定一个主指标 + 一个 Judge rubric。

## 6. EvalScope 落地（starter kit 要点）

- 版本：核对时为 **v1.15.0**（2026-11-13 发布），要求 Python >= 3.11。安装：`pip install evalscope`，压测加 `evalscope[perf]`，看板加 `evalscope[app]`。
- 能力评测（云/本地同一条命令，只换 model 与 api-url，先 `--limit 5` 冒烟）：

```bash
evalscope eval \
  --model YOUR_MODEL \
  --api-url $OPENAI_API_BASE_URL \
  --api-key $OPENAI_API_KEY \
  --eval-type openai_api \
  --datasets gsm8k --limit 5
```

- 自定义数据走 `data_collection` + JSONL（`local_path` 指定）。注意：JSONL 的确切字段随题型而异（选择/问答与工具调用不同，工具调用的核心字段是 `messages` / `tools` / `should_call_tool`），先用 5 题冒烟确认题型跑通，再扩到 100–300 题。
- 性能压测（starter 扫法）：

```bash
evalscope perf \
  --parallel 1 8 32 --number 20 50 100 \
  --model YOUR_MODEL \
  --url http://127.0.0.1:8000/v1/chat/completions \
  --api openai --dataset random \
  --max-tokens 256 --min-tokens 256 \
  --min-prompt-length 512 --max-prompt-length 512 \
  --stream --warmup-num 8
```

- 结果看板：`evalscope app`。
- 选型打分权重（讨论定版）：**标准分 20% + 场景分 60% + 性能分 20%**，最后画质量分 vs 单用户 TPS vs 并发 TPS vs 显存/成本的对照表——往往不是最大的模型最合适。

## 7. 待补的输入（定版配置还差这些）

1. 云模型清单（哪几家 API、模型名）；
2. 本地模型清单 + 部署方式（vLLM / SGLang）+ 显卡型号与数量（决定 TP 与单卡/多卡分支，见部署文档）；
3. 2–3 个核心场景（代码 / 问答 / RAG / 工具调用 / 长文本等）。

补齐后即可把 starter kit 的占位符替换为真实值，生成定版的统一评测配置。
