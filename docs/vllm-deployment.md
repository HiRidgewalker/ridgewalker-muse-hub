# vLLM 部署大语言模型 — 讨论总结

> 来源：2026-12-01 与 Muse 的系列讨论（CLI vs Python、多卡并行、量化、部署考量清单、调度参数、max_tokens 机制、MoE、注意力头与 KV 头）。
> 定位：部署一个模型本质是在做一组取舍——质量、显存、延迟、吞吐、成本不可能全拉满。本文按决策顺序整理。

## 1. 部署方式：CLI 是主流，Python 引包是离线/嵌入

- **CLI Serving（主流）**：装好 vLLM 后 `vllm serve <model>` 直接起一个 OpenAI 兼容的 HTTP 服务（默认 `http://localhost:8000`，接口 `/v1/chat/completions`），也可以用官方 Docker 镜像。生产环境（Docker / K8s / Helm）本质也是把这条命令作为入口，参数走命令行或环境变量。
- **Python 引包（离线/嵌入）**：`from vllm import LLM, SamplingParams`，在进程内直接调 `.generate(...)`。适合批量离线推理、数据合成、内部评测脚本、需要在推理前后插入自定义逻辑的场景，不对外暴露 API。
- **关键判断**：要测真实线上性能（TTFT / TPOT / TPS）必须用 CLI Serving 模式——离线模式测的是进程内批量吞吐，和线上并发、排队、网络、流式返回不是一回事，结果会失真。

## 2. 多卡并行：先算显存，再选切法

粗算公式：

```text
权重占用 ≈ 参数量 × 每参数字节数（BF16 2 字节，FP8 1 字节，INT4 约 0.5 字节）
需要卡数 ≈ (权重 × 1.2 预留 + KV Cache) / (单卡显存 × 0.9)
例：32B BF16 ≈ 64GB 权重 → 2 张 80GB 舒服；70B BF16 ≈ 140GB → 4×80GB 实际
```

| 并行方式 | 切法 | 适用 |
|---|---|---|
| TP（张量并行） | 每层横切到多卡 | 单卡放不下、单机多卡能放下时的首选；TP 值 = 卡数 |
| PP（流水线并行） | 按层切到不同节点 | 单机放不下、跨节点时与 TP 组合（总卡数 = TP × PP） |
| DP（数据并行） | 整个模型复制多份 | 模型已能装下、要靠副本提总吞吐时 |
| EP（专家并行） | MoE 的专家分布到多卡 | MoE 模型的高吞吐布局 |

多节点时 vLLM 官方多节点写法是 `--nnodes 2 --node-rank 0 --master-addr <head地址>`（另一节点改 `--node-rank 1` 并加 `--headless`），TP 偏好 NVLink 互联，纯 PCIe 通信开销大。

## 3. 量化与精度

| 方案 | 显存 vs BF16 | 质量损失 | 适用 |
|---|---|---|---|
| BF16 原版 | 100% | 无 | 基线，显存够时首选 |
| FP8（权重+激活） | 约 50% | 很小，接近无损 | H100/H200/Blackwell 等新卡首选，老卡不支持 |
| INT8 | 约 50% | 小 | 不支持 FP8 的卡 |
| AWQ / GPTQ INT4 | 约 25% | 需实测 | 需要预量化权重文件，显存最紧时 |

- vLLM 支持 GPTQ、AWQ、FP8、INT8、INT4、AutoRound 等；**量化要用预量化仓库，不要指望启动参数现场转换**（见第 9 节的纠正案例）。
- KV Cache 可单独量化：`--kv-cache-dtype fp8` 约省一半 KV 显存，换更长上下文/更高并发，质量影响很小。
- 任何量化上线前，必须用自己的场景题回归质量，不能只看公开跑分。

## 4. 部署考量清单（决策顺序）

1. **硬件与显存预算**：GPU 型号/显存/带宽（带宽决定 Decode TPS 上限，算力决定 Prefill/TTFT）、NVLink vs PCIe、CPU/内存/磁盘。总显存 = 权重 + KV Cache + 激活/运行时 + CUDA Graph，KV Cache 通常是权重之后最大的显存消费者。
2. **精度与量化**：见第 3 节。
3. **并行策略**：TP / PP / DP / EP，见第 2 节与第 8 节的头数约束。
4. **上下文与 KV Cache**：`--max-model-len` 与并发抢同一块 KV 池；GQA / MLA 架构的 KV 远小于老 MHA，同显存并发差几倍。
5. **吞吐 vs 延迟调度**：`--max-num-seqs`、`--gpu-memory-utilization`（典型 0.85–0.92）、Chunked Prefill、Prefix Caching、Speculative Decoding、Continuous Batching / PagedAttention。
6. **流量画像与 SLO**：输入/输出长度分布、TTFT / TPOT / P99 目标、Goodput（满足 SLO 的有效吞吐）。
7. **模型适配细节**：tokenizer / chat template、tool-call 与 reasoning 解析器、`--trust-remote-code`、许可证。
8. **服务与运维**：容器/K8s、DP 副本负载均衡、健康检查/指标/日志、限流、灰度与热更新、多模型/多 LoRA。
9. **安全与成本**：API Key、网络隔离、日志隐私、电费/云成本。

原则：以上任何一项变更，都要重跑一遍场景质量评测 + TPS 压测（见模型测评文档）。

## 5. 三个调度参数（重点）

### 5.1 `--max-num-seqs`：最多多少个请求同时在跑

同一时刻最多被调度进 running batch 的序列数上限，1 个请求 ≈ 1 条 sequence（开了 `n=4` 并行采样时一个请求占 4 条）。它是**上限不是固定批大小**：vLLM 用 Continuous Batching，请求不需要同时到达——新请求到达后只要未超上限、KV 够、token 预算够，就能在下一个调度步做 Prefill 并加入正在 Decode 的批次；某个请求结束立即空出位置，排队请求补进。

### 5.2 `--max-num-batched-tokens`：一步最多处理多少 token

一个调度步内所有请求合计的 token 预算。Decode 时每条请求一步只占 1 个 token；Prefill 时新请求按 Prompt 长度占预算，长 Prompt 超出部分会被 Chunked Prefill 切到下一步，避免堵死其他人。调大：长 Prompt 的 TTFT 低、吞吐高，但 Decode 抖动大；调小：延迟稳，但长 Prompt 要分多步。

### 5.3 `--max-model-len`：单个请求最长多少 token

单条请求的总长上限 = 输入 Prompt token + 输出 token，不能超过模型原生上下文。它决定单条请求 KV Cache 的潜在占用，与并发抢资源（vLLM 按需分页分配，不会预先按此值占满）。

```text
实际并发 ≈ min( max-num-seqs, KV Cache 总量 ÷ 每条请求实际长度 )
```

### 5.4 与 API 请求参数的关系

```text
模型原生上下文 ≥ 服务端 --max-model-len ≥ 单次请求 prompt 长度 + 请求的 max_tokens
```

例：`--max-model-len 32768`，prompt 31000 token 时输出最多只剩 1768 token 的额度，prompt 本身超 32768 则直接被拒。API 不传 `max_tokens` 时默认生成到 EOS 或用完剩余额度，可能长时间占用 KV，线上应要求客户端显式传合理值。

## 6. max_tokens 的生效机制：业务提出、引擎执行、模型无感

- **业务/客户端层**在请求里写 `max_tokens=1024`，只是表达意愿；自有网关还可再套一层更严的上限。
- **API 服务层**校验 prompt + max_tokens 不超过 `--max-model-len`，并翻译成引擎的 `SamplingParams.max_tokens`。
- **推理引擎层**每生成 1 个 token 计数，到上限直接停并释放 KV，返回 `finish_reason="length"`（自然结束是 `"stop"`，即模型自己生成了 EOS）。
- **模型层**只负责算下一个 token 的概率分布，不知道 max_tokens 存在，也不会自己数数。同类的采样参数（temperature、top_p、stop 等）都是这个机制。

**为什么强模型到上限时看着平滑、弱模型突兀截断**：强模型通常根本没撞上限——它有隐性的篇章规划、EOS 时机校准好、指令微调养成了按问题复杂度估篇幅的习惯，在上限前就自己写完并打出 EOS（`finish_reason=stop`，`completion_tokens < max_tokens`）。弱模型啰嗦、重复、EOS 概率不升，一直写到被引擎在句中/代码块中拔线（`finish_reason=length`，`completion_tokens` 与 max_tokens 一字不差）。可用这两个字段自行验证。

**在 prompt 中注入长度预算是另一条软通道**：如“请在 800 token 左右答完并给出结论”，模型能在生成前做篇幅分配、结构取舍、提前收束。但它是软约束——模型数不清 token（用字数表达比 token 更准）、要留余量（硬上限 1024 就在 prompt 里说 800）、执行力仍取决于模型能力；且注入只能发生在生成开始前，单次 Decode 中途无法再塞提醒。生产最稳的组合：参数给硬上限防失控，prompt 给软预算让它体面说完。

## 7. MoE 架构：一个模型、一套 Decoder，多的是一层里的专家

- 稠密模型每层是 Attention + 一个 FFN；MoE 只把 FFN 换成「路由器 Gate + 一排专家 FFN」，每个 token 每层只被路由到 Top-K 个专家（如 256 选 8），结果加权合并。Attention、Embedding、LM Head 都是同一套、共享的。
- 专家不是完整模型：没有自己的 Attention、词表和输出头，单独拿出来生成不了任何东西。路由粒度是 token 级 + 层级（同一 token 在不同层可去不同专家），不是请求级分流——那是业务层的模型路由/级联，是另一回事。
- 本质交易是**用显存换计算**：总参数决定要装多少显存（所有专家必须全量加载），激活参数决定每个 token 的计算量。例：Qwen3.8-Max 总参 2.4T、激活约 95B。代价是部署门槛被总参数卡死，且专家跨卡时有 All-to-All 通信，这就是 `--enable-expert-parallel` 的由来。

## 8. 注意力头、KV 头与 TP 的整除约束

TP 切 Attention 的方式是按头分卡，一个头是不可再分的最小单位（其 Q/K/V 必须在同一卡上算完），所以：

```text
TP 必须整除 num_attention_heads（Q 头数）
TP 还必须整除 num_key_value_heads（KV 头数）——这个通常先卡住
```

- GQA 模型里 Q 头与 KV 头绑定成组（如 48 个 Q 头 + 8 个 KV 头 = 8 组，每组 6 个 Q 头共用 1 个 KV 头），一整组必须落在同一张卡：每步 Decode 都要读该组的全部历史 KV，拆组意味着每层每 token 跨卡取 KV，延迟不可接受。从矩阵看也一样：K 投影输出维度 = KV 头数 × head_dim（如 8×128=1024），TP=16 时每卡只分到 64 = 半个头，算不出完整的 Q·K。
- 因此 **TP 的有效上限 = KV 头数**。TP 超过后 vLLM 用 KV 复制兜底（两卡各存一份同一 KV 头）：能跑，但 KV Cache 存两遍、显存不再随卡数下降，收益断裂。
- 查头数看权重仓库的 `config.json`：`num_attention_heads`（Q 头）、`num_key_value_heads`（KV 头，老式 MHA 模型没有此字段，即 KV 头 = Q 头）、`hidden_size`（`head_dim = hidden_size ÷ num_attention_heads`，有显式 `head_dim` 字段时以它为准）。多模态模型要看 `text_config` 里的字段；DeepSeek 类 MLA 模型没有传统 KV 头（是 `kv_lora_rank` 等），不适用这套切法；闭源 API 模型不公开 config，无从查起。
- 常用命令：网页打开 HF/ModelScope 的 `config.json` 搜索字段名；本地 `grep -E "num_attention_heads|num_key_value_heads" <模型目录>/config.json`；或 `transformers.AutoConfig.from_pretrained(...)` 只下 config 读取。

## 9. 案例与纠正：Qwen3.8-Max 的部署模板

曾给出过一份 TP8+PP2 + `--quantization fp8` 的模板，后经官方 vLLM Recipe（recipes.vllm.ai/Qwen/Qwen3.8-2.4T-A95B）核对纠正，要点如下（避免重蹈）：

- 尺寸与卡数：BF16 4.45 TiB 需 24×B300 或 48×H200；FP8 2.27 TiB 是 16 卡 TP16 跨 2 节点；只有 NVFP4（1.32 TiB）是 8 卡 TP8 布局。
- 量化用预量化仓库：FP8 用 `Qwen/Qwen3.8-2.4T-A95B-FP8`，NVFP4 用 `Inferact/Qwen3.8-2.4T-A95B-NVFP4`，不要用 `--quantization fp8` 现场转。
- 工具解析器是 `--tool-call-parser qwen3_coder`（配 `--enable-auto-tool-choice`），不是 `qwen3_xml`；`--reasoning-parser qwen3` 正确。
- EP 是高吞吐 FP8 布局（TP4·DP4 + EP16，`--moe-backend flashinfer_trtllm`）才用；PP 只是后备。
- 前置版本 vLLM >= 0.28.0、transformers >= 5.4.0；原生上下文 262,144。
- 可加 MTP 投机解码：`--speculative-config '{"method":"mtp","num_speculative_tokens":3}'`，官方称约 2.3 倍单用户输出速率。
- 没有 8×B300 / 16×H200 级硬件时，Max 应走 API 测评，本地改跑同代小模型。

同代单卡落地方案 Qwen3.8-27B（27B 稠密）已按卡分三支核对：A) Blackwell 32GB（5090）用 NVFP4 仓库、TP=1、`--max-model-len 32768`、KV FP8、必须 `--enforce-eager`、MTP；B) 24GB（3090/4090）用 W4A16 AutoRound 仓库（19.5GB）、`--max-model-len 8192`、`--gpu-memory-utilization 0.95`；C) 48GB+ 用官方 FP8 仓库、`--max-model-len 65536` 起步。以上为对 recipe/权重卡的文本核对，未做实机启动验证，真实 TPS 需用 EvalScope perf 实测。

## 10. 带行内注释的命令长什么样（说明版式）

```bash
vllm serve <模型仓库或本地目录> \   # 模型标识
  --host 0.0.0.0 --port 8000 \       # OpenAI 兼容接口监听
  --served-model-name my-model \     # 对外暴露的模型名
  --tensor-parallel-size 4 \         # TP，须整除 Q 头且整除 KV 头
  --max-model-len 32768 \            # 单请求总长上限（输入+输出）
  --max-num-seqs 32 \                # 最大并发序列数
  --max-num-batched-tokens 8192 \    # 单步 token 预算
  --gpu-memory-utilization 0.92 \    # 每卡显存使用上限
  --kv-cache-dtype fp8 \             # KV Cache 用 FP8 省显存
  --enable-prefix-caching \          # 重复前缀复用 KV
  --reasoning-parser qwen3 \         # 思考内容与正文分开返回（按模型选）
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder     # 工具调用解析器（按模型选）
```

注：shell 中行尾 `\` 后加 `#` 注释会断续行，此为阅读版式，实际执行时去掉注释。
