# vLLM 使用记录

本文件记录 **vLLM 0.36.0** 的离线推理检查，覆盖：

1. `Qwen/Qwen3.5-0.8B` base；
2. base + SFT LoRA adapter（`outputs/fixed_sft_08b/checkpoint-50`）。

目的是验证 Qwen3.5 的 vLLM 加载路径、LoRA serving、与 Hugging Face generation 的语义一致性以及吞吐差异。它是单独的工程验证，不改变主报告使用的 Hugging Face 评测协议。

## 环境

- GPU：单张 NVIDIA GeForce RTX 4090 24GB
- Driver：580.105.08（CUDA 13）
- Python：3.11（conda 环境）
- vLLM：0.36.0
- PyTorch：2.14.0+cu130
- Transformers：5.27.1
- 数据：`data/processed/newtool_val.jsonl`（ToolShift-200）
- 解码：greedy，`max_new_tokens=256`
- vLLM：`gpu_memory_utilization=0.80`，`enforce_eager=True`
- LoRA：r=16、alpha=32；通过 `--adapter` 加载，未合并到 base

模型权重从 ModelScope 的公开仓库下载；vLLM 0.36 需要 CUDA 13，旧 3090 机器的 driver 550/CUDA 12.4 无法运行该版本。

## Base 结果

| engine | format | legal | tool-name exact | semantic exact | eval time (200) | throughput |
|---|---:|---:|---:|---:|---:|---:|
| Hugging Face, batch 4 | 100.0% | 100.0% | 89.5% | **81.5%** | 169.61s | 1.18 prompts/s |
| vLLM 0.36.0 | 100.0% | 100.0% | 89.0% | **81.5%** | 4.42s | 45.21 prompts/s |

- 两引擎的 semantic exact 都是 **163/200 = 81.5%**。
- format 和 legal 都是 100%；tool-name exact 有 1 个 prompt 差异（89.5% vs 89.0%）。
- vLLM 的 200 条评测约 **38×** 快于本次 HF batch-4；这不是通用的 HF/vLLM 加速比，因为本环境 HF 回退到了 PyTorch 参考实现（缺少 `causal_conv1d` / `flash-linear-attention` 优化内核），而 vLLM 使用编译好的推理路径。
- vLLM 缓存后的 engine load 时间为 26.0s；第一次运行因 FlashInfer 采样 JIT 编译耗时约 239s，该首次编译时间不计入 eval time。

## SFT LoRA 结果

| engine | format | legal | tool-name exact | semantic exact | eval time (200) | throughput |
|---|---:|---:|---:|---:|---:|---:|
| Hugging Face + LoRA, batch 4 | 100.0% | 100.0% | 100.0% | **86.5%** | 188.78s | 1.06 prompts/s |
| vLLM 0.36.0 + LoRA | 100.0% | 100.0% | 100.0% | **87.0%** | 9.31s | 21.49 prompts/s |

- semantic exact 相差 **1 个 prompt**（HF 173/200，vLLM 174/200）；format、legal、tool-name exact 都是 100%。
- vLLM LoRA 的 200 条评测约 **20×** 快于本次 HF batch-4。
- vLLM LoRA 开启后的 eval 吞吐约 21.5 prompts/s，低于 base 的 45.2 prompts/s；这部分来自 LoRA 路径开销，本实验没有继续调优。
- vLLM LoRA 缓存后的 engine load 时间约 25.8s。
- 适配器是 `fixed_sft_08b/checkpoint-50` 的 LoRA adapter，不是 merged 模型。

## 复现

Base：

```bash
python scripts/evaluate_vllm.py \
  --model-path "$MODEL" \
  --tokenizer "$MODEL" \
  --data data/processed/newtool_val.jsonl \
  --output outputs/vllm_eval/base_newtool_val.json \
  --predictions outputs/vllm_eval/base_newtool_val.jsonl \
  --enforce-eager
```

SFT LoRA：

```bash
python scripts/evaluate_vllm.py \
  --model-path "$MODEL" \
  --tokenizer "$MODEL" \
  --data data/processed/newtool_val.jsonl \
  --adapter "$ADAPTER" \
  --output outputs/vllm_eval/lora_newtool_val.json \
  --predictions outputs/vllm_eval/lora_newtool_val.jsonl \
  --enforce-eager
```

`scripts/evaluate_vllm.py` 使用项目自己的 prompt 渲染、gold-call 提取和指标函数；vLLM 只替换生成引擎。输出 JSON 记录 `vllm_version`、torch 版本、adapter path、load time、eval time 和吞吐。

## 可比性说明

此次检查使用 `Qwen3.5-0.8B` 的 tokenizer。原始报告的评测命令使用了 `Qwen3.5-4B` 的 tokenizer，因此这里的 base 绝对值（81.5）与报告中的 80.5、SFT 绝对值（86.5）与报告中的 86 各有 1 个 prompt 的差异。这里只把 **同一 checkpoint、同一 tokenizer 下的 HF vs vLLM** 作为引擎对比，不用它重写主报告的数值。

## 范围与后续

- 已完成：base 与 SFT LoRA 的单卡 vLLM 离线推理、输出对齐和吞吐记录。
- 未做：多卡 tensor parallel、merged SFT 模型对照、vLLM rollout 接入 GRPO、训练侧权重同步。
- 下一步若要补多卡/vLLM 经验：先做 2 卡 `--tensor-parallel-size 2` 的 base 吞吐对照，再考虑 vLLM rollout 与训练权重同步。

这次检查证明了：

1. vLLM 0.36.0 能加载 Qwen3.5 的 `Qwen3_5ForConditionalGeneration`；
2. vLLM 能加载 SFT LoRA adapter，并与 HF 的 semantic exact 保持 1 个 prompt 内的一致；
3. vLLM 的吞吐和加载路径可实际运行，而不只是停留在概念层面。
