---
base_model: tencent/Hy-MT2-1.8B
library_name: peft
language:
- zh
- en
tags:
- lora
- translation
---

# 机器翻译课程术语适配器

本模型为认知科学与类脑计算课程项目的 QLoRA 微调结果。基础模型是腾讯 Hy-MT2-1.8B，并非本项目从零预训练。适配器必须与相应基础模型配合使用。

## 训练

使用 AI 辅助整理的合成双语语料：60 个认知科学、神经网络及通信术语，600 条训练、32 条验证、64 条领域测试样本，另有24条日常/多语检查。逆向句对同组划分。训练使用释义及模板，验证/测试使用新句子；同一术语允许跨划分出现。

NF4 + 双重量化，BF16 计算，LoRA rank 8、alpha 16、dropout 0.05，q/k/v/o 投影，微批量1，累积8，120次优化器更新，梯度检查点。按验证损失选第 120 步。可训练参数3,407,872，约0.19%。

RTX 4070 Laptop 8GB 的正式训练整卡采样峰值 4569.0 MiB，NVML每100ms采样，包含桌面等其他进程。

## 受控评估

同一个实际部署的 Q8_0 基础模型，切换适配器；相同提示与贪心解码，不给术语表提示。

| 指标 | 基础 | 微调 |
|---|---:|---:|
| 64条领域测试，逐句平均chrF++ | 60.03 | 64.12 |
| 指定术语匹配率 | 67.07% | 85.37% |

chrF++是参考相似度，术语匹配衡量指定译法，均不是翻译准确率。合成参考与小样本限制了外推能力，未做独立人工评分。仅用于中英课程术语适配；不声称全面改善所有语言。完整部署逐句结果见 training/results/deployment_evaluation/predictions.jsonl；NF4训练环境的对照另保存在training/results/evaluation。

## 使用

PEFT格式为 adapter_model.safetensors 与 adapter_config.json；基础模型版本9a341cd1b679d3efd23b46e847b01745a71ed792。GGUF部署版本为 models/mt-domain-lora.gguf，需与原Q8_0基础模型一起加载。NF4训练评估与Q8部署不同，部署功能另作核对。

基础模型来源与许可证：https://huggingface.co/tencent/Hy-MT2-1.8B （Apache-2.0）。项目脚本、数据和测量记录保存在本项目training目录。
