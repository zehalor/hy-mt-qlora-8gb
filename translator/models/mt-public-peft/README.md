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

# 机器翻译公开语料适配器

在腾讯 Hy-MT2-1.8B 上完成的 QLoRA 微调。训练的是低秩适配器，基础多语言能力来自开源底座；本适配器必须与相应基础模型配合使用。

训练数据来自 [News Commentary v18.1](https://data.statmt.org/news-commentary/README)，固定抽取 10000 个中英句对，展开为 20000 条训练样本。另留 400 验证、500 新闻测试，按文档划分和规范化去重。额外 500 条 FLORES-200 devtest 仅用于测试，并未训练。训练原文和参考译文是公开真实平行文本，不是 AI 合成句子。

## 训练和资源

NF4 + 双重量化，BF16 计算，rank 8 / alpha 16 / dropout 0.05，q/k/v/o 投影。梯度检查点、微批量 4、累积 4、学习率峰值 2e-5、1250 次更新。实际长度 37–291 词元，最大上限 384。可训练参数 3,407,872，约 0.19%。

仅按验证损失选择第 1250 步，验证损失 3.0052 → 1.3753。本机 RTX 4070 Laptop 8GB，正式训练整卡采样峰值 7671.8 MiB，用时 55.6 分钟，全部参数 CUDA、无 CPU offload。NVML 每100ms采样，包含桌面。

## 实际 Q8 部署评估

同一基础权重、同一提示及贪心解码，不给术语提示。三个条件只切换适配器。逐句平均 chrF++：

| 测试集 | 基础模型 | 原600样本适配器 | 本适配器 |
|---|---:|---:|---:|
| 新闻 500 条 | 40.30 | 40.71 | 41.65 |
| FLORES 500 条 | 42.97 | 43.69 | 43.77 |
| 旧课程术语 64 条 | 58.66 | 61.65 | 59.35 |
| 旧日常/多语 24 条 | 66.63 | 63.41 | 65.78 |

chrF++ 衡量参考表达相似度，不是翻译准确率。新闻和 FLORES 是公开真实语料；旧课程和日常检查仍为合成样本。完整逐句记录、各方向指标、配对重采样区间见 training/results/public_evaluation/。

新闻训练存在领域偏好和对齐噪声，不能假定所有句子、所有语言都会变好。划分独立于本项目微调，但基础模型完整预训练数据未知，不能排除其接触过公开基准。未根据测试结果重新训练或选择检查点。

## 使用与来源

PEFT 文件 adapter_model.safetensors 与 adapter_config.json；基础版本 9a341cd1b679d3efd23b46e847b01745a71ed792。GGUF 文件 models/mt-public-lora.gguf 用于现有 Q8_0 底座。只在明确中英方向选择本适配器，其余语言继续使用基础模式。

基础模型为 Apache-2.0，来源 https://huggingface.co/tencent/Hy-MT2-1.8B 。News Commentary 包装 CC0、原文权利保留，本项目用途为课程研究；引用 WMT23 Findings。FLORES-200 为 CC-BY-SA 4.0，引用 NLLB Team (2022)。数据说明和文件摘要见 training/data_public/manifest.json。
