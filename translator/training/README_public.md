# 公开真实语料扩展训练

本轮使用 WMT News Commentary v18.1 的中英平行文本。原始文件含 443,677 个非空句对；清理明显语言、长度及字符问题后，以固定随机种子抽取 10,000 个句对，展开为 **20,000 条双向训练样本**。没有用模型生成这些原文或参考译文。

News Commentary 是新闻评论领域的对齐文本，不代表所有日常领域。公开真实语料也可能存在对齐偏差、上下文依赖或其他正确译法。基础模型的完整预训练数据未知，本文中的“未用于训练”仅指没有用于本项目的微调。

## 文件与划分

| 文件 | 数量 | 用途 |
|---|---:|---|
| `data_public/train.jsonl` | 20,000 | 10,000 个句对，中英双向微调 |
| `data_public/validation.jsonl` | 400 | 200 个句对，只用于选训练检查点 |
| `data_public/test.jsonl` | 500 | 250 个新闻句对，训练后测试 |
| `data_public/flores_test.jsonl` | 500 | 固定抽取的 250 个 FLORES-200 devtest 句对，测试其他内容 |

官方新闻 TSV 中的空行标记文档边界。先按文档划分，再抽取句对；两个翻译方向保持在同一组。将 Unicode 规范化、忽略空白及标点后的重复句子排除，并排除与完整 FLORES dev/devtest 的重复输入。原始行号、文档号、来源保留在 JSONL 中。FLORES 只用于测试，不参与训练或检查点选择。

`data_public/manifest.json` 记录来源、文件 SHA-256、清理统计、划分和词元长度。训练样本提示与目标合计为 37–291 词元，平均 78.52，95% 分位数为 123。最大长度上限 384；不截断目标译文。

## 来源与引用

- [News Commentary 官方说明](https://data.statmt.org/news-commentary/README)及 [WMT23 数据说明](https://www2.statmt.org/wmt23/translation-task.html)。v18.1 改进了提取与对齐。数据包装采用 CC0，原始文本权利仍归原作者；本项目用于课程研究，保留来源说明。
- [FLORES-200 官方说明](https://github.com/facebookresearch/flores/tree/main/flores200)：人工翻译评估集，CC-BY-SA 4.0。引用 NLLB Team, *No Language Left Behind: Scaling Human-Centered Machine Translation*, 2022。
- 新闻来源引用 Kocmi et al., *Findings of the 2023 Conference on Machine Translation (WMT23): LLMs Are Here but Not Quite There Yet*, 2023。

下载到 `data_public/raw/`，本轮使用的压缩文件约 52.5MB 和 25.6MB。SHA-256 是本项目下载后计算并固定的文件指纹，不称为发布方提供的签名。

## 训练配置与复现

从原 Hy-MT2-1.8B 基础权重创建新适配器，保留早先的 600 条样本适配器。NF4、双重量化、BF16、LoRA rank 8 / alpha 16、q/k/v/o 投影、梯度检查点与 SDPA。只训练约 340.8 万参数，未将其他语言列为本轮已训练语言。

本轮每批 4 条、梯度累积 4，有效批量 16；学习率峰值 2e-5，预热后线性降低，AdamW。已完成 1,250 次更新，完整处理 20,000 条样本。按长度分桶减少填充，每 250 步计算验证损失，并保留最低验证损失的权重及可恢复检查点。测试集不参与这个决定。

384 词元固定填充、每批 4 条的试跑已完成 4 次更新：整卡峰值 **7,020.4 MiB（6.86 GiB）**，Torch 分配峰值 4,752.6 MiB。正式训练采用动态填充，已完成全部 20,000 次样本计算，用时 **3338.96 秒（55.6 分钟）**，整卡峰值 **7671.8 MiB（7.49 GiB）**，Torch 分配/保留峰值分别为 **4154.8 / 5810.0 MiB**。全部参数位于 CUDA，没有 CPU offload；完整记录在 `runs/public_v1/summary.json` 和 `gpu_memory.csv`。初始验证损失 **3.00517**，最佳第 **1250** 步为 **1.37534**。NVML 每 100ms 采样整卡占用，包含桌面。训练程序限制 Torch 分配额度并检查 7,800 MiB 整卡预算；其他 GPU 程序的占用仍会影响可用余量。

先按[环境准备](../README.md#复现训练与评估)配置环境和模型，关闭翻译服务后在 `translator/` 运行以下命令。

```powershell
.venv-train/Scripts/python.exe training/download_public_data.py
.venv-train/Scripts/python.exe training/prepare_public_data.py
python reproduce.py audit
.venv-train/Scripts/python.exe training/train_public.py --smoke --micro-batch 4 --accumulation 1 --steps 4 --output training/runs/public_smoke_b4_384
.venv-train/Scripts/python.exe training/train_public.py --micro-batch 4 --accumulation 4 --steps 1250 --lr 0.00002 --eval-every 250 --output training/runs/public_v1
```

如果已有检查点后中断，使用同一配置加 `--resume`，从最近一个每 250 步保存的检查点恢复。恢复后的 summary 统计当前进程的耗时和显存，不能把它当作所有进程累计值。复现实验建议指定新的输出目录，避免覆盖本次实测。

## 训练后评估

```powershell
.venv-train/Scripts/python.exe runtime/llama-source/convert_lora_to_gguf.py --base models/Hy-MT2-1.8B-HF --outfile models/mt-public-lora.gguf --outtype f16 training/runs/public_v1/best_adapter
.venv-train/Scripts/python.exe training/evaluate_public.py --output training/replay/evaluation
```

评估程序自行启停本机 7861 端口的推理服务，因此评估时也要关闭网页服务。比较三种条件：Q8 基础模型、原 600 条样本适配器、新公开语料适配器；同一提示、贪心解码、无术语提示，明确设置两个适配器的开关。

主指标为逐句平均 chrF++；各翻译方向另记录 corpus chrF++ 与 SacreBLEU。新闻和 FLORES 分开报告，并按双语句对进行配对 bootstrap，不能把反向句子当成独立样本翻倍计算。旧的 64 条术语和 24 条日常/多语合成检查用于观察退化，单独标明来源。这次复测的译文、截断情况及指标保存在 `replay/evaluation/`。

系统已接入“公开语料 · 中英 QLoRA”模式，并保留通用及原课程术语模式。通用仍为默认，其他语言不启用中英适配器。

## 已完成的评估结果

| 测试内容 | 基础模型 | 原600样本 | 公开语料20,000样本 |
|---|---:|---:|---:|
| 新闻公开测试（500条） | 40.30 | 40.71 | 41.65 |
| FLORES公开测试（500条） | 42.97 | 43.69 | 43.77 |
| 旧课程术语检查（64条） | 58.66 | 61.65 | 59.35 |
| 旧日常/多语检查（24条） | 66.63 | 63.41 | 65.78 |

共3264条译文，无截断。新闻新模型相对基础增加1.34分，相对600样本增加0.94分；FLORES相对基础增加0.80分，相对600样本仅增加0.08分、配对区间跨零。课程术语仍是原600样本模型更合适。不能把chrF++当作翻译准确率。

最佳权重在 `../models/mt-public-peft/`，部署格式为 `../models/mt-public-lora.gguf`，详细模型卡和SHA-256见该目录及 `../results/public_model_manifest.json`。图表与报告数据在 `results/public/`。
