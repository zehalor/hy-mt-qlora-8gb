# 机器翻译课程术语模型

这是在腾讯 Hy-MT2-1.8B 上进行的 QLoRA 领域微调。基础权重冻结，训练 q/k/v/o 投影中的低秩适配器。它不是从零训练的通用翻译基础模型。

## 数据在哪里

- `data/train.jsonl`：600 条训练样本。
- `data/validation.jsonl`：32 条验证样本，用于选择检查点。
- `data/test.jsonl`：64 条领域测试样本。
- `data/general.jsonl`：24 条日常及多语言检查样本。
- `data/glossary.json`：60 个领域术语。
- `data/manifest.json`：来源、划分、数量与文件 SHA-256。

语料是 AI 辅助整理的合成双语句子，由 `build_data.py` 生成，不是下载的公开真实平行语料。训练集使用释义和模板；验证、测试语句另行撰写。先按句对划分，再展开两个翻译方向。跨划分术语可以相同，测试考察新句子中的已知术语使用。不能将它称为独立人工质量基准。

## 8GB 实测与配置

`runs/smoke256/` 与 `runs/smoke512/` 保存固定填充长度的试跑结果和显存曲线。256 长度完成 16 次样本计算、4 次优化器更新；512 长度完成 8 次样本计算、2 次更新。512 适配器还完成了重载、参数哈希比对和生成核对。

配置：NF4、双重量化、BF16 计算、LoRA rank 8、alpha 16、dropout 0.05、SDPA、梯度检查点、微批量 1。全部参数在 GPU，没有 CPU offload。可训练参数 3,407,872，约占 0.19%。正式训练最大长度 256，累积 8 次后更新一次，120 次更新；仅按验证损失选择最佳检查点。

整卡显存通过 NVML 每 100ms 采样，包含桌面和其他进程。PyTorch 的 allocated/reserved 是另一种统计口径，不要混为一谈。短序列实测能训练，不代表任意序列长度和批量都能训练。

## 本机复现

以下命令从 `translator` 目录运行。先按[环境准备](../README.md#复现训练与评估)安装依赖并下载训练基础模型。

```powershell
python training/build_data.py
.venv-train/Scripts/python.exe training/train.py --smoke --max-length 256 --steps 4 --accumulation 4 --output training/runs/smoke256
.venv-train/Scripts/python.exe training/train.py --smoke --max-length 512 --steps 2 --accumulation 4 --output training/runs/smoke512
.venv-train/Scripts/python.exe training/train.py --max-length 256 --steps 120 --accumulation 8 --lr 0.0001 --output training/runs/domain
.venv-train/Scripts/python.exe training/evaluate_model.py --adapter training/runs/domain/best_adapter
.venv-train/Scripts/python.exe runtime/llama-source/convert_lora_to_gguf.py --base models/Hy-MT2-1.8B-HF --outfile models/mt-domain-lora.gguf --outtype f16 training/runs/domain/best_adapter
```

训练时先关闭翻译服务，避免重复占用显存。正式模型从原始权重重新开始，不接着训练试跑适配器。重新运行会覆盖对应目录，保留结果时请使用不同的 `--output`。

原始 HF 基础模型位于 `../models/Hy-MT2-1.8B-HF/`，固定版本和 SHA-256 见 `base_model_source.json`。原始模型需要约 4.08GB 磁盘空间；`.venv-train`、基础权重和推理依赖不应作为源代码一起提交。

转换完成后，运行 `python -X utf8 app.py` 并保持该窗口打开。确认网页显示“本地模型就绪”，再另开一个位于 `translator` 的终端执行：

```powershell
.venv-train/Scripts/python.exe training/evaluate_deployment.py
.venv-train/Scripts/python.exe training/plot_results.py
.venv-train/Scripts/python.exe training/finalize_model.py
```

评估时不要同时在网页提交翻译。`plot_results.py` 同时读取 NF4 与 Q8 结果；`finalize_model.py` 打包已选定的适配器，不会再次训练。

## 评估与模型输出

下面的训练目录由脚本生成。仓库保留训练曲线和实测指标，选定权重放在 `../models/mt-domain-peft/`。

- `runs/domain/best_adapter/`：按验证损失选择的 PEFT 适配器。
- `runs/domain/adapter/`：最后一步的适配器，未必是最佳检查点。
- `runs/domain/history.json`：训练损失和验证损失。
- `runs/domain/gpu_memory.csv`、`summary.json`：显存和训练统计。
- `results/evaluation/`：NF4 训练环境的完整逐句预测与分方向指标。
- `results/deployment_evaluation/`：实际 Q8_0 部署的完整逐句预测与指标，本次课程术语实验的主结果。
- `results/report_data.json`：报告、图表、PPT 共用的实测摘要。

每组受控质量评估使用相同基础权重、提示与解码设置，只切换适配器，并且不给术语提示。主指标是逐句平均 chrF++，另记录指定术语的规范化字符串匹配。二者均不是翻译正确率。模型只有小规模合成语料上的结果，不声称通用质量全面提升。两组量化环境使用同一批测试输入，不是两份独立测试集。

| 环境与指标 | 基础 | 微调 |
|---|---:|---:|
| Q8 部署：领域 chrF++ | 60.03 | 64.12 |
| Q8 部署：指定术语匹配 | 55/82 | 70/82 |
| Q8 部署：日常及多语 chrF++ | 65.47 | 63.92 |
| NF4 训练环境：领域 chrF++ | 58.35 | 64.43 |
| NF4 训练环境：指定术语匹配 | 51/82 | 77/82 |

日常及多语检查中强制开启适配器是退化诊断；网页只允许明确中英方向启用领域模式。检查点只根据验证损失选择，没有根据上述测试结果重新训练。部署功能检查另存在 `../results/deployment_check.json`。

转换源码固定在 llama.cpp b12110。启动应用后，“通用翻译”保持 12 种语言入口，“课程术语”要求明确选择中英双向。两种模式共享同一基础模型，领域模式叠加本项目的适配器。
