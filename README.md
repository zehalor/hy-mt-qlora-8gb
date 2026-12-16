# 8 GB 显存上的中英机器翻译微调

在一张 **RTX 4070 Laptop 8 GB** 上，用 QLoRA 微调腾讯 Hy-MT2-1.8B，完成 20,000 条中英双向样本的训练，再把适配器接入本地翻译网页。正式训练耗时 **55.6 分钟**，整卡显存采样峰值 **7.49 GiB**。在独立划分的新闻测试集上，逐句平均 chrF++ 比基础模型提高 **1.34 分**。

项目重点是验证消费级显卡上的训练方案，并测量微调在不同文本上的收益和代价。仓库提供两套训练好的适配器、显存采样记录、评估结果和复现脚本。基础模型来自腾讯，本项目训练的是低秩适配器。

[启动网页](#启动网页) · [显存控制](#显存控制) · [翻译效果](#翻译效果) · [复现训练](#复现训练) · [代码与记录](#代码与记录)

![固定长度试跑与正式训练的显存峰值，以及正式训练期间的整卡显存变化](translator/training/results/public/memory.png)

## 启动网页

直接体验翻译可以跳过训练。实测环境为 Windows、Python 3.13 和 NVIDIA 显卡。下载脚本需要 Python 3.11 或更高版本及 curl，默认下载 Windows CUDA 版 llama.cpp 和约 1.91 GB 的 Q8_0 基础模型。下载后可离线翻译。

在仓库根目录打开 PowerShell，执行以下命令。后续示例均从 `translator/` 目录运行。

```powershell
cd translator
python -X utf8 reproduce.py inference
python -X utf8 app.py
```

打开 [http://127.0.0.1:7860](http://127.0.0.1:7860)，等待页面显示“本地模型就绪”。推理服务使用本机端口 7861。按 Ctrl+C 关闭服务，之后也可以双击 `start.cmd` 启动。

| 模式 | 适用场景 | 使用的权重 |
|---|---|---|
| 通用翻译 | 多语言日常文本，默认模式 | Q8_0 基础模型，两套适配器均关闭 |
| 课程术语 | 中英双向的专业术语和教学短句 | 基础模型加 600 条合成样本适配器 |
| 公开语料 | 中英双向的新闻和叙述文本 | 基础模型加 20,000 条公开样本适配器 |

通用模式提供中、英、日、韩、法、德、西、俄、葡、意、阿拉伯和越南语共 12 种语言。两种微调模式需要明确选择中文和英语的翻译方向。网页还支持术语提示、TXT 导入导出、段落保留和本地历史。

![本地网页用公开语料模式翻译含 overland travel 的英文句子](translator/results/machine-translation-ui.png)

## 显存控制

| 环节 | 实现 | 作用 |
|---|---|---|
| 权重存储 | 224 个线性模块用 4 位 NF4 和双重量化，计算采用 BF16 | 降低冻结权重的常驻显存 |
| 参数更新 | 在注意力的 Q、K、V、O 四个投影上加入 LoRA，秩为 8，alpha 为 16，dropout 为 0.05 | 只更新 3,407,872 个参数，约占总参数的 0.19% |
| 前向与反向 | 启用梯度检查点和 SDPA，训练时关闭 KV 缓存 | 用部分重算换取更低的激活存储开销 |
| 批处理 | 按长度分桶，批内动态填充，每批 4 条，累积 4 批再更新 | 减少无效填充，有效批量为 16 |
| 监测 | NVML 每 100 毫秒采样一次，训练循环检查 7,800 MiB 预算 | 记录包含桌面和其他进程在内的整卡占用 |

先用固定 384 词元做 4 步压力试跑，整卡峰值为 **6.86 GiB**。正式训练中，样本实际长度为 37 至 291 词元，全部参数位于 GPU，未使用 CPU 卸载。整卡峰值为 **7,671.8 MiB**，同期 PyTorch 分配峰值为 **4,154.8 MiB**，保留峰值为 **5,810.0 MiB**。三者统计范围不同。

8 GB 是本次硬件和参数组合的实测结果。采样可能漏掉短时峰值，后台应用、序列长度和批量也会影响能否完成训练。建议先关闭翻译服务和其他显存占用较大的应用，再执行压力试跑。

[压力试跑记录](translator/training/runs/public_smoke_b4_384/summary.json) · [正式训练配置](translator/training/runs/public_v1/config.json) · [整卡显存原始记录](translator/training/runs/public_v1/gpu_memory.csv) · [训练摘要](translator/training/runs/public_v1/summary.json)

## 翻译效果

三种模式使用同一个 Q8_0 基础模型、相同的提示和解码设置，关闭术语提示。每种模式翻译 1,088 条输入，共生成 3,264 条译文。表中是逐句平均 chrF++，分数越高表示译文与参考译文的字符和词组重合度越高，不能按正确率解读。

| 测试集 | 每种模式的输入数 | 通用 | 课程术语 | 公开语料 |
|---|---:|---:|---:|---:|
| News Commentary 新闻 | 500 | 40.30 | 40.71 | **41.65** |
| FLORES-200 跨领域 | 500 | 42.97 | 43.69 | **43.77** |
| 课程术语合成检查 | 64 | 58.66 | **61.65** | 59.35 |
| 日常与多语合成检查 | 24 | **66.63** | 63.41 | 65.78 |

**新闻文本的收益最明确。** 公开语料模式相对通用模式提高 1.34 分，按双语句对重采样 2,000 次得到的 95% 区间为 [0.82, 1.89]。在 FLORES 上，公开语料模式仅比课程术语模式高 0.08 分，区间为 [−0.49, 0.61]，现有结果不足以区分两者。两轮训练的语料类型和超参数也有变化，不能把差异全部归因于样本数量。

例如，FLORES 样例中的 *overland travel* 在通用译文中只体现为“之旅”，公开语料模式译为“陆路旅行”，保留了出行方式。单条译例只说明具体差异，专名、数字和术语仍需人工核对。

[完整分项指标与配对区间](translator/training/results/public_evaluation/summary.json) · [评估方法](translator/training/evaluate_public.py) · [译例与图表数据](translator/training/results/public/report_data.json)

## 复现训练

### 1. 准备环境与数据

以下命令在 Windows PowerShell 中运行。训练使用支持 BF16 的 NVIDIA 显卡、CUDA 版 PyTorch 和 Hugging Face 格式的原始基础权重。部署用的 Q8_0 文件不能直接代替训练权重。先按上文下载推理组件，训练和评估时保持网页服务关闭。

```powershell
py -3.13 -m venv .venv-train
$py = (Resolve-Path .venv-train/Scripts/python.exe).Path
& $py -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r training/environment-lock.txt
& $py reproduce.py training
& $py training/download_public_data.py
& $py training/prepare_public_data.py
& $py reproduce.py audit
```

News Commentary v18.1 先按文档划分，再把 10,000 个中英句对展开为 20,000 条双向训练样本。另留 400 条验证样本、500 条新闻测试样本，FLORES-200 的 500 条样本只参与评估。正反两个方向始终属于同一划分。脚本检查文档、句对、归一化输入的跨集合重叠和文件摘要。基础模型的完整预训练语料未知，数据隔离仅针对本项目的微调。

### 2. 试跑与正式训练

复现结果放在 Git 忽略的 `training/replay/` 下，保留仓库中的原始实验记录。先单独执行试跑，检查 `training/replay/smoke/summary.json` 里的 `success` 和 `device_peak_mib`。

```powershell
& $py training/train_public.py --smoke --micro-batch 4 --accumulation 1 --steps 4 --max-length 384 --output training/replay/smoke
```

确认显存有余量后，运行完整训练。

```powershell
& $py training/train_public.py --micro-batch 4 --accumulation 4 --steps 1250 --max-length 384 --lr 0.00002 --eval-every 250 --output training/replay/public
```

训练时只对参考译文和结束词元计算损失，提示与填充位置的标签设为 `-100`。使用 AdamW 完成 1,250 次更新，每 250 步验证一次，按最低验证损失保存 `best_adapter`。原始实验中验证损失从 3.0052 降至 1.3753，最优检查点在第 1,250 步。

![训练损失与验证损失随优化步数的变化](translator/training/results/public/training.png)

### 3. 转换并评估

在同一个 PowerShell 会话中把选出的 PEFT 适配器转换为 GGUF，再与通用模式和仓库内的课程术语适配器比较。评估程序会自行启动并关闭 7861 端口的推理进程。

```powershell
& $py runtime/llama-source/convert_lora_to_gguf.py --base models/Hy-MT2-1.8B-HF --outfile training/replay/public.gguf --outtype f16 training/replay/public/best_adapter
& $py training/evaluate_public.py --adapter training/replay/public.gguf --output training/replay/evaluation
```

查看 `training/replay/evaluation/summary.json` 和 `predictions.jsonl`。只想复测随仓库提供的权重时，可跳过训练和转换，在准备好测试数据后运行 `& $py training/evaluate_public.py --output training/replay/bundled`。不同权重使用不同输出目录，以免混入上一次的译文。

## 代码与记录

| 路径 | 内容 |
|---|---|
| [translator/app.py](translator/app.py) · [translator/translator.py](translator/translator.py) | 本地服务、分段、术语提示和逐请求切换适配器 |
| [translator/reproduce.py](translator/reproduce.py) | 下载指定版本的基础模型与运行时，核验数据划分 |
| [training/common.py](translator/training/common.py) · [train_public.py](translator/training/train_public.py) | 量化加载、标签掩码、梯度累积和检查点 |
| [公开语料流程](translator/training/README_public.md) · [课程术语流程](translator/training/README.md) | 数据来源、训练参数和两套适配器的复现细节 |
| [models/](translator/models/) | PEFT 权重、部署用 GGUF 适配器及模型卡 |
| [课程报告](translator/docs/report/coursework.tex) · [技术手册](translator/docs/report/manual.tex) | 系统设计、公式、复现实验与局限 |
| [系统说明](translator/README.md) | 界面操作、部署环境、测试与文档构建 |

在 `translator/` 下运行 `python -X utf8 -m unittest -v test_pipeline.py` 可离线检查翻译流程。基础模型、运行时、原始语料、公开语料逐句输出和虚拟环境均由本地准备。

## 模型与数据来源

- [Tencent Hy-MT2-1.8B](https://huggingface.co/tencent/Hy-MT2-1.8B) 与 [Q8_0 部署模型](https://huggingface.co/tencent/Hy-MT2-1.8B-GGUF)，参见[基础模型许可证](translator/models/LICENSE.txt)。
- [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/b12110) 提供本地推理与适配器转换工具。
- [WMT News Commentary](https://data.statmt.org/news-commentary/README) 提供新闻平行文本。数据包装与原文的权利说明见[数据来源记录](translator/training/data_public/manifest.json)。
- [FLORES-200](https://github.com/facebookresearch/flores/tree/main/flores200) 用于跨领域评估，引用 NLLB Team (2022)，参见 [CC BY-SA 4.0 许可文本](translator/training/data_public/raw/LICENSE_CC-BY-SA)。
