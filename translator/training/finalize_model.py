"""Package the selected adapter and record measured model/data provenance."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    report = json.loads((ROOT / "training/results/report_data.json").read_text(encoding="utf-8"))
    metrics = report["evaluation"]["metrics"]
    destination = ROOT / "models/mt-domain-peft"
    destination.mkdir(exist_ok=True)
    source = ROOT / "training/runs/domain/best_adapter"
    for name in ["adapter_config.json", "adapter_model.safetensors"]:
        shutil.copy2(source / name, destination / name)
    config = json.loads((destination / "adapter_config.json").read_text(encoding="utf-8"))
    config["base_model_name_or_path"] = "tencent/Hy-MT2-1.8B"
    config["revision"] = "9a341cd1b679d3efd23b46e847b01745a71ed792"
    (destination / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    base, adapted = (metrics[f"test/{mode}/all"] for mode in ["base", "adapted"])
    text = f"""---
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

NF4 + 双重量化，BF16 计算，LoRA rank 8、alpha 16、dropout 0.05，q/k/v/o 投影，微批量1，累积8，120次优化器更新，梯度检查点。按验证损失选第 {report['best']['step']} 步。可训练参数3,407,872，约0.19%。

RTX 4070 Laptop 8GB 的正式训练整卡采样峰值 {report['memory']['domain']['device_peak_mib']:.1f} MiB，NVML每100ms采样，包含桌面等其他进程。

## 受控评估

同一个实际部署的 Q8_0 基础模型，切换适配器；相同提示与贪心解码，不给术语表提示。

| 指标 | 基础 | 微调 |
|---|---:|---:|
| 64条领域测试，逐句平均chrF++ | {base['mean_sentence_chrfpp']:.2f} | {adapted['mean_sentence_chrfpp']:.2f} |
| 指定术语匹配率 | {base['preferred_term_rate']*100:.2f}% | {adapted['preferred_term_rate']*100:.2f}% |

chrF++是参考相似度，术语匹配衡量指定译法，均不是翻译准确率。合成参考与小样本限制了外推能力，未做独立人工评分。仅用于中英课程术语适配；不声称全面改善所有语言。完整部署逐句结果见 training/results/deployment_evaluation/predictions.jsonl；NF4训练环境的对照另保存在training/results/evaluation。

## 使用

PEFT格式为 adapter_model.safetensors 与 adapter_config.json；基础模型版本9a341cd1b679d3efd23b46e847b01745a71ed792。GGUF部署版本为 models/mt-domain-lora.gguf，需与原Q8_0基础模型一起加载。NF4训练评估与Q8部署不同，部署功能另作核对。

基础模型来源与许可证：https://huggingface.co/tencent/Hy-MT2-1.8B （Apache-2.0）。项目脚本、数据和测量记录保存在本项目training目录。
"""
    (destination / "README.md").write_text(text, encoding="utf-8")
    (source / "README.md").write_text(text, encoding="utf-8")
    # The final and selected checkpoint coincide in this run. Remove the generated blank card.
    if report["best"]["step"] == report["memory"]["domain"]["optimizer_steps"]:
        (ROOT / "training/runs/domain/adapter/README.md").write_text(text, encoding="utf-8")
    manifest = {"name": "机器翻译课程术语", "base_model": "tencent/Hy-MT2-1.8B",
                "revision": config["revision"], "best_step": report["best"]["step"], "files": {}}
    for file in [destination / "adapter_model.safetensors", ROOT / "models/mt-domain-lora.gguf"]:
        manifest["files"][str(file.relative_to(ROOT))] = {"bytes": file.stat().st_size,
                                        "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/model_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
