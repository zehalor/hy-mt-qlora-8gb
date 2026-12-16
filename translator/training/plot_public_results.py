"""Build the public-data experiment figures from completed measurements only."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training/results/public"


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = read("training/data_public/manifest.json")
    train = read("training/runs/public_v1/summary.json")
    assert train["success"], "Do not report an unfinished run as completed"
    smoke = read("training/runs/public_smoke_b4_384/summary.json")
    history = read("training/runs/public_v1/history.json")
    best = read("training/runs/public_v1/best_step.json")
    scores = read("training/results/public_evaluation/summary.json")
    protocol = read("training/data_public/evaluation_protocol.json")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    figure, ax = plt.subplots(figsize=(8, 3.6), layout="constrained")
    batches = [r for r in history if "train_loss" in r]
    valid = [r for r in history if "validation_loss" in r]
    ax.plot([r["step"] for r in batches], [r["train_loss"] for r in batches], color="#117a70", linewidth=.6, alpha=.55, label="Training batch loss")
    ax.plot([r["step"] for r in valid], [r["validation_loss"] for r in valid], "o-", color="#bd6b25", label="Validation token-weighted loss")
    ax.axvline(best["step"], linestyle="--", linewidth=1, color="#64748b", label="Selected checkpoint")
    ax.set(xlabel="Optimizer step", ylabel="Cross-entropy", ylim=(0,None))
    ax.legend(fontsize=9)
    figure.savefig(OUT / "training.png", dpi=180)
    plt.close(figure)
    figure, axes = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for offset, key, title, color in [(0,"device_peak_mib","Whole GPU","#117a70"),(.3,"torch_peak_allocated_mib","Torch allocated","#bd6b25")]:
        bars=axes[0].bar([offset,1+offset],[smoke[key]/1024,train[key]/1024],width=.3,label=title,color=color)
        axes[0].bar_label(bars,fmt="%.2f",padding=2,fontsize=9)
    axes[0].set_xticks([.15,1.15],["384-token stress test","20k-example training"],fontsize=9)
    axes[0].set(ylabel="Peak memory (GiB)",ylim=(0,8.4))
    axes[0].axhline(8188/1024,linestyle="--",color="#64748b",linewidth=1)
    axes[0].legend(fontsize=8,loc="lower right")
    with (ROOT / "training/runs/public_v1/gpu_memory.csv").open(encoding="utf-8") as stream:
        samples=list(csv.DictReader(stream))
    axes[1].plot([float(r["seconds"])/60 for r in samples],[float(r["device_used_mib"])/1024 for r in samples],color="#117a70",linewidth=.6)
    axes[1].set(xlabel="Elapsed time (minutes)",ylabel="Whole GPU memory (GiB)",ylim=(0,8.4))
    axes[1].axhline(8188/1024,linestyle="--",color="#64748b",linewidth=1)
    figure.savefig(OUT / "memory.png",dpi=180)
    plt.close(figure)
    figure,axes=plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    modes=["base","small_data","public_data"]
    for ax,split,title in zip(axes,["news_test","flores_test"],["News Commentary (500)","FLORES-200 subset (500)"]):
        values=[scores["metrics"][f"{split}/{mode}/all"]["mean_sentence_chrfpp"] for mode in modes]
        bars=ax.bar(["Base","600 synthetic","20k public"],values,color=["#83979c","#bd6b25","#117a70"],width=.65)
        ax.bar_label(bars,fmt="%.2f",padding=3)
        ax.set(title=title,ylabel="Mean sentence chrF++",ylim=(0,100))
        ax.tick_params(axis="x",labelsize=9)
    figure.savefig(OUT / "quality.png",dpi=180)
    plt.close(figure)
    predictions=[json.loads(s) for s in (ROOT / "training/results/public_evaluation/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    examples=[]
    for identifier in protocol["illustration_ids"]:
        group={r["mode"]:r for r in predictions if r["id"]==identifier}
        base=group["base"]
        examples.append({k:base[k] for k in ["id","text","reference","source","target","split"]} | {mode:group[mode]["prediction"] for mode in modes})
    report={"dataset":data,"train":train,"smoke":smoke,"best":best,"initial_validation_loss":history[0]["validation_loss"],
            "evaluation":scores,"examples":examples,"example_selection":protocol["illustration_selection"]}
    (OUT / "report_data.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"train_success":train["success"],"best":best,"public_comparisons":scores["paired_comparisons"]},indent=2))


if __name__ == "__main__":
    main()
