"""Create report figures directly from saved measurements and predictions."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sacrebleu.metrics import CHRF

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "training/results"


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def main():
    OUT.mkdir(exist_ok=True)
    history = read("training/runs/domain/history.json")
    memory = {name: read(f"training/runs/{name}/summary.json") for name in ["smoke256", "smoke512", "domain"]}
    scores = read("training/results/deployment_evaluation/summary.json")
    training_scores = read("training/results/evaluation/summary.json")
    best = read("training/runs/domain/best_step.json")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    train = [r for r in history if "train_loss" in r]
    valid = [r for r in history if "validation_loss" in r]
    ax.plot([r["step"] for r in train], [r["train_loss"] for r in train], color="#117a70", alpha=.75, label="Training batch loss")
    ax.plot([r["step"] for r in valid], [r["validation_loss"] for r in valid], "o-", color="#bd6b25", label="Validation token-weighted loss")
    ax.axvline(best["step"], linestyle="--", color="#64748b", linewidth=1, label="Selected checkpoint")
    ax.set(xlabel="Optimizer step", ylabel="Cross-entropy loss", ylim=(0, None))
    ax.legend(fontsize=9)
    fig.savefig(OUT / "training_curve.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    labels = ["256-token probe", "512-token probe", "Domain training"]
    values = list(memory.values())
    for offset, key, title, color in [(0, "device_peak_mib", "Whole GPU", "#117a70"), (.28, "torch_peak_allocated_mib", "PyTorch allocated", "#bd6b25")]:
        axes[0].bar([i+offset for i in range(3)], [r[key]/1024 for r in values], width=.28, label=title, color=color)
    axes[0].set_xticks([i+.14 for i in range(3)], labels, rotation=15, ha="right", fontsize=8)
    axes[0].set(ylabel="Peak memory (GiB)", ylim=(0, 8.5))
    axes[0].axhline(8188/1024, color="#64748b", linestyle="--", linewidth=1)
    axes[0].legend(fontsize=8)
    with (ROOT / "training/runs/domain/gpu_memory.csv").open(encoding="utf-8") as f:
        samples = list(csv.DictReader(f))
    axes[1].plot([float(r["seconds"])/60 for r in samples], [float(r["device_used_mib"])/1024 for r in samples], color="#117a70", linewidth=.8)
    axes[1].set(xlabel="Elapsed time (minutes)", ylabel="Whole GPU memory (GiB)", ylim=(0, 8.5))
    fig.savefig(OUT / "memory.png", dpi=180)
    plt.close(fig)

    metrics = scores["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
    for ax, key, factor, title in [(axes[0], "mean_sentence_chrfpp", 1, "Mean sentence chrF++"), (axes[1], "preferred_term_rate", 100, "Preferred-term match (%)")]:
        values = [metrics[f"test/{mode}/all"][key]*factor for mode in ["base", "adapted"]]
        bars = ax.bar(["Base Q8", "Q8 + QLoRA"], values, color=["#83979c", "#117a70"], width=.55)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(title=title, ylim=(0, 105))
    fig.savefig(OUT / "evaluation.png", dpi=180)
    plt.close(fig)

    rows = [json.loads(line) for line in (OUT / "deployment_evaluation/predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {}
    metric = CHRF(word_order=2)
    for row in rows:
        if row["split"] == "test":
            by_id.setdefault(row["id"], {})[row["mode"]] = row
    cases = []
    for identity, pair in by_id.items():
        base, adapted = pair["base"], pair["adapted"]
        delta = metric.sentence_score(adapted["prediction"], [base["reference"]]).score - metric.sentence_score(base["prediction"], [base["reference"]]).score
        cases.append({"id": identity, "text": base["text"], "source": base["source"], "target": base["target"], "reference": base["reference"], "base": base["prediction"], "adapted": adapted["prediction"], "chrf_delta": delta, "term_delta": adapted["matched_terms"]-base["matched_terms"]})
    examples = [max(cases, key=lambda r:(r["term_delta"], r["chrf_delta"])), min(cases, key=lambda r:r["chrf_delta"])]
    report = {"memory": memory, "best": best, "initial_validation_loss": history[0]["validation_loss"], "evaluation": scores, "training_evaluation": training_scores, "examples": examples, "example_selection": "Q8 deployment: largest preferred-term improvement (tie: chrF++), and largest chrF++ decline. Illustrative only; aggregate scores use all test sentences."}
    (OUT / "report_data.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"best": best, "evaluation": metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
