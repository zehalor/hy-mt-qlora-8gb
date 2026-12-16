"""Repeat the fixed evaluation on the actual Q8 GGUF deployment, without tuning."""
import json
import time
from pathlib import Path

from common import ROOT, read_jsonl
from evaluate_model import normalized, summarize
from translator import infer, make_prompt


def main():
    out = ROOT / "training/results/deployment_evaluation"
    out.mkdir(exist_ok=True)
    rows = [dict(row, split=split) for split in ["test", "general"] for row in read_jsonl(ROOT / f"training/data/{split}.jsonl")]
    predictions = []
    for mode in ["base", "adapted"]:
        for i, row in enumerate(rows):
            start = time.perf_counter()
            prediction, _ = infer(make_prompt(row["text"], row["source"], row["target"], []), mode="domain" if mode == "adapted" else "general")
            predictions.append(dict(row, mode=mode, prediction=prediction,
                seconds=round(time.perf_counter()-start, 3),
                matched_terms=sum(normalized(t) in normalized(prediction) for t in row["terms"])))
            print(f"Q8 {mode} {i+1}/{len(rows)}", flush=True)
    (out / "predictions.jsonl").write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in predictions)+"\n",encoding="utf-8")
    result = summarize(predictions)
    result["notes"] = "Actual Q8_0 GGUF deployment. Same fixed held-out inputs, prompt, and decoding; adapter scale explicitly 0 or 1. No retraining or checkpoint selection on these results. General multilingual adapted mode is diagnostic only; UI permits the adapter only for explicit zh/en."
    (out / "summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in result["metrics"].items() if k.endswith('/all')},indent=2))


if __name__ == "__main__":
    main()
