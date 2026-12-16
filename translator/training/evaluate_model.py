"""Paired evaluation: identical NF4 base, decoding, and prompts, with/without LoRA."""
import argparse
import json
import re
import time
import unicodedata
from contextlib import nullcontext

import torch
from peft import PeftModel
from sacrebleu.metrics import CHRF

from common import ROOT, generate, load_base, read_jsonl


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold().replace("–", "-").replace("‑", "-")).strip()


def summarize(rows):
    metric = CHRF(word_order=2)
    scores = {}
    for split in sorted({r["split"] for r in rows}):
        for mode in ("base", "adapted"):
            subset = [r for r in rows if r["split"] == split and r["mode"] == mode]
            groups = {f"{r['source']}->{r['target']}" for r in subset} | {"all"}
            for group in sorted(groups):
                chosen = [r for r in subset if group == "all" or f"{r['source']}->{r['target']}" == group]
                if not chosen:
                    continue
                # Mixed-language aggregate is sentence-macro chrF++; per-direction corpus scores also saved.
                sentence_scores = [metric.sentence_score(r["prediction"], [r["reference"]]).score for r in chosen]
                matches = sum(r["matched_terms"] for r in chosen)
                total = sum(len(r["terms"]) for r in chosen)
                scores[f"{split}/{mode}/{group}"] = dict(
                    examples=len(chosen), mean_sentence_chrfpp=sum(sentence_scores)/len(chosen),
                    corpus_chrfpp=metric.corpus_score([r["prediction"] for r in chosen], [[r["reference"] for r in chosen]]).score,
                    matched_terms=matches, total_terms=total,
                    preferred_term_rate=matches/total if total else None,
                    mean_seconds=sum(r["seconds"] for r in chosen)/len(chosen))
    return {"metrics": scores, "chrf_signature": str(metric.get_signature()),
            "notes": "Scores are reference similarity and preferred-term matching, not translation accuracy. AI-assisted synthetic references. No glossary prompt used. Same NF4 base for both conditions."}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default="models/mt-domain-peft")
    p.add_argument("--splits", nargs="+", default=["test", "general"])
    p.add_argument("--output", default="training/results/evaluation")
    args = p.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_base()
    model = PeftModel.from_pretrained(model, ROOT / args.adapter)
    model.eval()
    rows = [dict(row, split=split) for split in args.splits for row in read_jsonl(ROOT / f"training/data/{split}.jsonl")]
    predictions = []
    for mode in ("base", "adapted"):
        context = model.disable_adapter() if mode == "base" else nullcontext()
        with context:
            for i, row in enumerate(rows):
                started = time.perf_counter()
                prediction = generate(model, tokenizer, row)
                seconds = round(time.perf_counter()-started, 3)
                record = dict(row, mode=mode, prediction=prediction, seconds=seconds,
                    matched_terms=sum(normalized(t) in normalized(prediction) for t in row["terms"]))
                predictions.append(record)
                with (out / "predictions.jsonl").open("w", encoding="utf-8") as f:
                    for item in predictions:
                        f.write(json.dumps(item, ensure_ascii=False)+"\n")
                print(f"{mode} {i+1}/{len(rows)} {row['id']} {seconds:.2f}s", flush=True)
    summary = summarize(predictions)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
