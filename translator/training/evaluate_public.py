"""Compare base, the earlier small-data adapter, and the public-data adapter in Q8."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.request import Request, urlopen

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from translator import make_prompt


def read_rows(path, split):
    return [dict(json.loads(line), split=split) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(rows):
    chrf = CHRF(word_order=2)
    metrics = {}
    for split in sorted({r["split"] for r in rows}):
        for mode in ["base", "small_data", "public_data"]:
            selected = [r for r in rows if r["split"] == split and r["mode"] == mode]
            for direction in sorted({r["source"]+"->"+r["target"] for r in selected} | {"all"}):
                group = [r for r in selected if direction == "all" or r["source"]+"->"+r["target"] == direction]
                predictions, references = [r["prediction"] for r in group], [r["reference"] for r in group]
                scores = [chrf.sentence_score(p, [ref]).score for p, ref in zip(predictions, references)]
                metric = {"examples": len(group), "mean_sentence_chrfpp": float(np.mean(scores)),
                          "mean_seconds": float(np.mean([r["seconds"] for r in group])),
                          "truncated": sum(r["finish_reason"] == "length" for r in group)}
                if direction != "all":
                    bleu = BLEU(tokenize="zh" if group[0]["target"] == "zh" else "13a")
                    metric.update(corpus_chrfpp=chrf.corpus_score(predictions, [references]).score,
                                  bleu=bleu.corpus_score(predictions, [references]).score,
                                  bleu_signature=str(bleu.get_signature()))
                metrics[f"{split}/{mode}/{direction}"] = metric
    # Resample bilingual pairs, not each reverse direction as an independent observation.
    intervals = {}
    for split in ["news_test", "flores_test"]:
        by_pair = {}
        for row in rows:
            if row["split"] != split:
                continue
            value = chrf.sentence_score(row["prediction"], [row["reference"]]).score
            by_pair.setdefault(row["pair_id"], {}).setdefault(row["mode"], []).append(value)
        for baseline in ["base", "small_data"]:
            deltas = np.array([np.mean(p["public_data"])-np.mean(p[baseline]) for p in by_pair.values()])
            rng = np.random.default_rng(20261112)
            boot = np.mean(rng.choice(deltas, size=(2000, len(deltas)), replace=True), axis=1)
            intervals[f"{split}/public_data_minus_{baseline}"] = {
                "mean_delta": float(np.mean(deltas)), "paired_bootstrap_95ci": np.quantile(boot, [.025,.975]).tolist(),
                "unit": "bilingual pair", "pairs": len(deltas), "resamples": 2000}
    return {"metrics": metrics, "paired_comparisons": intervals, "chrf_signature": str(chrf.get_signature()),
            "notes": "All three conditions share the same Q8 base, prompt, greedy decoding, and frozen test selection. No glossary prompt. Public test references come from News Commentary and FLORES; old domain/general checks remain synthetic. Test sets are excluded from this fine-tuning, but base-model pretraining overlap is unknown. Metrics are not translation accuracy."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="models/mt-public-lora.gguf")
    parser.add_argument("--output", default="training/results/public_evaluation")
    args = parser.parse_args()
    out = ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    adapter = ROOT / args.adapter
    model_info = {"base": "models/Hy-MT2-1.8B-Q8_0.gguf", "adapters": {}, "data_sha256": {}}
    with (ROOT / model_info["base"]).open("rb") as stream:
        model_info["base_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    for name in ["training/data_public/test.jsonl", "training/data_public/flores_test.jsonl",
                 "training/data/test.jsonl", "training/data/general.jsonl",
                 "training/data_public/evaluation_protocol.json"]:
        model_info["data_sha256"][name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    for name, file in [("small_data", ROOT / "models/mt-domain-lora.gguf"), ("public_data", adapter)]:
        model_info["adapters"][name] = {"path": str(file.relative_to(ROOT)), "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
    identity = out / "models.json"
    if identity.exists():
        assert json.loads(identity.read_text(encoding="utf-8")) == model_info, "Use a new output directory for different weights"
    identity.write_text(json.dumps(model_info, indent=2), encoding="utf-8")
    rows = (read_rows(ROOT / "training/data_public/test.jsonl", "news_test")
            + read_rows(ROOT / "training/data_public/flores_test.jsonl", "flores_test")
            + read_rows(ROOT / "training/data/test.jsonl", "domain_check")
            + read_rows(ROOT / "training/data/general.jsonl", "general_check"))
    assert len(rows) == len({row["id"] for row in rows}) == 1088
    command = [str(ROOT / "runtime/llama/llama-server.exe"), "-m", str(ROOT / model_info["base"]),
               "--host", "127.0.0.1", "--port", "7861", "-c", "8192", "-ngl", "99", "--parallel", "1",
               "--jinja", "-t", "8", "--lora", str(ROOT / "models/mt-domain-lora.gguf"),
               "--lora", str(adapter), "--lora-init-without-apply"]
    predictions_path = out / "predictions.jsonl"
    predictions = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines()] if predictions_path.exists() else []
    completed = {(r["mode"], r["id"]) for r in predictions}
    with (out / "engine.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, cwd=ROOT / "runtime/llama", stdout=log, stderr=subprocess.STDOUT,
                                   creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    try:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError("Evaluation server failed; see engine.log")
            try:
                with urlopen("http://127.0.0.1:7861/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError("Evaluation model load timeout")
        for mode in ["base", "small_data", "public_data"]:
            for index, row in enumerate(rows, 1):
                if (mode, row["id"]) in completed:
                    continue
                payload = {"messages": [{"role": "user", "content": make_prompt(row["text"], row["source"], row["target"], [])}],
                           "temperature": 0, "max_tokens": 512, "repeat_penalty": 1.05, "seed": 20261106, "stream": False,
                           "lora": [{"id": 0, "scale": float(mode == "small_data")}, {"id": 1, "scale": float(mode == "public_data")}]}
                start = time.perf_counter()
                request = Request("http://127.0.0.1:7861/v1/chat/completions", data=json.dumps(payload).encode(),
                                  headers={"Content-Type": "application/json"})
                with urlopen(request, timeout=180) as response:
                    result = json.load(response)
                choice = result["choices"][0]
                record = dict(row, mode=mode, prediction=choice["message"].get("content", "").strip(),
                              finish_reason=choice["finish_reason"], seconds=round(time.perf_counter()-start, 3))
                predictions.append(record)
                with predictions_path.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(record, ensure_ascii=False)+"\n")
                if index % 25 == 0 or index == len(rows):
                    print(f"{mode}: {index}/{len(rows)}", flush=True)
        assert len(predictions) == 3*len(rows)
        assert len({(row["mode"], row["id"]) for row in predictions}) == len(predictions)
        summary = summarize(predictions)
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k:v for k,v in summary["metrics"].items() if k.endswith("/all")}, ensure_ascii=False, indent=2))
    finally:
        process.terminate()
        process.wait(timeout=30)


if __name__ == "__main__":
    main()
