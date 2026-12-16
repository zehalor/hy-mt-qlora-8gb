"""Prepare document-separated real parallel data; never use test data for training."""
import collections
import gzip
import hashlib
import html
import json
import random
import re
import statistics
import tarfile
import unicodedata

from transformers import AutoTokenizer
from common import BASE, ROOT, prompt_ids

DEST = ROOT / "training/data_public"
RAW = DEST / "raw"
SEED = 20261112


def normalized(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def save(name, rows):
    path = DEST / f"{name}.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {"examples": len(rows), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def directions(pair):
    for source, target in [("en", "zh"), ("zh", "en")]:
        yield {"id": pair["id"] + "_" + source + "_" + target,
               "pair_id": pair["id"], "document": pair["document"],
               "corpus": pair["corpus"], "source": source, "target": target,
               "text": pair[source], "reference": pair[target], "terms": []}


def main():
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    rng = random.Random(SEED)
    blocked = set()
    with tarfile.open(RAW / "flores200_dataset.tar.gz") as archive:
        flores = {}
        for split in ["dev", "devtest"]:
            texts = {}
            for lang, code in [("en", "eng_Latn"), ("zh", "zho_Hans")]:
                name = f"./flores200_dataset/{split}/{code}.{split}"
                content = archive.extractfile(name).read().decode("utf-8")
                (RAW / f"{code}.{split}").write_text(content, encoding="utf-8")
                texts[lang] = content.splitlines()
                blocked.update(normalized(s) for s in texts[lang])
            assert len(texts["en"]) == len(texts["zh"])
            flores[split] = [{"id": f"flores200_{split}_{i+1}", "document": f"flores200_{split}_{i+1}",
                              "corpus": "FLORES-200", "en": en, "zh": zh}
                             for i, (en, zh) in enumerate(zip(texts["en"], texts["zh"]))]
    # The full public dev/devtest text is excluded from our news training pool.
    # This does not establish absence from the base model's undisclosed pretraining.
    stats = collections.Counter()
    documents = collections.defaultdict(list)
    doc = 0
    with gzip.open(RAW / "news-commentary-v18.en-zh.tsv.gz", "rt", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                doc += 1
                continue
            stats["raw_pairs"] += 1
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 2:
                stats["malformed"] += 1
                continue
            en, zh = [re.sub(r"\s+", " ", html.unescape(s)).strip() for s in fields]
            words = re.findall(r"[A-Za-z]+", en)
            han = re.findall(r"[\u3400-\u9fff]", zh)
            if (not 6 <= len(words) <= 110 or not 8 <= len(han) <= 240
                    or len(han) / len(zh) < .35 or not .5 <= len(han)/len(words) <= 5.5
                    or re.search(r"[\u3400-\u9fff\ufffd]", en) or "\ufffd" in zh
                    or "http" in en or "http" in zh or "<" in en or "<" in zh):
                stats["basic_filter"] += 1
                continue
            if normalized(en) in blocked or normalized(zh) in blocked:
                stats["flores_overlap"] += 1
                continue
            documents[doc].append({"id": f"nc18_1_line_{line_number}", "document": f"nc18_1_doc_{doc}",
                                   "corpus": "News Commentary v18.1", "en": en, "zh": zh})
    # Empty rows in the official TSV delimit documents; keep each document in one split.
    doc_ids = sorted(documents)
    rng.shuffle(doc_ids)
    group_size = max(200, len(doc_ids)//25)
    groups = {"validation": doc_ids[:group_size], "test": doc_ids[group_size:2*group_size],
              "train": doc_ids[2*group_size:]}
    used = set(blocked)
    outputs = {}
    for split, wanted in [("validation", 200), ("test", 250), ("train", 10000)]:
        pool = [p for d in groups[split] for p in documents[d]]
        rng.shuffle(pool)
        selected = []
        for pair in pool:
            keys = [normalized(pair[lang]) for lang in ["en", "zh"]]
            if any(k in used for k in keys):
                stats[f"{split}_duplicates"] += 1
                continue
            rows = list(directions(pair))
            for row in rows:
                row["token_length"] = len(prompt_ids(tokenizer, row)) + len(tokenizer.encode(row["reference"], add_special_tokens=False)) + 1
            if max(r["token_length"] for r in rows) > 384:
                stats[f"{split}_too_long"] += 1
                continue
            used.update(keys)
            selected.extend(rows)
            if len(selected) == wanted * 2:
                break
        assert len(selected) == wanted * 2, (split, len(selected))
        outputs[split] = selected
    # Selection is fixed before any fine-tuning or model generation.
    flores_rng = random.Random(SEED)
    chosen = flores_rng.sample(flores["devtest"], 250)
    outputs["flores_test"] = [r for p in chosen for r in directions(p)]
    split_documents = {s: {r["document"] for r in rows} for s, rows in outputs.items() if s != "flores_test"}
    assert all(not split_documents[a] & split_documents[b] for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")])
    manifest = {"seed": SEED, "raw_stats": dict(stats), "news_documents": len(doc_ids),
                "maximum_training_tokens": 384,
                "sources": [
                    {"name": "News Commentary v18.1", "url": "https://data.statmt.org/news-commentary/v18.1/training/news-commentary-v18.en-zh.tsv.gz",
                     "documentation": "https://data.statmt.org/news-commentary/README",
                     "usage": "WMT research data; packaging CC0, original texts retain their rights; see original README."},
                    {"name": "FLORES-200 devtest (evaluation only)", "url": "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz",
                     "documentation": "https://github.com/facebookresearch/flores/tree/main/flores200", "license": "CC-BY-SA 4.0"}],
                "notes": "Real public parallel texts, no AI-generated training/reference sentences. News split by document, reverse pairs stay together, normalized-side duplicates removed, all FLORES dev/devtest sides excluded from training. Independence is from this fine-tuning only; unknown base-model pretraining overlap cannot be excluded.",
                "files": {s: save(s, rows) for s, rows in outputs.items()},
                "raw_files": {}, "lengths": {}}
    for file in RAW.iterdir():
        if file.name.endswith((".gz", ".txt")):
            manifest["raw_files"][file.name] = {"bytes": file.stat().st_size, "sha256": hashlib.sha256(file.read_bytes()).hexdigest()}
    for split in ["train", "validation", "test"]:
        lengths = sorted(r["token_length"] for r in outputs[split])
        manifest["lengths"][split] = {"min": min(lengths), "max": max(lengths), "mean": statistics.mean(lengths), "p95": lengths[int(len(lengths)*.95)], "documents": len(split_documents[split])}
    (DEST / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
