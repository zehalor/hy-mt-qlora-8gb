"""Acquire the exact external assets or audit the rebuilt data (Python 3.11+)."""
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def fetch(url, target, proxy, expected=None):
    if target.is_file() and expected and digest(target) == expected:
        print("Verified", target.name)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = [shutil.which("curl.exe") or "curl", "-fL", "--retry", "3", "--connect-timeout", "25"]
    if proxy:
        cmd += ["--proxy", proxy]
    part = target.with_name(target.name + ".part")
    subprocess.run(cmd + ["-o", str(part), url], check=True)
    if expected and digest(part) != expected:
        raise ValueError(f"SHA-256 mismatch: {target.name}")
    part.replace(target)

def inference(proxy):
    source = read("sources.json")
    model = source["model"]
    fetch(model["url"], ROOT / "models/Hy-MT2-1.8B-Q8_0.gguf", proxy, model["sha256"])
    files = (("llama-cuda.zip", "1ce755bc3a061889234048f88e33328e17971eaad73c4666cfeb26026b317fee"),
             ("cudart.zip", "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"))
    for url, (name, expected) in zip(source["runtime"]["urls"], files):
        archive = ROOT / "runtime" / name
        fetch(url, archive, proxy, expected)
        with zipfile.ZipFile(archive) as z:
            z.extractall(ROOT / "runtime/llama")
    for name in ("llama-server.exe", "ggml-cuda.dll", "cublas64_12.dll"):
        if not (ROOT / "runtime/llama" / name).is_file():
            raise FileNotFoundError(name)

def training(proxy):
    source = read("training/base_model_source.json")
    assets = read("training/reproduction_assets.json")
    for name, expected in assets.items():
        p = ROOT / name
        if name.startswith("models/"):
            url = f"https://huggingface.co/{source['repository']}/resolve/{source['revision']}/{p.name}"
            fetch(url, p, proxy, expected)
    converter = ROOT / "runtime/llama-source"
    if not converter.is_dir():
        commit = source["llama_cpp_converter_revision"]
        url = f"https://codeload.github.com/ggml-org/llama.cpp/zip/{commit}"
        converter.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=converter.parent) as tmp:
            tmp = Path(tmp)
            fetch(url, tmp / "source.zip", proxy)
            with zipfile.ZipFile(tmp / "source.zip") as z:
                z.extractall(tmp)
            (tmp / ("llama.cpp-" + commit)).rename(converter)
    for name, expected in assets.items():
        if name.startswith("runtime/") and digest(ROOT / name) != expected:
            raise ValueError(f"Converter source differs: {name}")
    print("Training base and converter verified")

def audit():
    import unicodedata
    def normalized(value):
        return "".join(c for c in unicodedata.normalize("NFKC", value).casefold() if c.isalnum())
    text_seen, doc_seen, pair_seen = set(), set(), set()
    expected = read("training/data_public/manifest.json")
    reference_file = ROOT / "reference/public_data_manifest.json"
    reference = read(reference_file) if reference_file.exists() else expected
    for split, count in (("train", 20000), ("validation", 400), ("test", 500), ("flores_test", 500)):
        path = ROOT / "training/data_public" / (split + ".jsonl")
        rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        groups = {}
        for row in rows:
            groups.setdefault(row["pair_id"], []).append(row)
        docs = {r["document"] for r in rows}
        texts = {normalized(r["text"]) for r in rows}
        assert len(rows) == count and len(groups) * 2 == count
        assert not doc_seen & docs and not pair_seen & groups.keys() and not text_seen & texts
        for group in groups.values():
            a, b = group
            assert (a["source"], a["target"], a["text"], a["reference"]) == (b["target"], b["source"], b["reference"], b["text"])
        for manifest in (reference, expected):
            assert digest(path) == manifest["files"][split]["sha256"], split
        print(f"{split}: {len(docs)} documents; {len(groups)} pairs; {count} examples; hash OK")
        text_seen.update(texts)
        doc_seen.update(docs)
        pair_seen.update(groups)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("inference", "training", "audit"))
    parser.add_argument("--proxy", help="Optional HTTP proxy for this download")
    args = parser.parse_args()
    if args.stage == "audit":
        audit()
    else:
        {"inference": inference, "training": training}[args.stage](args.proxy)
