"""Build the detailed report with a checked, offline-extractable project archive."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import zipfile
import pymupdf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = HERE.parent / ".manual-build"
OUTPUT = HERE.parent / "output" / "机器翻译-技术报告与复现实验手册.pdf"
BUNDLE = "machine-translation-source.zip"

def make_bundle():
    items = {}
    def add(name, alias=None):
        items[alias or name] = ROOT / name
    for n in ["README.md","app.py","translator.py","test_pipeline.py","evaluate.py","index.html","start.cmd","start.ps1","sources.json","reproduce.py","examples/demo.txt","models/LICENSE.txt","training/README.md","training/README_public.md","training/requirements.txt","training/environment-lock.txt","training/base_model_source.json","training/reproduction_assets.json","training/data_public/evaluation_protocol.json"]:
        add(n)
    for f in sorted((ROOT/"training").glob("*.py")):
        add(f.relative_to(ROOT).as_posix())
    for tag in ["domain","public"]:
        add(f"models/mt-{tag}-lora.gguf")
        for f in sorted((ROOT/f"models/mt-{tag}-peft").iterdir()):
            if f.is_file(): add(f.relative_to(ROOT).as_posix())
    for n, alias in [
        ("results/reproduction_api.json","reference/reproduction_api.json"),
        ("results/reproduction_smoke.json","reference/reproduction_smoke.json"),
        ("training/data/manifest.json","reference/domain_data_manifest.json"),
        ("training/data_public/manifest.json","reference/public_data_manifest.json"),
        ("training/data_public/audit.json","reference/public_data_audit.json"),
        ("training/results/public_evaluation/summary.json","reference/quality.json"),
        ("training/results/public_evaluation/models.json","reference/evaluated_models.json"),
        ("results/public_model_manifest.json","reference/public_model.json"),
        ("results/model_manifest.json","reference/domain_model.json"),
        ("training/results/public/report_data.json","reference/report_data.json"),
        ("training/runs/public_v1/gpu_memory.csv","reference/public_v1/gpu_memory.csv"),
        ("training/runs/public_v1/history.json","reference/public_v1/history.json"),
        ("training/runs/public_v1/config.json","reference/public_v1/config.json"),
        ("training/runs/public_v1/best_step.json","reference/public_v1/best_step.json")]:
        add(n,alias)
    for run in ["domain","public_v1","smoke256","smoke512","public_smoke_b4_384"]:
        add(f"training/runs/{run}/summary.json", f"reference/{run}/summary.json")
    dest = BUILD/BUNDLE
    hashes = {}
    with zipfile.ZipFile(dest,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as out:
        for n,f in sorted(items.items()):
            data = f.read_bytes()
            info = zipfile.ZipInfo(n,date_time=(2026,12,3,0,0,0))
            out.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED)
            hashes[n]=hashlib.sha256(data).hexdigest()
        info=zipfile.ZipInfo("reference/file-sha256.json",date_time=(2026,12,3,0,0,0))
        out.writestr(info,json.dumps(hashes,indent=2).encode(),compress_type=zipfile.ZIP_DEFLATED)
    return dest,len(items)

def main():
    BUILD.mkdir(exist_ok=True)
    archive,n=make_bundle()
    sha=hashlib.sha256(archive.read_bytes()).hexdigest()
    (BUILD/"bundle-meta.tex").write_text(
        "\\newcommand{\\bundlecount}{"+str(n+1)+"}\n"
        "\\newcommand{\\bundlehash}{\\texttt{"+sha[:32]+"}\\linebreak\\texttt{"+sha[32:]+"}}\n",encoding="utf-8")
    for _ in range(2):
        with (BUILD/"manual-latex-console.txt").open("wb") as log:
            subprocess.run(["xelatex","-shell-escape","-interaction=nonstopmode","-halt-on-error",
                            "-output-directory=../.manual-build","manual.tex"],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
    with pymupdf.open(BUILD/"manual.pdf") as doc:
        if not 1 < len(doc) <= 300: raise RuntimeError(f"{len(doc)} pages")
        doc.embfile_add(BUNDLE,archive.read_bytes(),filename=BUNDLE,ufilename=BUNDLE,desc="Reproduction source, adapters and reference measurements")
        target = BUILD/"manual-final.pdf"
        doc.save(target,garbage=3,deflate=True)
    with pymupdf.open(target) as doc:
        assert hashlib.sha256(doc.embfile_get(BUNDLE)).hexdigest()==sha and len(doc.get_toc())>15
        print(len(doc),"pages,",n+1,"attachment entries,",sha)
    OUTPUT.parent.mkdir(exist_ok=True)
    shutil.copyfile(target,OUTPUT)

if __name__=="__main__":
    main()
