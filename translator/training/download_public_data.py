"""Download the pinned public corpora; hashes describe the files used in this project."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    ("https://data.statmt.org/news-commentary/v18.1/training/news-commentary-v18.en-zh.tsv.gz",
     "news-commentary-v18.en-zh.tsv.gz", "7614fed06945d696123d1aa62e86103f71309d51b81c8a4292fd234e1e11bc95"),
    ("https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz", "flores200_dataset.tar.gz",
     "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy", help="Optional HTTP proxy for this download")
    args = parser.parse_args()
    destination = ROOT / "training/data_public/raw"
    destination.mkdir(parents=True, exist_ok=True)
    for url, name, expected in FILES:
        file = destination / name
        if not file.exists():
            command = [shutil.which("curl.exe") or "curl", "--fail", "--location", "--max-time", "300", "--retry", "2"]
            if args.proxy:
                command += ["--proxy", args.proxy]
            temporary = file.with_suffix(file.suffix + ".part")
            subprocess.run(command + [url, "--output", str(temporary)], check=True)
            assert hashlib.sha256(temporary.read_bytes()).hexdigest() == expected, name
            temporary.replace(file)
        assert hashlib.sha256(file.read_bytes()).hexdigest() == expected, name
        print(name, file.stat().st_size, "SHA256 verified")


if __name__ == "__main__":
    main()
