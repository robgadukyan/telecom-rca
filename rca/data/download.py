"""Download the processed TelecomTS chunks (https://huggingface.co/datasets/AliMaatouk/TelecomTS)."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "AliMaatouk/TelecomTS"
API = f"https://huggingface.co/api/datasets/{REPO}"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"


def list_files(suffixes: tuple[str, ...]) -> list[str]:
    with urllib.request.urlopen(API, timeout=60) as resp:
        siblings = json.load(resp)["siblings"]
    return sorted(s["rfilename"] for s in siblings if s["rfilename"].endswith(suffixes))


def fetch(rel: str, out_dir: Path, retries: int = 6) -> tuple[str, int]:
    dest = out_dir / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return rel, dest.stat().st_size
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(RESOLVE + rel, timeout=120) as resp, open(tmp, "wb") as fh:
                while chunk := resp.read(1 << 20):
                    fh.write(chunk)
            tmp.rename(dest)
            return rel, dest.stat().st_size
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--with-raw-csv", action="store_true", help="also fetch raw metrics.csv (large)")
    args = ap.parse_args()

    suffixes = ("chunked.jsonl", "description.txt") + (("metrics.csv",) if args.with_raw_csv else ())
    files = list_files(suffixes)
    out_dir = Path(args.out)
    total = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for rel, size in pool.map(lambda f: fetch(f, out_dir), files):
            total += size
            print(f"ok  {size / 1e6:8.1f} MB  {rel}")
    print(f"\n{len(files)} files, {total / 1e6:.1f} MB -> {out_dir}")


if __name__ == "__main__":
    main()
