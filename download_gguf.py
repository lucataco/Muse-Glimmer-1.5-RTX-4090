#!/usr/bin/env python3
"""Download the official Muse Glimmer 1.5 GGUF files and link them into ./weights.

Files from meta-models/Muse-Glimmer-1.5-30B-GGUF (~18.0 GiB total):
  - Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf        (14.6 GiB) — QAD INT4 model (lossless Q4_K)
  - dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf ( 1.8 GiB) — DFlash-2 speculative drafter
  - mmproj-Muse-Glimmer-1.5-30B-INT4.gguf      ( 1.6 GiB) — vision/video projector (optional)

Usage:
  python3 download_gguf.py                # downloads all 3 GGUF files
  python3 download_gguf.py --no-vision    # skips mmproj (saves 1.6 GiB)
  uv run --with huggingface_hub download_gguf.py
"""
import argparse
import os
import sys
from pathlib import Path

try:
    from huggingface_hub import snapshot_download
except ImportError:
    print(
        "Missing dependency: huggingface_hub\n"
        "Install with: pip install huggingface_hub\n"
        "Or run via:   uv run --with huggingface_hub download_gguf.py",
        file=sys.stderr,
    )
    sys.exit(1)

REPO_ID = "meta-models/Muse-Glimmer-1.5-30B-GGUF"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--revision", default=os.environ.get("HF_REVISION", "main"), help="Hugging Face revision/commit")
    ap.add_argument("--no-vision", action="store_true", help="skip downloading mmproj vision projector (~1.6 GiB)")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    patterns = ["*.gguf"]
    ignore = ["mmproj-*.gguf"] if args.no_vision else None

    snap = Path(
        snapshot_download(
            REPO_ID,
            revision=args.revision,
            allow_patterns=patterns,
            ignore_patterns=ignore,
            cache_dir=here / "hf" / "hub",
        )
    )

    weights = here / "weights"
    weights.mkdir(exist_ok=True)
    for f in sorted(snap.glob("*.gguf")):
        link = weights / f.name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(os.path.relpath(f, weights))
        print(f"{f.stat().st_size / 2**30:6.2f} GiB  weights/{f.name}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
