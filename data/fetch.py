"""Download CLIP embeddings, manifests, and renders from the HF dataset hub."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "ZeroOneCreative/amara-spatial-10k"
LOCAL_DIR = Path(__file__).resolve().parent

LIGHT = [
    "manifest.parquet",
    "manifest_objaverse.parquet",
    "index.parquet",
    "metrics/*.json",
    "clip/*.csv",
    "clip_lvis_plus_supplement_labels.txt",
]
EMBEDDINGS = [
    "clip/embeddings/*.npy",
    "clip/embeddings_objaverse/*.npy",
    "clip/embeddings_objaverse_unified/*.npy",
]
RENDERS = [
    "renders/clip_cache_hdri/**",
    "renders/amara/**",
    "renders/objaverse/**",
]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--minimal", action="store_true",
                    help="Manifests, metrics, CLIP CSVs, and label vocabulary only.")
    ap.add_argument("--no-renders", action="store_true",
                    help="Skip render PNGs (~22 MB). F8 and F9 then can't run.")
    ap.add_argument("--no-embeddings", action="store_true",
                    help="Skip CLIP .npy embeddings (~400 MB). F9 and T13 then can't run.")
    args = ap.parse_args()

    patterns = list(LIGHT)
    if not args.minimal:
        if not args.no_embeddings:
            patterns += EMBEDDINGS
        if not args.no_renders:
            patterns += RENDERS

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(LOCAL_DIR),
        allow_patterns=patterns,
    )
    print(f"data fetched to {LOCAL_DIR}")
    print(f"patterns: {patterns}")


if __name__ == "__main__":
    main()
