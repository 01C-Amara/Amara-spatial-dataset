"""Align local Amara artifacts with the canonical `manifest.parquet` set.

This utility keeps embeddings, index rows, and metric entries on the release manifest.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import paths


CLIP_TAG = "ViT-L-14-quickgelu_openai"


def filter_amara_embeddings(embed_dir: Path, dry_run: bool = False):
    idx = pd.read_parquet(paths.INDEX_AMARA)
    mfst = pd.read_parquet(paths.MANIFEST_AMARA)

    n_old = len(idx)
    n_new = len(mfst)

    keep_mask = idx["asset_name"].isin(set(mfst["asset_id"])).to_numpy()
    keep_n = int(keep_mask.sum())
    if keep_n != n_new:
        raise RuntimeError(
            f"Manifest contains {n_new} ids; only {keep_n} were found in index. Cannot filter."
        )

    print(f"filtering Amara embeddings: {n_old} -> {n_new} rows ({n_old - n_new} dropped)")

    targets = []
    for src in sorted(embed_dir.glob(f"*_{CLIP_TAG}_{n_old}*.npy")):
        stem = src.stem
        if stem.endswith(f"_{n_old}"):
            new_stem = stem[: -len(str(n_old))] + str(n_new)
        elif stem.endswith(f"_{n_old}_valid"):
            new_stem = stem.replace(f"_{n_old}_valid", f"_{n_new}_valid")
        else:
            print(f"  skip (unexpected name): {src.name}")
            continue
        dst = src.with_name(f"{new_stem}.npy")
        targets.append((src, dst))

    if not targets:
        print(f"no source files matched *_{n_old}*.npy in {embed_dir}")
        return

    for src, dst in targets:
        if dst.is_file():
            print(f"  exists, skipping: {dst.name}")
            continue
        arr = np.load(src)
        if arr.shape[0] != n_old:
            print(f"  unexpected shape {arr.shape} in {src.name}, skipping")
            continue
        filtered = arr[keep_mask]
        if dry_run:
            print(f"  DRY  {src.name} -> {dst.name}  (shape {arr.shape} -> {filtered.shape})")
        else:
            np.save(dst, filtered)
            print(f"  wrote {dst.name}  shape={filtered.shape}")


def filter_index_parquet(dry_run: bool = False):
    """Filter `index.parquet` to the canonical manifest."""
    idx = pd.read_parquet(paths.INDEX_AMARA)
    mfst = pd.read_parquet(paths.MANIFEST_AMARA)
    canonical = set(mfst["asset_id"])

    if len(idx) == len(mfst):
        print(f"index.parquet already canonical ({len(idx)} rows), skipping")
        return

    keep = idx["asset_name"].isin(canonical)
    filtered = idx[keep].reset_index(drop=True)
    if len(filtered) != len(mfst):
        raise RuntimeError(
            f"Filtered index has {len(filtered)} rows; canonical manifest has {len(mfst)}."
        )

    print(f"filtering index.parquet: {len(idx)} -> {len(filtered)} rows")
    if not dry_run:
        pd.DataFrame(filtered).to_parquet(paths.INDEX_AMARA, index=False)
        print(f"  wrote {paths.INDEX_AMARA}")


def filter_metrics_json(dry_run: bool = False):
    """Filter `metrics/amara_spatial_10k.json` to the canonical manifest set."""
    metrics_path = paths.DATA_DIR / "metrics" / "amara_spatial_10k.json"
    if not metrics_path.is_file():
        print(f"metrics file not found: {metrics_path}; skipping")
        return

    mfst = pd.read_parquet(paths.MANIFEST_AMARA)
    canonical = set(mfst["asset_id"])

    with open(metrics_path, encoding="utf-8") as fp:
        data = json.load(fp)

    if len(data) == len(mfst):
        print(f"metrics JSON already canonical ({len(data)} entries), skipping")
        return

    filtered = {k: v for k, v in data.items() if k in canonical}
    if len(filtered) != len(mfst):
        raise RuntimeError(
            f"Filtered metrics JSON has {len(filtered)} entries; canonical manifest has {len(mfst)}."
        )

    print(f"filtering metrics/amara_spatial_10k.json: {len(data)} -> {len(filtered)} entries")
    if not dry_run:
        with open(metrics_path, "w", encoding="utf-8") as fp:
            json.dump(filtered, fp, indent=2)
        print(f"  wrote {metrics_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--embed-dir", default=str(paths.EMBED_DIR),
                    help="Directory containing source embeddings to align.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--skip-embeddings", action="store_true")
    ap.add_argument("--skip-index", action="store_true")
    ap.add_argument("--skip-metrics", action="store_true")
    args = ap.parse_args()

    if not args.skip_embeddings:
        filter_amara_embeddings(Path(args.embed_dir), dry_run=args.dry_run)
    if not args.skip_index:
        filter_index_parquet(dry_run=args.dry_run)
    if not args.skip_metrics:
        filter_metrics_json(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
