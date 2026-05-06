#!/usr/bin/env python3
"""
Create an empty THOR base directory for a custom Holodeck asset pack.

Holodeck merges two asset sources: the main pack (objathor annotations + features)
and a THOR base (doors, windows, built-in furniture). To use ONLY custom assets
without mixing in THOR base objects, we create an empty base with:
  - Empty annotations.json.gz
  - Empty CLIP and SBERT feature files
  - Symlinked materials/renders from the default base (needed for room generation)

Usage:
  python setup_empty_thor_base.py spatial10k
  python setup_empty_thor_base.py objaverse_curated

This creates ~/.objathor-assets/holodeck/<pack_name>/ with the required structure.
"""

import argparse
import gzip
import json
import os
import pickle

import numpy as np


def main():
    parser = argparse.ArgumentParser(description="Create empty THOR base for custom asset pack")
    parser.add_argument("pack_name", help="Name of the asset pack (e.g. spatial10k, objaverse_curated)")
    parser.add_argument("--base-dir", default=os.path.expanduser("~/.objathor-assets/holodeck"),
                        help="Base directory for THOR holodeck data")
    parser.add_argument("--default-base", default="2023_09_23",
                        help="Default base version to symlink shared data from")
    args = parser.parse_args()

    pack_dir = os.path.join(args.base_dir, args.pack_name)
    thor_data_dir = os.path.join(pack_dir, "thor_object_data")
    default_dir = os.path.join(args.base_dir, args.default_base)

    os.makedirs(thor_data_dir, exist_ok=True)

    # Empty annotations
    ann_path = os.path.join(thor_data_dir, "annotations.json.gz")
    if not os.path.exists(ann_path):
        with gzip.open(ann_path, "wt") as f:
            json.dump({}, f)
        print(f"  Created empty annotations: {ann_path}")
    else:
        print(f"  Annotations already exist: {ann_path}")

    # Empty CLIP features
    clip_path = os.path.join(thor_data_dir, "clip_features.pkl")
    if not os.path.exists(clip_path):
        with open(clip_path, "wb") as f:
            pickle.dump({
                "uids": [],
                "img_features": np.zeros((0, 3, 768), dtype=np.float32),
            }, f)
        print(f"  Created empty CLIP features: {clip_path}")
    else:
        print(f"  CLIP features already exist: {clip_path}")

    # Empty SBERT features
    sbert_path = os.path.join(thor_data_dir, "sbert_features.pkl")
    if not os.path.exists(sbert_path):
        with open(sbert_path, "wb") as f:
            pickle.dump({
                "uids": [],
                "text_features": np.zeros((0, 768), dtype=np.float32),
            }, f)
        print(f"  Created empty SBERT features: {sbert_path}")
    else:
        print(f"  SBERT features already exist: {sbert_path}")

    # Symlink shared data (materials, renders) from default base
    if os.path.exists(default_dir):
        for item in os.listdir(default_dir):
            if item == "thor_object_data":
                continue
            src = os.path.join(default_dir, item)
            dst = os.path.join(pack_dir, item)
            if not os.path.exists(dst):
                os.symlink(src, dst)
                print(f"  Symlinked: {item}")
            else:
                print(f"  Already exists: {item}")
    else:
        print(f"  WARNING: Default base not found at {default_dir}")
        print(f"  Materials and renders will not be available.")
        print(f"  Run Holodeck with the default pack first to download base data.")

    print(f"\nEmpty THOR base created at: {pack_dir}")
    print(f"\nTo use this pack:")
    print(f"  export ASSETS_VERSION={args.pack_name}")
    print(f"  export HD_BASE_VERSION={args.pack_name}")


if __name__ == "__main__":
    main()
