#!/usr/bin/env python3
"""
Filter and download Objaverse assets for indoor scene generation.

Outputs:
  <output-dir>/
    filtered_uids.json   # metadata per matched asset (category, description, scale range)
    sampled_uids.txt     # one UID per line, for reproducibility
    glbs/                # downloaded GLB files

Usage:
  # Dry run (filter only, no download):
  python curate_objaverse.py --output-dir ~/objaverse_curated --dry-run

  # Filter + sample 10K + download:
  python curate_objaverse.py --output-dir ~/objaverse_curated

  # Smaller sample:
  python curate_objaverse.py --output-dir ~/objaverse_curated --sample-size 5000

Then run build_holodeck_pack.py to prepare for Holodeck.
"""

import argparse
import json
import os
import random
import shutil

import numpy as np

random.seed(42)
np.random.seed(42)

# ==========================================
# Indoor scene categories for filtering
# ==========================================
INDOOR_CATEGORIES = [
    # Seating
    "chair", "armchair", "sofa", "couch", "stool", "bench", "ottoman", "recliner",
    # Tables
    "table", "desk", "coffee table", "dining table", "end table", "side table",
    "nightstand", "console",
    # Storage
    "shelf", "bookshelf", "bookcase", "cabinet", "wardrobe", "dresser", "drawer",
    "chest", "closet", "rack", "cupboard",
    # Beds
    "bed", "mattress", "crib", "bunk",
    # Lighting
    "lamp", "chandelier", "sconce", "lantern", "candle",
    # Decor
    "vase", "plant", "pot", "painting", "frame", "mirror", "clock", "sculpture",
    "figurine", "statue", "ornament", "decoration",
    # Kitchenware
    "mug", "cup", "bowl", "plate", "dish", "glass", "bottle", "pitcher",
    "teapot", "kettle", "pan", "pot", "utensil", "fork", "knife", "spoon",
    # Appliances
    "television", "tv", "monitor", "computer", "laptop", "microwave", "oven",
    "refrigerator", "fridge", "toaster", "blender", "fan",
    # Bathroom
    "toilet", "sink", "bathtub", "shower", "towel",
    # Textiles
    "rug", "carpet", "curtain", "pillow", "cushion", "blanket",
    # Misc indoor
    "book", "box", "basket", "tray", "bin", "container",
    "phone", "radio", "speaker",
]

# Scale plausibility ranges (height in meters)
SCALE_RANGES = {
    "mug": (0.08, 0.15), "cup": (0.05, 0.15), "bowl": (0.05, 0.15),
    "plate": (0.01, 0.05), "teapot": (0.1, 0.3), "pitcher": (0.15, 0.3),
    "glass": (0.1, 0.25), "bottle": (0.15, 0.35),
    "television": (0.4, 0.9), "tv": (0.4, 0.9), "monitor": (0.3, 0.6),
    "laptop": (0.01, 0.3), "phone": (0.1, 0.25),
    "dining chair": (0.8, 1.0), "armchair": (0.8, 1.1), "sofa": (0.7, 1.0),
    "couch": (0.7, 1.0), "stool": (0.4, 1.1), "chair": (0.7, 1.1),
    "ottoman": (0.3, 0.5), "bench": (0.4, 0.9), "recliner": (0.8, 1.1),
    "coffee table": (0.35, 0.55), "dining table": (0.7, 0.85),
    "desk": (0.7, 0.85), "table": (0.4, 0.9), "nightstand": (0.5, 0.7),
    "side table": (0.4, 0.7), "end table": (0.4, 0.7), "console": (0.7, 0.9),
    "wardrobe": (1.5, 2.4), "bookcase": (1.2, 2.4), "bookshelf": (1.0, 2.4),
    "cabinet": (0.6, 2.2), "shelf": (0.3, 2.0), "dresser": (0.7, 1.2),
    "drawer": (0.3, 1.0), "cupboard": (0.8, 2.0), "rack": (0.5, 2.0),
    "bed": (0.4, 0.7), "mattress": (0.15, 0.35), "crib": (0.8, 1.2),
    "lamp": (0.3, 1.8), "chandelier": (0.3, 1.0), "sconce": (0.1, 0.4),
    "lantern": (0.15, 0.4), "candle": (0.05, 0.3),
    "vase": (0.1, 0.6), "plant": (0.1, 2.0), "mirror": (0.3, 1.5),
    "clock": (0.1, 0.5), "sculpture": (0.1, 1.0), "figurine": (0.05, 0.3),
    "painting": (0.2, 1.5), "frame": (0.1, 1.0),
    "toilet": (0.35, 0.45), "sink": (0.2, 0.4), "bathtub": (0.5, 0.7),
    "rug": (0.01, 0.05), "carpet": (0.01, 0.05),
    "curtain": (1.5, 3.0), "pillow": (0.1, 0.5), "cushion": (0.1, 0.5),
    "blanket": (0.01, 0.1),
    "book": (0.15, 0.3), "box": (0.1, 0.6), "basket": (0.15, 0.5),
    "refrigerator": (1.5, 2.0), "fridge": (1.5, 2.0),
    "microwave": (0.25, 0.4), "oven": (0.6, 0.9), "toaster": (0.15, 0.25),
    "fan": (0.3, 1.5), "speaker": (0.1, 1.0), "radio": (0.1, 0.3),
}


def match_category(text, categories):
    """Find the best matching category. Longest match first for specificity."""
    text_lower = text.lower()
    for cat in sorted(categories, key=len, reverse=True):
        if cat in text_lower:
            return cat, SCALE_RANGES.get(cat)
    return None, None


def main():
    parser = argparse.ArgumentParser(description="Filter and download Objaverse indoor assets")
    parser.add_argument("--output-dir", default=os.path.expanduser("~/objaverse_curated"))
    parser.add_argument("--sample-size", type=int, default=10000,
                        help="Max assets to sample (default: 10000, 0=all)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Filter only, skip download")
    args = parser.parse_args()

    output_dir = args.output_dir
    glb_dir = os.path.join(output_dir, "glbs")
    os.makedirs(glb_dir, exist_ok=True)

    # Check if we already have a filtered set
    filter_path = os.path.join(output_dir, "filtered_uids.json")
    if os.path.exists(filter_path) and not args.dry_run:
        with open(filter_path) as f:
            matched = json.load(f)
        print(f"Loaded existing filter: {len(matched)} assets from {filter_path}")
        print("Delete filtered_uids.json to re-filter.")
    else:
        import objaverse

        print("Loading Objaverse annotations...")
        annotations = objaverse.load_annotations()
        print(f"Total Objaverse objects: {len(annotations)}")

        # Filter by indoor categories
        matched = {}
        for uid, ann in annotations.items():
            tags = [t["name"].lower() for t in ann.get("tags", [])]
            categories = [c["name"].lower() for c in ann.get("categories", [])]
            name = ann.get("name", "").lower()
            desc = ann.get("description", "").lower()
            combined = " ".join(tags + categories + [name, desc])

            cat, scale_range = match_category(combined, INDOOR_CATEGORIES)
            if cat:
                matched[uid] = {
                    "uid": uid,
                    "name": ann.get("name", ""),
                    "description": ann.get("description", ""),
                    "tags": tags,
                    "categories": categories,
                    "matched_category": cat,
                    "scale_range": list(scale_range) if scale_range else None,
                }

        del annotations  # free ~2-3GB

        print(f"Matched {len(matched)} indoor assets")

        # Category breakdown (pre-sample)
        cat_counts = {}
        for m in matched.values():
            cat_counts[m["matched_category"]] = cat_counts.get(m["matched_category"], 0) + 1
        print("\nCategory breakdown (all matched):")
        for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1])[:25]:
            print(f"  {cat}: {count}")

        # Sample
        sample_size = args.sample_size
        if sample_size and len(matched) > sample_size:
            all_uids = sorted(matched.keys())
            random.seed(42)
            sampled = set(random.sample(all_uids, sample_size))
            matched = {uid: m for uid, m in matched.items() if uid in sampled}
            print(f"\nSampled {len(matched)} (seed=42)")

        # Save
        with open(filter_path, "w") as f:
            json.dump(matched, f, indent=2)
        print(f"Saved to {filter_path}")

    # Save UID list
    uid_list_path = os.path.join(output_dir, "sampled_uids.txt")
    with open(uid_list_path, "w") as f:
        for uid in sorted(matched.keys()):
            f.write(f"{uid}\n")
    print(f"UID list: {uid_list_path} ({len(matched)} UIDs)")

    # Category breakdown
    cat_counts = {}
    for m in matched.values():
        cat_counts[m["matched_category"]] = cat_counts.get(m["matched_category"], 0) + 1
    print("\nCategory breakdown:")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1])[:25]:
        print(f"  {cat}: {count}")

    if args.dry_run:
        print(f"\nDry run complete. Would download {len(matched)} GLBs.")
        return

    # Download (resumable)
    import objaverse

    to_download = [uid for uid in matched if not os.path.exists(os.path.join(glb_dir, f"{uid}.glb"))]
    cached = len(matched) - len(to_download)
    print(f"\nTo download: {len(to_download)}, already cached: {cached}")

    if to_download:
        print("Downloading with 8 parallel workers...")
        try:
            objects = objaverse.load_objects(uids=to_download, download_processes=8)
            copied = 0
            for uid, src in objects.items():
                if src and os.path.exists(src):
                    dest = os.path.join(glb_dir, f"{uid}.glb")
                    if not os.path.exists(dest):
                        shutil.copy2(src, dest)
                        copied += 1
            print(f"Downloaded {copied} new GLBs")
        except Exception as e:
            print(f"Download error: {e}")
            print("Re-run to resume.")

    total = len([f for f in os.listdir(glb_dir) if f.endswith(".glb")])
    print(f"\nTotal GLBs on disk: {total}")
    print(f"\nNext: python build_holodeck_pack.py --input-dir {output_dir}")


if __name__ == "__main__":
    main()
