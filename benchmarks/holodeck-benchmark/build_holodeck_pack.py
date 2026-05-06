#!/usr/bin/env python3
"""
Build a Holodeck-compatible asset pack from a directory of GLBs + metadata.

Input: a directory containing:
  filtered_uids.json   # per-asset metadata (uid, name, description, matched_category, scale_range)
  glbs/                # GLB files named <uid>.glb

Output: a Holodeck asset pack at --pack-dir with:
  annotations.json.gz
  features/clip_features.pkl
  features/sbert_features.pkl
  assets/<uid>/<uid>.pkl.gz + textures

Steps:
  analyze    — compute bounding boxes, apply scale plausibility filter
  convert    — GLB -> THOR pkl.gz format (parallel via xargs)
  embeddings — CLIP + SBERT features + annotations.json.gz

Usage:
  # Run all steps:
  python build_holodeck_pack.py --input-dir ~/objaverse_curated

  # Or step by step:
  python build_holodeck_pack.py --input-dir ~/objaverse_curated --step analyze
  python build_holodeck_pack.py --input-dir ~/objaverse_curated --step convert
  python build_holodeck_pack.py --input-dir ~/objaverse_curated --step embeddings

  # Works with any asset source — just provide filtered_uids.json + glbs/
  python build_holodeck_pack.py --input-dir ~/my_custom_assets
"""

import argparse
import gzip
import json
import math
import os
import pickle
import subprocess
import sys

import numpy as np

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

SPS_THRESHOLD = 0.3

FLOOR_CATEGORIES = {
    "chair", "armchair", "sofa", "couch", "stool", "bench", "table", "desk",
    "bed", "wardrobe", "bookcase", "bookshelf", "cabinet", "dresser", "shelf",
    "rack", "lamp", "plant", "refrigerator", "fridge", "toilet", "bathtub",
    "fan", "ottoman", "recliner", "cupboard", "nightstand",
}

WALL_CATEGORIES = {"painting", "frame", "mirror", "clock", "sconce", "curtain"}


def calc_sps(height, lower, upper):
    h = (upper - lower) / 2.0
    if h <= 0:
        return 0.0
    if lower <= height <= upper:
        return 1.0
    d = lower - height if height < lower else height - upper
    return math.exp(-((d / h) ** 2))


def _analyze_one(item):
    """Analyze a single GLB. Top-level for multiprocessing."""
    import trimesh

    uid, glb_path, matched_category, scale_range = item
    if not os.path.exists(glb_path):
        return None

    try:
        scene = trimesh.load(glb_path, force=None)
        if isinstance(scene, trimesh.Scene):
            meshes = [g for g in scene.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not meshes:
                return None
            mesh = trimesh.util.concatenate(meshes)
        else:
            mesh = scene

        dims = mesh.bounds[1] - mesh.bounds[0]
        height = float(dims[1])
        aabb = [float(dims[0]), float(dims[1]), float(dims[2])]

        sps = calc_sps(height, scale_range[0], scale_range[1]) if scale_range else 1.0

        return {
            "uid": uid, "aabb": aabb, "height": height,
            "matched_category": matched_category, "scale_range": scale_range,
            "sps": round(sps, 4), "pass_sps": sps >= SPS_THRESHOLD,
            "vertices": len(mesh.vertices), "faces": len(mesh.faces),
        }
    except Exception as e:
        return {"uid": uid, "error": str(e), "pass_sps": False}


def step_analyze(input_dir, pack_dir):
    """Compute bounding boxes and apply scale plausibility filter."""
    from multiprocessing import Pool, cpu_count
    from tqdm import tqdm

    glb_dir = os.path.join(input_dir, "glbs")
    filter_path = os.path.join(input_dir, "filtered_uids.json")
    with open(filter_path) as f:
        filtered = json.load(f)

    results_path = os.path.join(pack_dir, "analysis_results.json")
    results = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            results = json.load(f)
        print(f"Resuming: {len(results)} already analyzed")

    work = [
        (uid, os.path.join(glb_dir, f"{uid}.glb"), meta["matched_category"], meta.get("scale_range"))
        for uid, meta in filtered.items()
        if uid not in results
    ]

    if not work:
        print("All assets already analyzed")
    else:
        workers = min(cpu_count(), 4)
        print(f"Analyzing {len(work)} assets with {workers} workers...")

        save_counter = 0
        with Pool(processes=workers, maxtasksperchild=50) as pool:
            for result in tqdm(
                pool.imap_unordered(_analyze_one, work, chunksize=1),
                total=len(work), desc="Analyzing", unit="asset", miniters=1,
            ):
                if result is not None:
                    results[result["uid"]] = result
                save_counter += 1
                if save_counter % 200 == 0:
                    with open(results_path, "w") as f:
                        json.dump(results, f)

    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    passed = [r for r in results.values() if r.get("pass_sps")]
    print(f"\nAnalysis: {len(results)} total, {len(passed)} pass SPS (>= {SPS_THRESHOLD})")

    passing_path = os.path.join(pack_dir, "passing_uids.json")
    with open(passing_path, "w") as f:
        json.dump({r["uid"]: r for r in passed}, f, indent=2)
    print(f"Saved {len(passed)} passing UIDs to {passing_path}")


def step_convert(input_dir, pack_dir):
    """Convert passing GLBs to THOR pkl.gz format."""
    glb_dir = os.path.join(input_dir, "glbs")
    assets_dir = os.path.join(pack_dir, "assets")
    os.makedirs(assets_dir, exist_ok=True)

    passing_path = os.path.join(pack_dir, "passing_uids.json")
    with open(passing_path) as f:
        passing = json.load(f)

    # Count already converted
    already = sum(1 for uid in passing if os.path.exists(os.path.join(assets_dir, uid, f"{uid}.pkl.gz")))
    remaining = len(passing) - already
    print(f"Assets: {len(passing)} passing, {already} already converted, {remaining} remaining")

    if remaining == 0:
        print("All assets already converted")
        return

    # Write GLB paths for xargs
    glb_list = os.path.join(pack_dir, "glb_list.txt")
    with open(glb_list, "w") as f:
        for uid in passing:
            if not os.path.exists(os.path.join(assets_dir, uid, f"{uid}.pkl.gz")):
                glb_path = os.path.join(glb_dir, f"{uid}.glb")
                if os.path.exists(glb_path):
                    f.write(f"{glb_path}\n")

    convert_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "convert_one.py")

    print(f"Converting {remaining} assets with 4 workers...")
    result = subprocess.run(
        f"cat {glb_list} | xargs -0 -P4 -I{{}} python3 {convert_script} {{}} {assets_dir}",
        shell=True, capture_output=True, text=True,
    )
    # xargs with newlines not -0
    result = subprocess.run(
        ["xargs", "-P4", "-I{}", "python3", convert_script, "{}", assets_dir],
        stdin=open(glb_list), capture_output=True, text=True,
    )

    converted = sum(1 for uid in passing if os.path.exists(os.path.join(assets_dir, uid, f"{uid}.pkl.gz")))
    print(f"Converted: {converted}/{len(passing)}")
    if result.stderr:
        errors = [l for l in result.stderr.strip().split("\n") if l.startswith("FAIL")]
        if errors:
            print(f"Errors: {len(errors)}")
            for e in errors[:5]:
                print(f"  {e}")


def step_embeddings(input_dir, pack_dir):
    """Generate CLIP + SBERT embeddings + annotations.json.gz."""
    import torch
    import open_clip
    from sentence_transformers import SentenceTransformer
    from tqdm import tqdm

    passing_path = os.path.join(pack_dir, "passing_uids.json")
    with open(passing_path) as f:
        passing = json.load(f)

    filter_path = os.path.join(input_dir, "filtered_uids.json")
    with open(filter_path) as f:
        filtered = json.load(f)

    features_dir = os.path.join(pack_dir, "features")
    os.makedirs(features_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Build annotations
    print(f"Building annotations for {len(passing)} assets...")
    annotations = {}
    for uid, analysis in passing.items():
        meta = filtered.get(uid, {})
        aabb = analysis.get("aabb", [1, 1, 1])
        size_cm = [round(d * 100) for d in aabb]
        cat = analysis.get("matched_category", "unknown")

        annotations[uid] = {
            "category": cat,
            "category_max_scale": 1.2,
            "category_min_scale": 0.8,
            "description": meta.get("description", meta.get("name", "")),
            "pose_z_rot_angle": 0.0,
            "ref_category": "Undefined",
            "scale": 1.0,
            "uid": uid,
            "z_axis_scale": False,
            "description_auto": meta.get("name", ""),
            "size": size_cm,
            "size_annotated_by": "measured",
            "onFloor": cat in FLOOR_CATEGORIES,
            "onObject": max(size_cm) < 50,
            "onWall": cat in WALL_CATEGORIES,
            "onCeiling": False,
            "location_annotated_by": "heuristic",
            "closet_objaverse_plus_asset": None,
            "thor_metadata": {
                "assetMetadata": {
                    "name": uid,
                    "objectType": "Undefined",
                    "primaryProperty": "Undefined",
                    "secondaryProperties": [],
                    "boundingBox": {
                        "min": {"x": -aabb[0]/2, "y": 0.0, "z": -aabb[2]/2},
                        "max": {"x": aabb[0]/2, "y": aabb[1], "z": aabb[2]/2},
                    },
                }
            },
        }

    ann_path = os.path.join(pack_dir, "annotations.json.gz")
    with gzip.open(ann_path, "wt") as f:
        json.dump(annotations, f)
    print(f"Saved {len(annotations)} annotations")

    # CLIP features (text-based, fast)
    print("\nCLIP features (text mode)...")
    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="laion2b_s32b_b82k")
    clip_model = clip_model.to(device).eval()
    clip_tokenizer = open_clip.get_tokenizer("ViT-L-14")

    uids = list(annotations.keys())
    BATCH = 64
    clip_features = []

    for i in tqdm(range(0, len(uids), BATCH), desc="CLIP", unit="batch"):
        batch_uids = uids[i:i + BATCH]
        texts = [
            f"a 3D model of {annotations[u].get('description') or annotations[u].get('description_auto', 'an object')}"
            for u in batch_uids
        ]
        tokens = clip_tokenizer(texts).to(device)
        with torch.no_grad():
            feats = clip_model.encode_text(tokens).cpu().numpy()
        clip_features.append(np.stack([feats, feats, feats], axis=1))

    clip_arr = np.concatenate(clip_features, axis=0).astype(np.float32)
    with open(os.path.join(features_dir, "clip_features.pkl"), "wb") as f:
        pickle.dump({"uids": uids, "img_features": clip_arr}, f)
    print(f"CLIP: {clip_arr.shape}")

    del clip_model
    torch.cuda.empty_cache()

    # SBERT features
    print("\nSBERT features...")
    sbert = SentenceTransformer("all-mpnet-base-v2", device=device)
    descs = [annotations[u].get("description") or annotations[u].get("description_auto", "") for u in uids]
    sbert_arr = sbert.encode(descs, batch_size=128, show_progress_bar=True,
                             convert_to_numpy=True).astype(np.float32)

    with open(os.path.join(features_dir, "sbert_features.pkl"), "wb") as f:
        pickle.dump({"uids": uids, "text_features": sbert_arr}, f)
    print(f"SBERT: {sbert_arr.shape}")

    print(f"\nPack ready at: {pack_dir}")
    print(f"Install: cp -r {pack_dir}/* ~/.objathor-assets/<pack_name>/")


def main():
    parser = argparse.ArgumentParser(
        description="Build a Holodeck asset pack from GLBs + metadata",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input-dir", required=True,
                        help="Directory with filtered_uids.json + glbs/")
    parser.add_argument("--pack-dir", default=None,
                        help="Output pack directory (default: <input-dir>/holodeck_pack)")
    parser.add_argument("--step", choices=["analyze", "convert", "embeddings", "all"], default="all")
    args = parser.parse_args()

    pack_dir = args.pack_dir or os.path.join(args.input_dir, "holodeck_pack")
    os.makedirs(pack_dir, exist_ok=True)

    steps = {
        "analyze": lambda: step_analyze(args.input_dir, pack_dir),
        "convert": lambda: step_convert(args.input_dir, pack_dir),
        "embeddings": lambda: step_embeddings(args.input_dir, pack_dir),
    }

    if args.step == "all":
        for name in ["analyze", "convert", "embeddings"]:
            print(f"\n{'='*60}")
            print(f"Step: {name}")
            print(f"{'='*60}")
            steps[name]()
    else:
        steps[args.step]()


if __name__ == "__main__":
    main()
