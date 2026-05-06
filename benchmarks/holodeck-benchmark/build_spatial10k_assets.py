"""
Build Holodeck-compatible asset pack from Spatial10k dataset.

Generates:
  - annotations.json.gz  (metadata per asset)
  - features/clip_features.pkl  (CLIP ViT-L-14 embeddings from 3 render views)
  - features/sbert_features.pkl  (SBERT all-mpnet-base-v2 embeddings from descriptions)

Usage:
  python build_spatial10k_assets.py [--output_dir OUTPUT_DIR]
"""

import argparse
import gzip
import json
import os
import pickle

import numpy as np
import torch
import open_clip
from PIL import Image
from sentence_transformers import SentenceTransformer
from datasets import load_from_disk
from tqdm import tqdm

# Holodeck ref_category mapping based on top_category
# Maps Spatial10k top categories to AI2-THOR ref categories
REF_CATEGORY_MAP = {
    "Animals": "Statue",
    "Animation-like Characters": "Statue",
    "Artistic statues of Ancient Symbols": "Statue",
    "Bathroom": "Undefined",
    "Beach": "Undefined",
    "Bedroom": "Undefined",
    "Bookstore": "Undefined",
    "Building Exterior Props": "Undefined",
    "Casino": "Undefined",
    "Classroom": "Undefined",
    "Clothing": "Cloth",
    "Clothing and accessories": "Cloth",
    "Coffee shop": "Undefined",
    "Commercial": "Undefined",
    "Construction Site Props": "Undefined",
    "Corridor": "Undefined",
    "Cosmic": "Undefined",
    "Cottagecore": "Undefined",
    "Dining": "Undefined",
    "Domestic Furniture LP": "Undefined",
    "Fashion": "Cloth",
    "Fast": "Undefined",
    "Fiction Characters": "Statue",
    "Food": "Apple",
    "Food and Fruits": "Apple",
}

# Placement heuristics based on top_category
FLOOR_CATEGORIES = {
    "Animals", "Animation-like Characters", "Fiction Characters",
    "Domestic Furniture LP", "Bedroom", "Dining", "Bathroom",
    "Classroom", "Coffee shop", "Commercial", "Construction Site Props",
    "Cottagecore", "Casino",
}

WALL_CATEGORIES = {
    "Artistic statues of Ancient Symbols",
}


def build_annotation(asset, top_labels, sub_labels):
    """Convert a Spatial10k asset to Holodeck annotation format."""
    top_cat = top_labels[asset["top_category"]]
    sub_cat = sub_labels[asset["sub_category"]]
    aabb = asset["aabb"]  # meters
    anchor = asset["anchor_origin"]

    # Size in cm (Holodeck expects cm)
    size = [round(aabb[0] * 100), round(aabb[1] * 100), round(aabb[2] * 100)]

    # Bounding box in meters (half-extents from anchor)
    half_x, half_y, half_z = aabb[0] / 2, aabb[1] / 2, aabb[2] / 2
    bbox = {
        "min": {"x": -half_x, "y": 0.0, "z": -half_z},
        "max": {"x": half_x, "y": aabb[1], "z": half_z},
    }

    on_floor = top_cat in FLOOR_CATEGORIES or top_cat not in WALL_CATEGORIES
    on_wall = top_cat in WALL_CATEGORIES
    on_object = max(size) < 50  # small objects can go on surfaces

    return {
        "category": sub_cat.lower().replace(" ", "_"),
        "category_max_scale": 1.0,
        "category_min_scale": 0.8,
        "description": asset["full_description"],
        "pose_z_rot_angle": 0.0,
        "ref_category": REF_CATEGORY_MAP.get(top_cat, "Undefined"),
        "scale": 1.0,
        "uid": asset["asset_id"],
        "z_axis_scale": False,
        "description_auto": asset["brief_description"],
        "size": size,
        "size_annotated_by": "measured",
        "onFloor": on_floor,
        "onObject": on_object,
        "onWall": on_wall,
        "onCeiling": False,
        "location_annotated_by": "heuristic",
        "closet_objaverse_plus_asset": None,
        "thor_metadata": {
            "assetMetadata": {
                "name": asset["asset_id"],
                "objectType": "Undefined",
                "primaryProperty": "Undefined",
                "secondaryProperties": [],
                "boundingBox": bbox,
            }
        },
    }


def compute_clip_features(ds, clip_model, clip_preprocess, device, batch_size=32):
    """Compute CLIP image features from 3 render views per asset."""
    uids = []
    all_features = []

    for i in tqdm(range(0, len(ds), batch_size), desc="CLIP features"):
        batch = ds[i : i + batch_size]
        batch_size_actual = len(batch["asset_id"])

        for view_key in ["render_front", "render_left", "render_right"]:
            images = batch[view_key]
            preprocessed = torch.stack(
                [clip_preprocess(img.convert("RGB")) for img in images]
            ).to(device)

            with torch.no_grad():
                features = clip_model.encode_image(preprocessed)
                features = features.cpu().numpy()

            if view_key == "render_front":
                batch_features = features[:, np.newaxis, :]
            else:
                batch_features = np.concatenate(
                    [batch_features, features[:, np.newaxis, :]], axis=1
                )

        all_features.append(batch_features)
        if i == 0:
            uids = list(batch["asset_id"])
        else:
            uids.extend(batch["asset_id"])

    all_features = np.concatenate(all_features, axis=0).astype(np.float32)
    print(f"CLIP features shape: {all_features.shape}")  # (N, 3, 768)
    return uids, all_features


def compute_sbert_features(ds, sbert_model, batch_size=128):
    """Compute SBERT text features from full_description."""
    uids = ds["asset_id"]
    descriptions = [
        d if d else b
        for d, b in zip(ds["full_description"], ds["brief_description"])
    ]

    all_features = sbert_model.encode(
        descriptions,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    print(f"SBERT features shape: {all_features.shape}")  # (N, 768)
    return list(uids), all_features


def main():
    parser = argparse.ArgumentParser(description="Build Spatial10k assets for Holodeck")
    parser.add_argument(
        "--dataset_path",
        default="/home/ubuntu/spatial10k",
        help="Path to saved Spatial10k dataset",
    )
    parser.add_argument(
        "--output_dir",
        default=os.path.expanduser("~/.objathor-assets/spatial10k"),
        help="Output directory for Holodeck-compatible assets",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "features"), exist_ok=True)

    print(f"Loading dataset from {args.dataset_path}...")
    ds = load_from_disk(args.dataset_path)
    print(f"Loaded {len(ds)} assets")

    top_labels = ds.features["top_category"].names
    sub_labels = ds.features["sub_category"].names

    # 1. Build annotations
    print("\n=== Building annotations ===")
    annotations = {}
    for i in tqdm(range(len(ds)), desc="Annotations"):
        asset = ds[i]
        uid = asset["asset_id"]
        annotations[uid] = build_annotation(asset, top_labels, sub_labels)

    annotations_path = os.path.join(args.output_dir, "annotations.json.gz")
    with gzip.open(annotations_path, "wt", encoding="utf-8") as f:
        json.dump(annotations, f)
    print(f"Saved {len(annotations)} annotations to {annotations_path}")

    # 2. Compute CLIP features
    print("\n=== Computing CLIP features ===")
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
        "ViT-L-14", pretrained="laion2b_s32b_b82k"
    )
    clip_model = clip_model.to(args.device).eval()

    clip_uids, clip_features = compute_clip_features(
        ds, clip_model, clip_preprocess, args.device, args.batch_size
    )

    clip_path = os.path.join(args.output_dir, "features", "clip_features.pkl")
    with open(clip_path, "wb") as f:
        pickle.dump({"uids": clip_uids, "img_features": clip_features}, f)
    print(f"Saved CLIP features to {clip_path}")

    # Free GPU memory
    del clip_model
    torch.cuda.empty_cache()

    # 3. Compute SBERT features
    print("\n=== Computing SBERT features ===")
    sbert_model = SentenceTransformer("all-mpnet-base-v2", device=args.device)

    sbert_uids, sbert_features = compute_sbert_features(
        ds, sbert_model, batch_size=128
    )

    sbert_path = os.path.join(args.output_dir, "features", "sbert_features.pkl")
    with open(sbert_path, "wb") as f:
        pickle.dump({"uids": sbert_uids, "text_features": sbert_features}, f)
    print(f"Saved SBERT features to {sbert_path}")

    # Summary
    print("\n=== Done ===")
    print(f"Output directory: {args.output_dir}")
    print(f"  annotations.json.gz: {len(annotations)} assets")
    print(f"  features/clip_features.pkl: {clip_features.shape}")
    print(f"  features/sbert_features.pkl: {sbert_features.shape}")
    print()
    print("To use with Holodeck, set env vars before running:")
    print(f'  export ASSETS_VERSION="spatial10k"')
    print(f'  export OBJATHOR_ASSETS_BASE_DIR="{os.path.dirname(args.output_dir)}"')


if __name__ == "__main__":
    main()
