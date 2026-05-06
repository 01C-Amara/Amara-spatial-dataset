#!/usr/bin/env python3
"""
Holodeck Batch Experiment Runner.

Generates scenes from a list of prompts with one or both asset packs,
organized for scientific comparison.

Usage:
  # Dry run (prints what would be generated):
  python run_experiment.py --prompts-file prompts.txt --dry-run

  # Run both asset packs:
  python run_experiment.py --prompts-file prompts.txt --packs both

  # Run single pack:
  python run_experiment.py --prompts-file prompts.txt --packs spatial10k

  # Single prompt:
  python run_experiment.py --prompts "a small bedroom" --packs both
"""

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

# Deterministic seeds
random.seed(42)
np.random.seed(42)

HOLODECK_DIR = os.path.expanduser("~/Holodeck")

PACK_CONFIGS = {
    "default": {
        "ASSETS_VERSION": "2023_09_23",
        "HD_BASE_VERSION": "2023_09_23",
    },
    "spatial10k": {
        "ASSETS_VERSION": "spatial10k",
        "HD_BASE_VERSION": "spatial10k",
    },
    "objaverse_curated": {
        "ASSETS_VERSION": "objaverse_curated",
        "HD_BASE_VERSION": "objaverse_curated",
    },
}


def slugify(text, max_len=50):
    """Convert prompt to filesystem-safe directory name."""
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:max_len]


def load_prompts(args):
    """Load prompts from --prompts or --prompts-file."""
    if args.prompts:
        return [p.strip() for p in args.prompts.split(";") if p.strip()]
    if args.prompts_file:
        with open(args.prompts_file) as f:
            return [line.strip() for line in f if line.strip() and not line.startswith("#")]
    return []


def generate_scene(prompt, pack_name, output_dir, holodeck_dir):
    """Run Holodeck for a single prompt + pack. Returns metadata dict."""
    env = os.environ.copy()
    pack_cfg = PACK_CONFIGS[pack_name]
    env["ASSETS_VERSION"] = pack_cfg["ASSETS_VERSION"]
    env["HD_BASE_VERSION"] = pack_cfg["HD_BASE_VERSION"]
    env.setdefault("DISPLAY", ":99")

    tmp_dir = os.path.join(output_dir, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    meta = {
        "prompt": prompt,
        "pack": pack_name,
        "status": "running",
        "start_time": datetime.now(timezone.utc).isoformat(),
    }

    t0 = time.time()
    try:
        result = subprocess.run(
            [
                sys.executable, "-u",
                os.path.join(holodeck_dir, "ai2holodeck", "main.py"),
                "--query", prompt,
                "--save_dir", tmp_dir,
            ],
            capture_output=True,
            text=True,
            timeout=1800,  # 30 min timeout
            env=env,
            cwd=holodeck_dir,
        )
        elapsed = time.time() - t0
        meta["elapsed_s"] = round(elapsed, 1)
        meta["stdout_tail"] = result.stdout[-500:] if result.stdout else ""
        meta["stderr_tail"] = result.stderr[-500:] if result.stderr else ""

        # Find generated scene
        scene_dirs = [
            d for d in os.listdir(tmp_dir)
            if os.path.isdir(os.path.join(tmp_dir, d)) and not d.startswith("_")
        ]

        if not scene_dirs:
            meta["status"] = "failed"
            meta["error"] = "no scene directory produced"
            return meta

        scene_dir = os.path.join(tmp_dir, scene_dirs[0])
        json_files = [f for f in os.listdir(scene_dir) if f.endswith(".json")]
        png_files = [f for f in os.listdir(scene_dir) if f.endswith(".png")]

        if json_files:
            shutil.copy2(os.path.join(scene_dir, json_files[0]), os.path.join(output_dir, "scene.json"))
        if png_files:
            shutil.copy2(os.path.join(scene_dir, png_files[0]), os.path.join(output_dir, "topdown.png"))

        # Analyze assets used
        if json_files:
            with open(os.path.join(output_dir, "scene.json")) as f:
                scene_data = json.load(f)
            asset_ids = re.findall(r'"assetId":\s*"([^"]+)"', json.dumps(scene_data))
            spatial_assets = [a for a in asset_ids if "SM_MeshGen" in a]
            thor_assets = [a for a in asset_ids if "SM_MeshGen" not in a]
            meta["total_assets"] = len(asset_ids)
            meta["spatial10k_assets"] = len(spatial_assets)
            meta["thor_base_assets"] = len(thor_assets)
            meta["unique_assets"] = len(set(asset_ids))

        meta["status"] = "success"

    except subprocess.TimeoutExpired:
        meta["status"] = "timeout"
        meta["elapsed_s"] = 1800
        meta["error"] = "timed out after 30 minutes"
    except Exception as e:
        meta["status"] = "failed"
        meta["error"] = str(e)
        meta["elapsed_s"] = round(time.time() - t0, 1)
    finally:
        # Cleanup tmp
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return meta


def run_experiment(args):
    prompts = load_prompts(args)
    if not prompts:
        print("No prompts provided. Use --prompts or --prompts-file.")
        return

    if "all" in args.packs:
        packs = list(PACK_CONFIGS.keys())
    else:
        packs = args.packs

    exp_id = args.experiment_id or f"exp_{datetime.now().strftime('%Y-%m-%d_%H%M%S')}"
    exp_dir = os.path.join(args.output_dir, exp_id)

    # Save config
    config = {
        "experiment_id": exp_id,
        "created": datetime.now(timezone.utc).isoformat(),
        "prompts": prompts,
        "packs": packs,
        "holodeck_dir": HOLODECK_DIR,
        "pack_configs": {p: PACK_CONFIGS[p] for p in packs},
    }
    os.makedirs(exp_dir, exist_ok=True)
    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    total = len(prompts) * len(packs)
    print(f"Experiment: {exp_id}")
    print(f"Prompts: {len(prompts)}, Packs: {packs}, Total scenes: {total}")
    print(f"Output: {exp_dir}")

    if args.dry_run:
        print("\n--- Dry run ---")
        for pack in packs:
            for i, prompt in enumerate(prompts, 1):
                slug = slugify(prompt)
                print(f"  [{pack}] {i:03d}_{slug}/")
        return

    all_meta = []

    for pack in packs:
        print(f"\n{'='*60}")
        print(f"Asset pack: {pack}")
        print(f"{'='*60}")

        for i, prompt in enumerate(prompts, 1):
            slug = slugify(prompt)
            scene_dir = os.path.join(exp_dir, "results", pack, f"{i:03d}_{slug}")
            os.makedirs(scene_dir, exist_ok=True)

            # Resume: skip if scene.json already exists
            if os.path.exists(os.path.join(scene_dir, "scene.json")):
                print(f"  [{i}/{len(prompts)}] SKIP (exists): {prompt}")
                # Load existing metadata
                meta_path = os.path.join(scene_dir, "metadata.json")
                if os.path.exists(meta_path):
                    with open(meta_path) as f:
                        all_meta.append(json.load(f))
                continue

            print(f"  [{i}/{len(prompts)}] Generating: {prompt}")
            meta = generate_scene(prompt, pack, scene_dir, HOLODECK_DIR)

            # Save metadata
            with open(os.path.join(scene_dir, "metadata.json"), "w") as f:
                json.dump(meta, f, indent=2)

            all_meta.append(meta)
            status = meta["status"]
            elapsed = meta.get("elapsed_s", "?")
            assets = meta.get("total_assets", "?")
            print(f"           {status} ({elapsed}s, {assets} assets)")

    # Generate summary
    summary = {
        "experiment_id": exp_id,
        "completed": datetime.now(timezone.utc).isoformat(),
        "total_scenes": total,
        "results": {},
    }

    for pack in packs:
        pack_meta = [m for m in all_meta if m.get("pack") == pack]
        succeeded = [m for m in pack_meta if m.get("status") == "success"]
        failed = [m for m in pack_meta if m.get("status") != "success"]

        summary["results"][pack] = {
            "total": len(pack_meta),
            "succeeded": len(succeeded),
            "failed": len(failed),
            "avg_time_s": round(
                sum(m.get("elapsed_s", 0) for m in succeeded) / max(len(succeeded), 1), 1
            ),
            "avg_assets": round(
                sum(m.get("total_assets", 0) for m in succeeded) / max(len(succeeded), 1), 1
            ),
            "avg_spatial10k_assets": round(
                sum(m.get("spatial10k_assets", 0) for m in succeeded) / max(len(succeeded), 1), 1
            ),
            "avg_thor_assets": round(
                sum(m.get("thor_base_assets", 0) for m in succeeded) / max(len(succeeded), 1), 1
            ),
            "errors": [
                {"prompt": m["prompt"], "error": m.get("error", "unknown")}
                for m in failed
            ],
        }

    with open(os.path.join(exp_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"Experiment complete: {exp_id}")
    for pack in packs:
        r = summary["results"][pack]
        print(f"  {pack}: {r['succeeded']}/{r['total']} succeeded, avg {r['avg_time_s']}s, avg {r['avg_assets']} assets")
    print(f"\nResults: {exp_dir}")
    print(f"Download: scp -r ubuntu@<IP>:{exp_dir}/ .")


def main():
    parser = argparse.ArgumentParser(
        description="Holodeck batch experiment runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--prompts", help="Semicolon-separated prompts")
    parser.add_argument("--prompts-file", help="File with prompts (one per line)")
    parser.add_argument("--packs", choices=["all", "default", "spatial10k", "objaverse_curated"], default="all", nargs="+")
    parser.add_argument("--experiment-id", help="Experiment name (auto-generated if omitted)")
    parser.add_argument("--output-dir", default=os.path.expanduser("~/experiments"))
    parser.add_argument("--dry-run", action="store_true", help="Print plan without generating")
    args = parser.parse_args()

    run_experiment(args)


if __name__ == "__main__":
    main()
