#!/usr/bin/env python3
"""
Score Holodeck scene renders using Gemini VLM.

Metrics (1-10 each):
  - Facing Relationships: do seats face tables, sofas face each other
  - Grouping Coherence: are related objects logically clustered
  - Compositional Harmony: overall balance, realism, aesthetic quality

Usage:
  python score_scenes_vlm.py --exp-dir holodecking/exp_2026-04-27_112823/exp_2026-04-27_112823
  python score_scenes_vlm.py --render path/to/topdown.png
"""

import argparse
import base64
import json
import os
import re
import time


PROMPT = """You are evaluating the spatial layout quality of a procedurally generated 3D indoor scene shown from a top-down view.

The image shows a room with furniture and objects placed by an automated system. Evaluate ONLY the spatial arrangement quality, not the rendering quality or texture fidelity.

Score each dimension from 1 (worst) to 10 (best):

1. **Facing Relationships** (1-10): Do seating objects (chairs, sofas) face tables or each other appropriately? Are desks oriented toward walls or windows? Do objects face logical directions for their function?

2. **Grouping Coherence** (1-10): Are functionally related objects placed near each other? For example: nightstand beside bed, chairs around a table, lamp near a desk. Are there logical activity zones?

3. **Compositional Harmony** (1-10): Does the overall layout feel balanced and realistic? Is there appropriate use of space — not too crowded, not too empty? Does it look like a room a human would arrange?

Respond with ONLY this JSON format, no other text:
{"facing": N, "grouping": N, "harmony": N, "notes": "one sentence explanation"}"""


def score_render_gemini(image_path, api_key, model="gemini-2.5-flash"):
    """Score a single render using Gemini."""
    from google import genai

    client = genai.Client(api_key=api_key)

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    response = client.models.generate_content(
        model=model,
        contents=[
            {
                "parts": [
                    {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(image_bytes).decode()}},
                    {"text": PROMPT},
                ]
            }
        ],
    )

    text = response.text.strip()
    # Extract JSON from response
    match = re.search(r"\{[^}]+\}", text)
    if match:
        return json.loads(match.group())
    raise ValueError(f"Could not parse JSON from response: {text[:200]}")


def main():
    parser = argparse.ArgumentParser(description="Score scene renders with Gemini VLM")
    parser.add_argument("--exp-dir", help="Experiment directory")
    parser.add_argument("--render", help="Single PNG to score")
    parser.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY"))
    parser.add_argument("--model", default="gemini-2.5-flash")
    parser.add_argument("--scenes", help="Comma-separated scene prefixes to include (e.g. 001,003,004)")
    parser.add_argument("--output", help="Output JSON path")
    args = parser.parse_args()

    if not args.api_key:
        print("Set GEMINI_API_KEY env var or pass --api-key")
        return

    if args.render:
        scores = score_render_gemini(args.render, args.api_key, args.model)
        print(json.dumps(scores, indent=2))
        return

    if not args.exp_dir:
        parser.print_help()
        return

    results_dir = os.path.join(args.exp_dir, "results")
    packs = sorted(d for d in os.listdir(results_dir) if os.path.isdir(os.path.join(results_dir, d)))

    all_scores = []

    for pack in packs:
        pack_dir = os.path.join(results_dir, pack)
        scenes = sorted(d for d in os.listdir(pack_dir) if os.path.isdir(os.path.join(pack_dir, d)))

        scene_filter = set(args.scenes.split(",")) if args.scenes else None

        for scene_dir in scenes:
            if scene_filter and not any(scene_dir.startswith(p) for p in scene_filter):
                continue
            render_path = os.path.join(pack_dir, scene_dir, "topdown.png")
            score_path = os.path.join(pack_dir, scene_dir, "vlm_scores.json")

            # Resume: skip if already scored
            if os.path.exists(score_path):
                with open(score_path) as f:
                    all_scores.append(json.load(f))
                print(f"  [{pack}] {scene_dir[:40]}... CACHED")
                continue

            if not os.path.exists(render_path):
                continue

            print(f"  [{pack}] {scene_dir[:40]}...", end=" ")
            try:
                vlm_scores = score_render_gemini(render_path, args.api_key, args.model)

                entry = {
                    "scene": scene_dir,
                    "pack": pack,
                    "vlm_metrics": {
                        "facing_relationships": vlm_scores.get("facing"),
                        "grouping_coherence": vlm_scores.get("grouping"),
                        "compositional_harmony": vlm_scores.get("harmony"),
                        "notes": vlm_scores.get("notes", ""),
                    },
                }
                all_scores.append(entry)

                with open(score_path, "w") as f:
                    json.dump(entry, f, indent=2)

                print(f"facing={vlm_scores.get('facing')} group={vlm_scores.get('grouping')} harmony={vlm_scores.get('harmony')}")

                time.sleep(1)  # Rate limit

            except Exception as e:
                print(f"FAILED: {e}")

    # Save all
    output = args.output or os.path.join(args.exp_dir, "vlm_scores_all.json")
    with open(output, "w") as f:
        json.dump(all_scores, f, indent=2)
    print(f"\nSaved {len(all_scores)} scores to {output}")

    # Summary
    print(f"\n{'Pack':<25} {'Facing':>8} {'Grouping':>10} {'Harmony':>10}")
    print("-" * 55)
    for pack in packs:
        pack_scores = [s["vlm_metrics"] for s in all_scores if s["pack"] == pack]
        if not pack_scores:
            continue

        def avg(key):
            vals = [s[key] for s in pack_scores if s[key] is not None]
            return sum(vals) / len(vals) if vals else None

        facing = avg("facing_relationships")
        grouping = avg("grouping_coherence")
        harmony = avg("compositional_harmony")

        print(f"{pack:<25} {facing:>7.1f} {grouping:>9.1f} {harmony:>9.1f}")


if __name__ == "__main__":
    main()
