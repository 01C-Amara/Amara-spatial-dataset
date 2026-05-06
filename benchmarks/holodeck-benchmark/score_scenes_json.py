#!/usr/bin/env python3
"""
Compute spatial quality metrics from Holodeck scene JSON files.

Metrics:
  - Object Overlap: count of intersecting floor object bounding polygons
  - Wall Proximity: avg distance of floor objects to nearest wall (m)
  - Object Containment: % of objects inside their room boundary
  - Floor Contact: % of floor objects with plausible Y position
  - Scale Consistency: avg scale plausibility score vs planned sizes
  - Spacing Regularity: uniformity of spacing for repeated objects

Usage:
  python score_scenes_json.py --exp-dir holodecking/exp_2026-04-27_112823/exp_2026-04-27_112823
  python score_scenes_json.py --scene-json path/to/scene.json
"""

import argparse
import json
import math
import os
from collections import defaultdict

from shapely.geometry import Polygon, Point, LineString


def load_scene(path):
    with open(path) as f:
        return json.load(f)


def get_floor_objects(scene):
    """Get all floor-placed objects with positions and vertices."""
    objs = []
    for obj in scene.get("objects", []):
        if obj.get("position") and obj.get("vertices"):
            objs.append(obj)
    return objs


def get_all_objects(scene):
    """Get all objects with positions."""
    return [o for o in scene.get("objects", []) if o.get("position")]


def get_wall_segments(scene):
    """Extract 2D wall segments."""
    segments = []
    for wall in scene.get("walls", []):
        seg = wall.get("segment")
        if seg and len(seg) == 2:
            segments.append(seg)
    return segments


def get_room_polygons(scene):
    """Get room floor polygons as {roomId: Polygon}."""
    polys = {}
    for room in scene.get("rooms", []):
        verts = room.get("vertices", [])
        rid = room.get("id") or room.get("roomType", "unknown")
        if len(verts) >= 3:
            # Vertices may be in cm or m — check magnitude
            if max(max(abs(v[0]) for v in verts), max(abs(v[1]) for v in verts)) > 100:
                verts = [[v[0] / 100, v[1] / 100] for v in verts]
            try:
                polys[rid] = Polygon(verts)
            except Exception:
                pass
    return polys


def obj_footprint(obj):
    """Get 2D footprint polygon from object vertices."""
    verts = obj.get("vertices", [])
    if len(verts) >= 3:
        # Vertices may be in cm — normalize
        if max(max(abs(v[0]) for v in verts), max(abs(v[1]) for v in verts)) > 100:
            verts = [[v[0] / 100, v[1] / 100] for v in verts]
        try:
            p = Polygon(verts)
            if p.is_valid:
                return p
        except Exception:
            pass
    return None


def compute_overlap(floor_objects):
    """Count pairs of floor objects with intersecting 2D footprints."""
    polys = []
    for obj in floor_objects:
        fp = obj_footprint(obj)
        if fp:
            polys.append((obj, fp))

    overlap_count = 0
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            try:
                if polys[i][1].intersects(polys[j][1]):
                    intersection = polys[i][1].intersection(polys[j][1])
                    if intersection.area > 0.01:  # >1cm^2 overlap threshold
                        overlap_count += 1
            except Exception:
                pass

    return overlap_count


def compute_wall_proximity(floor_objects, wall_segments):
    """Average min distance from floor objects to nearest wall segment."""
    if not floor_objects or not wall_segments:
        return None

    lines = []
    for seg in wall_segments:
        try:
            lines.append(LineString(seg))
        except Exception:
            pass

    if not lines:
        return None

    distances = []
    for obj in floor_objects:
        pos = obj["position"]
        pt = Point(pos["x"], pos["z"])
        min_dist = min(line.distance(pt) for line in lines)
        distances.append(min_dist)

    return sum(distances) / len(distances) if distances else None


def compute_containment(all_objects, room_polygons):
    """% of objects whose XZ position falls inside their room polygon."""
    if not all_objects:
        return None

    inside = 0
    total = 0

    for obj in all_objects:
        pos = obj["position"]
        rid = obj.get("roomId", "")
        pt = Point(pos["x"], pos["z"])

        # Try matching room by ID
        contained = False
        if rid in room_polygons:
            contained = room_polygons[rid].contains(pt)
        else:
            # Try any room
            contained = any(poly.contains(pt) for poly in room_polygons.values())

        if contained:
            inside += 1
        total += 1

    return (inside / total * 100) if total > 0 else None


def compute_floor_contact(floor_objects):
    """% of floor objects with plausible Y position (0 to 1.5m)."""
    if not floor_objects:
        return None

    good = sum(1 for obj in floor_objects if -0.1 <= obj["position"]["y"] <= 1.5)
    return (good / len(floor_objects) * 100) if floor_objects else None


def compute_scale_consistency(scene):
    """Compare planned sizes vs known plausible ranges. Returns avg SPS."""
    plan = scene.get("object_selection_plan", {})
    if not plan:
        return None

    RANGES = {
        "chair": (70, 110), "armchair": (80, 110), "sofa": (70, 100),
        "stool": (40, 110), "bench": (40, 90), "table": (40, 90),
        "desk": (70, 85), "coffee table": (35, 55), "dining table": (70, 85),
        "bed": (40, 70), "wardrobe": (150, 240), "bookshelf": (100, 240),
        "cabinet": (60, 220), "shelf": (30, 200), "lamp": (30, 180),
        "nightstand": (50, 70), "toilet": (35, 45), "bathtub": (50, 70),
        "sink": (20, 40), "refrigerator": (150, 200), "microwave": (25, 40),
    }

    scores = []
    for room_plan in plan.values():
        if not isinstance(room_plan, dict):
            continue
        for obj_name, obj_info in room_plan.items():
            if not isinstance(obj_info, dict):
                continue
            size = obj_info.get("size", [])
            if not size or len(size) < 3:
                continue
            height_cm = max(size)  # tallest dimension
            name_lower = obj_name.lower().replace("_", " ")

            for cat, (lo, hi) in RANGES.items():
                if cat in name_lower:
                    h = (hi - lo) / 2
                    if h <= 0:
                        continue
                    if lo <= height_cm <= hi:
                        sps = 1.0
                    else:
                        d = lo - height_cm if height_cm < lo else height_cm - hi
                        sps = math.exp(-((d / h) ** 2))
                    scores.append(sps)
                    break

    return sum(scores) / len(scores) if scores else None


def compute_spacing_regularity(floor_objects):
    """For repeated objects (same assetId), compute spacing uniformity."""
    groups = defaultdict(list)
    for obj in floor_objects:
        aid = obj.get("assetId", "")
        if aid:
            pos = obj["position"]
            groups[aid].append((pos["x"], pos["z"]))

    regularities = []
    for aid, positions in groups.items():
        if len(positions) < 3:
            continue
        # Compute all pairwise distances
        dists = []
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                dx = positions[i][0] - positions[j][0]
                dz = positions[i][1] - positions[j][1]
                dists.append(math.sqrt(dx * dx + dz * dz))
        if dists:
            mean_d = sum(dists) / len(dists)
            if mean_d > 0:
                std_d = math.sqrt(sum((d - mean_d) ** 2 for d in dists) / len(dists))
                cv = std_d / mean_d  # coefficient of variation
                regularities.append(1.0 - min(cv, 1.0))  # 1 = perfectly regular, 0 = chaotic

    return sum(regularities) / len(regularities) if regularities else None


def score_scene(scene_path):
    """Compute all JSON-derived metrics for a scene."""
    scene = load_scene(scene_path)

    floor_objects = get_floor_objects(scene)
    all_objects = get_all_objects(scene)
    wall_segments = get_wall_segments(scene)
    room_polygons = get_room_polygons(scene)

    return {
        "object_overlap_count": compute_overlap(floor_objects),
        "wall_proximity_avg_m": round(compute_wall_proximity(floor_objects, wall_segments), 3) if compute_wall_proximity(floor_objects, wall_segments) is not None else None,
        "containment_pct": round(compute_containment(all_objects, room_polygons), 1) if compute_containment(all_objects, room_polygons) is not None else None,
        "floor_contact_pct": round(compute_floor_contact(floor_objects), 1) if compute_floor_contact(floor_objects) is not None else None,
        "scale_consistency_avg_sps": round(compute_scale_consistency(scene), 3) if compute_scale_consistency(scene) is not None else None,
        "spacing_regularity": round(compute_spacing_regularity(floor_objects), 3) if compute_spacing_regularity(floor_objects) is not None else None,
        "total_objects": len(all_objects),
        "floor_objects": len(floor_objects),
    }


def main():
    parser = argparse.ArgumentParser(description="Score Holodeck scenes from JSON")
    parser.add_argument("--exp-dir", help="Experiment directory")
    parser.add_argument("--scene-json", help="Single scene JSON to score")
    parser.add_argument("--scenes", help="Comma-separated scene prefixes to include (e.g. 001,003,004)")
    parser.add_argument("--output", help="Output JSON path")
    args = parser.parse_args()

    if args.scene_json:
        scores = score_scene(args.scene_json)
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
            scene_path = os.path.join(pack_dir, scene_dir, "scene.json")
            if not os.path.exists(scene_path):
                continue

            print(f"  [{pack}] {scene_dir[:40]}...", end=" ")
            try:
                scores = score_scene(scene_path)
                entry = {
                    "scene": scene_dir,
                    "pack": pack,
                    "json_metrics": scores,
                }
                all_scores.append(entry)

                # Save per-scene
                score_path = os.path.join(pack_dir, scene_dir, "json_scores.json")
                with open(score_path, "w") as f:
                    json.dump(entry, f, indent=2)

                print(f"overlap={scores['object_overlap_count']} contain={scores['containment_pct']}% floor={scores['floor_contact_pct']}%")
            except Exception as e:
                print(f"FAILED: {e}")

    # Save all scores
    output = args.output or os.path.join(args.exp_dir, "json_scores_all.json")
    with open(output, "w") as f:
        json.dump(all_scores, f, indent=2)
    print(f"\nSaved {len(all_scores)} scores to {output}")

    # Print summary table
    print(f"\n{'Pack':<25} {'Overlap':>8} {'Contain%':>10} {'Floor%':>8} {'WallProx':>10} {'ScaleSPS':>10} {'Spacing':>10} {'Objects':>8}")
    print("-" * 95)
    for pack in packs:
        pack_scores = [s["json_metrics"] for s in all_scores if s["pack"] == pack]
        if not pack_scores:
            continue
        n = len(pack_scores)

        def avg(key):
            vals = [s[key] for s in pack_scores if s[key] is not None]
            return sum(vals) / len(vals) if vals else None

        overlap = avg("object_overlap_count")
        contain = avg("containment_pct")
        floor = avg("floor_contact_pct")
        wall = avg("wall_proximity_avg_m")
        scale = avg("scale_consistency_avg_sps")
        spacing = avg("spacing_regularity")
        objects = avg("total_objects")

        print(f"{pack:<25} {overlap:>8.1f} {contain:>9.1f}% {floor:>7.1f}% {wall:>9.3f} {scale if scale else 'N/A':>10} {spacing if spacing else 'N/A':>10} {objects:>7.0f}")


if __name__ == "__main__":
    main()
