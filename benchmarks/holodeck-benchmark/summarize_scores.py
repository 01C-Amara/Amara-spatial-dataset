#!/usr/bin/env python3
"""
Aggregate scene quality scores into comparison tables.

Reads json_scores_all.json and vlm_scores_all.json from an experiment,
produces a combined summary CSV and LaTeX table.

Usage:
  python summarize_scores.py --exp-dir holodecking/exp_2026-04-27_112823/exp_2026-04-27_112823
"""

import argparse
import json
import os
import math


def load_scores(exp_dir, filename):
    path = os.path.join(exp_dir, filename)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return []


def avg_std(values):
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) > 1:
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
    else:
        std = 0.0
    return mean, std


def fmt(mean, std):
    if mean is None:
        return "N/A"
    return f"{mean:.2f} +/- {std:.2f}"


def fmt_latex(mean, std):
    if mean is None:
        return "N/A"
    return f"${mean:.2f} \\pm {std:.2f}$"


PACK_DISPLAY = {
    "default": "Default (AllenAI)",
    "spatial10k": "AmaraSpatial-10K",
    "objaverse_curated": "Objaverse 01C",
}

JSON_METRICS = [
    ("object_overlap_count", "Object Overlap", "lower is better"),
    ("wall_proximity_avg_m", "Wall Proximity (m)", "lower is better"),
    ("containment_pct", "Containment (%)", "higher is better"),
    ("floor_contact_pct", "Floor Contact (%)", "higher is better"),
    ("scale_consistency_avg_sps", "Scale Consistency", "higher is better"),
    ("spacing_regularity", "Spacing Regularity", "higher is better"),
]

VLM_METRICS = [
    ("facing_relationships", "Facing Relationships", "higher is better"),
    ("grouping_coherence", "Grouping Coherence", "higher is better"),
    ("compositional_harmony", "Compositional Harmony", "higher is better"),
]


def main():
    parser = argparse.ArgumentParser(description="Summarize scene quality scores")
    parser.add_argument("--exp-dir", required=True)
    args = parser.parse_args()

    json_scores = load_scores(args.exp_dir, "json_scores_all.json")
    vlm_scores = load_scores(args.exp_dir, "vlm_scores_all.json")

    # Merge by (scene, pack)
    merged = {}
    for entry in json_scores:
        key = (entry["scene"], entry["pack"])
        merged[key] = {"scene": entry["scene"], "pack": entry["pack"], "json": entry.get("json_metrics", {})}

    for entry in vlm_scores:
        key = (entry["scene"], entry["pack"])
        if key not in merged:
            merged[key] = {"scene": entry["scene"], "pack": entry["pack"], "json": {}}
        merged[key]["vlm"] = entry.get("vlm_metrics", {})

    packs = sorted(set(e["pack"] for e in merged.values()))

    # Compute per-pack stats
    pack_stats = {}
    for pack in packs:
        pack_entries = [e for e in merged.values() if e["pack"] == pack]
        stats = {}

        for key, label, _ in JSON_METRICS:
            vals = [e["json"].get(key) for e in pack_entries if e["json"].get(key) is not None]
            stats[key] = avg_std(vals)

        for key, label, _ in VLM_METRICS:
            vals = [e.get("vlm", {}).get(key) for e in pack_entries if e.get("vlm", {}).get(key) is not None]
            stats[key] = avg_std(vals)

        stats["n_scenes"] = len(pack_entries)
        pack_stats[pack] = stats

    # Print summary table
    all_metrics = JSON_METRICS + VLM_METRICS
    header = f"{'Metric':<25}" + "".join(f" {PACK_DISPLAY.get(p, p):>25}" for p in packs)
    print("\n" + "=" * len(header))
    print("SCENE QUALITY COMPARISON")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for key, label, direction in all_metrics:
        row = f"{label:<25}"
        for pack in packs:
            mean, std = pack_stats[pack].get(key, (None, None))
            row += f" {fmt(mean, std):>25}"
        print(row)

    print("-" * len(header))
    row = f"{'Scenes':<25}"
    for pack in packs:
        row += f" {pack_stats[pack]['n_scenes']:>25}"
    print(row)
    print()

    # Save CSV
    csv_path = os.path.join(args.exp_dir, "quality_summary.csv")
    with open(csv_path, "w") as f:
        f.write("Metric,Direction," + ",".join(f"{p}_mean,{p}_std" for p in packs) + "\n")
        for key, label, direction in all_metrics:
            row = f"{label},{direction}"
            for pack in packs:
                mean, std = pack_stats[pack].get(key, (None, None))
                row += f",{mean if mean is not None else ''},{std if std is not None else ''}"
            f.write(row + "\n")
    print(f"Saved CSV: {csv_path}")

    # Save LaTeX
    latex_path = os.path.join(args.exp_dir, "quality_table.tex")
    with open(latex_path, "w") as f:
        ncols = len(packs)
        f.write("\\begin{table}[ht]\n")
        f.write("\\centering\n")
        f.write(f"\\caption{{Scene quality metrics across asset packs (mean $\\pm$ std).}}\n")
        f.write(f"\\label{{tab:scene_quality}}\n")
        f.write("\\begin{tabular}{l" + "c" * ncols + "}\n")
        f.write("\\toprule\n")
        f.write("Metric & " + " & ".join(PACK_DISPLAY.get(p, p) for p in packs) + " \\\\\n")
        f.write("\\midrule\n")

        prev_section = None
        for i, (key, label, direction) in enumerate(all_metrics):
            section = "JSON" if i < len(JSON_METRICS) else "VLM"
            if section != prev_section and prev_section is not None:
                f.write("\\midrule\n")
            prev_section = section

            cells = []
            values_per_pack = {}
            for pack in packs:
                mean, std = pack_stats[pack].get(key, (None, None))
                values_per_pack[pack] = mean
                cells.append(fmt_latex(mean, std))

            # Bold the best value
            best_pack = None
            if all(v is not None for v in values_per_pack.values()):
                if "higher" in direction:
                    best_pack = max(values_per_pack, key=values_per_pack.get)
                else:
                    best_pack = min(values_per_pack, key=values_per_pack.get)

            final_cells = []
            for j, pack in enumerate(packs):
                cell = cells[j]
                if pack == best_pack and cell != "N/A":
                    cell = "\\textbf{" + cell + "}"
                final_cells.append(cell)

            f.write(f"{label} & " + " & ".join(final_cells) + " \\\\\n")

        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    print(f"Saved LaTeX: {latex_path}")


if __name__ == "__main__":
    main()
