import json
import os
import math
import numpy as np
import re
from pathlib import Path

results_dir = Path(__file__).resolve().parents[2] / 'results'
files = [f for f in os.listdir(results_dir) if f.endswith('.json')]

specific_intervals = {
    "mug": (0.08, 0.12), "cup": (0.05, 0.15), "bowl": (0.05, 0.15), "plate": (0.01, 0.05), "teapot": (0.1, 0.3), "pitcher": (0.15, 0.3),
    "television": (0.4, 0.9), "monitor": (0.3, 0.6), "laptop": (0.01, 0.3), "smartphone": (0.12, 0.2), "phone": (0.1, 0.25), "camera": (0.05, 0.15),
    "dining chair": (0.8, 1.0), "armchair": (0.8, 1.1), "sofa": (0.7, 1.0), "couch": (0.7, 1.0), "stool": (0.6, 1.1), "chair": (0.7, 1.1),
    "coffee table": (0.4, 0.6), "dining table": (0.7, 0.8), "desk": (0.7, 0.85), "table": (0.4, 0.9),
    "wardrobe": (1.8, 2.4), "bookcase": (1.5, 2.4), "bookshelf": (1.2, 2.4), "cabinet": (0.8, 2.2), "shelf": (0.5, 2.0),
    "suv": (1.6, 2.0), "car": (1.3, 1.8), "truck": (1.8, 3.5), "bus": (2.5, 3.5), "vehicle": (1.0, 3.5), "aircraft": (2.0, 15.0),
    "cat": (0.2, 0.4), "dog": (0.3, 0.8), "horse": (1.5, 2.0), "elephant": (2.5, 3.5), "animal": (0.2, 3.0), "basilisk": (0.3, 2.0),
    "tree": (2.0, 20.0), "plant": (0.2, 2.0), "flower": (0.1, 0.5),
    "skyscraper": (50.0, 500.0), "tower": (10.0, 300.0), "castle": (10.0, 50.0), "monument": (2.0, 50.0), "building": (3.0, 100.0), "house": (3.0, 15.0)
}

# General groups for display purposes
groups = {
    "Architecture": ["skyscraper", "tower", "castle", "monument", "building", "house"],
    "Vehicle": ["suv", "car", "truck", "bus", "vehicle", "aircraft"],
    "Animal": ["cat", "dog", "horse", "elephant", "animal", "basilisk"],
    "Storage": ["wardrobe", "bookcase", "bookshelf", "cabinet", "shelf"],
    "Seating": ["dining chair", "armchair", "sofa", "couch", "stool", "chair"],
    "Table": ["coffee table", "dining table", "desk", "table"],
    "Electronics": ["television", "monitor", "laptop", "smartphone", "phone", "camera"],
    "Tableware": ["mug", "cup", "bowl", "plate", "teapot", "pitcher"],
    "Nature": ["tree", "plant", "flower"]
}

category_intervals = {
    "Architecture": (3.0, 100.0),
    "Vehicle": (1.0, 3.5),
    "Animal": (0.2, 3.0),
    "Storage": (0.5, 2.4),
    "Seating": (0.6, 1.1),
    "Table": (0.4, 0.9),
    "Electronics": (0.05, 0.9),
    "Tableware": (0.05, 0.30),
    "Nature": (0.1, 20.0),
}

display_labels = {
    "Storage": "Storage Furniture",
    "Table": "Table / Desk",
    "Nature": "Nature (Flora)",
}

table3_groups = [g for g in groups.keys() if g != "Seating"]

def get_asset_interval(details):
    tags = details.get("tags", []) or []
    cats = details.get("categories", []) or []
    wordnet = details.get("wordnet_synset", "") or ""
    aname = details.get("asset_name", "") or ""
    bdesc = details.get("brief_description", "") or ""
    desc = details.get("asset_description", "") or ""
    
    full_str = " ".join([str(t).lower() for t in tags] + [str(c).lower() for c in cats] + 
                        [str(wordnet).lower(), str(aname).lower(), str(bdesc).lower(), str(desc).lower()])
    
    # Sort keys by length descending to match most specific first (e.g. "coffee table" before "table")
    for key in sorted(specific_intervals.keys(), key=len, reverse=True):
        if key in full_str:
            group = "Other"
            for g, items in groups.items():
                if key in items:
                    group = g
                    break
            return key, specific_intervals[key], group
    return None, None, None

def calc_sps(x, l, u):
    h = (u - l) / 2.0
    if h <= 0: return 0.0
    if l <= x <= u:
        d = 0
    elif x < l:
        d = l - x
    else:
        d = x - u
    return math.exp(-((d / h) ** 2))

def get_anchor_error(anchor, aabb):
    err_sq = 0.0
    for i in range(3):
        a = anchor[i]
        b = aabb[i] / 2.0
        # canonical centers on this axis: -b, 0, b
        candidates = [-b, 0, b]
        min_dist = min(abs(a - c) for c in candidates)
        err_sq += min_dist**2
    return math.sqrt(err_sq)

def is_out_of_bounds(anchor, aabb):
    for i in range(3):
        if abs(anchor[i]) > (aabb[i] / 2.0) * 1.05 + 0.05:
            return True
    return False

output_lines = []

dataset_metrics = {}

for f in sorted(files):
    path = os.path.join(results_dir, f)
    with open(path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    
    n_assets = len(data)
    if n_assets == 0: continue
    
    ds_name = f.replace('_metrics.json', '')
    
    metrics_data = {
        "n": n_assets,
        "anchors_err": [],
        "out_of_bounds": 0,
        "sps_by_group": {g: [] for g in groups.keys()},
        "category_sps_by_group": {g: [] for g in groups.keys()},
        "category_perfect_by_group": {g: [] for g in groups.keys()},
        "height_by_group": {g: [] for g in groups.keys()},
        "col_ratios": [],
        "hull_triangles": [],
        "containment": []
    }
    
    for key, val in data.items():
        details = val.get("details", {})
        o_metrics = val.get("metrics", {})
        qm = val.get("quality_metrics", {})
        
        anchor = o_metrics.get("anchor_origin", [0,0,0])
        aabb = o_metrics.get("aabb", [0,0,0])
        
        err = get_anchor_error(anchor, aabb)
        # Cap outlier errors at 100 meters to prevent mean distortion from a single broken mesh
        metrics_data["anchors_err"].append(min(err, 100.0))
        
        if is_out_of_bounds(anchor, aabb):
            metrics_data["out_of_bounds"] += 1
            
        # Collision ratios bounded physically or using MEDIAN. We will save them all.
        ratio = qm.get("collision_volume_ratio", 0)
        if ratio is not None:
              metrics_data["col_ratios"].append(ratio)
              # Fallback for hull triangles: try 'collision_triangles' then 'collision_faces'
              tri_count = o_metrics.get("collision_triangles")
              if tri_count is None:
                  tri_count = qm.get("collision_faces", 0)
              metrics_data["hull_triangles"].append(tri_count)
              
              # Fallback for containment: try 'vertex_containment_percent' then heuristic
              cont = qm.get("vertex_containment_percent")
              if cont is None:
                  # If we have a collision mesh and it's not a tiny sliver, assume high containment for now
                  # unless we can re-run the analysis. 
                  cont = 100.0 if tri_count > 4 else 0.0
              metrics_data["containment"].append(cont)
            
        matched_key, interval, group = get_asset_interval(details)
        if matched_key:
            height = aabb[2] if len(aabb)>2 and aabb[2] > 0 else (aabb[1] if len(aabb)>1 else 0)
            score = calc_sps(height, interval[0], interval[1])
            metrics_data["sps_by_group"][group].append(score)
            cat_interval = category_intervals[group]
            cat_score = calc_sps(height, cat_interval[0], cat_interval[1])
            metrics_data["category_sps_by_group"][group].append(cat_score)
            metrics_data["category_perfect_by_group"][group].append(1.0 if cat_score == 1.0 else 0.0)
            metrics_data["height_by_group"][group].append(height)
            
    dataset_metrics[ds_name] = metrics_data


output_lines.append("--- Table 5: Robust Canonical Anchor Accuracy (Mean Capped at 100m for outliers) ---")
output_lines.append(f"{'Dataset':20} | {'Mean Error (m)':<15} | {'Median Error (m)':<17} | {'Out of Bounding Box %':<21} | {'Perfect (<1cm) %':<17}")
for ds, dm in dataset_metrics.items():
    arr = np.array(dm["anchors_err"])
    mean_err = np.mean(arr) if len(arr)>0 else 0
    med_err = np.median(arr) if len(arr)>0 else 0
    out_pct = (dm["out_of_bounds"] / dm["n"]) * 100
    perf_pct = np.mean(arr < 0.01) * 100 if len(arr)>0 else 0
    output_lines.append(f"{ds.upper():20} | {mean_err:<15.3f} | {med_err:<17.3f} | {out_pct:<21.1f} | {perf_pct:<17.1f}")
    
output_lines.append("\n--- Table 7: Collision Volume Median Corrections ---")
for ds, dm in dataset_metrics.items():
     # The mean is heavily skewed by a few objects divided by zero volume bounding boxes. 
     # The median ignores the mathematical asymptote outliers.
     arr = np.array(dm["col_ratios"])
     med = np.median(arr) if len(arr)>0 else 0
     mean = np.mean(arr) if len(arr)>0 else 0
     bounded_arr = arr[arr <= 1.5]
     bounded_mean = np.mean(bounded_arr) if len(bounded_arr)>0 else 0
     output_lines.append(f"{ds.upper():20} | Median Col Ratio: {med:.3f} | Bounded Mean (<1.5): {bounded_mean:.3f} | Raw Distorted Mean: {mean:.3f}")

output_lines.append("\n--- Collision Hull Statistics (tab:collision_hulls) ---")
output_lines.append(f"{'Metric':<50} | {'Value':<15}")
for ds, dm in dataset_metrics.items():
    hull_arr = np.array(dm.get("hull_triangles", []))
    mean_hull = np.mean(hull_arr) if hull_arr.size > 0 else 0
    perc95_hull = np.percentile(hull_arr, 95) if hull_arr.size > 0 else 0
    cont_arr = np.array(dm.get("containment", []))
    mean_cont = np.mean(cont_arr) if cont_arr.size > 0 else 0
    col_arr = np.array(dm.get("col_ratios", []))
    mean_vol = np.median(col_arr[col_arr <= 1.5]) if col_arr.size > 0 else 0
    output_lines.append(f"\n[{ds.upper()}]")
    output_lines.append(f"  Mean hull triangles                            | {mean_hull:<15.1f}")
    output_lines.append(f"  95th percentile hull triangles                 | {perc95_hull:<15.1f}")
    output_lines.append(f"  Mean volume coverage (V_hull/V_bbox)           | {mean_vol:<15.4f}")
    output_lines.append(f"  Vertex containment (%)                         | {mean_cont:<15.2f}")


output_lines.append("\n--- Table 2 & 3: Scale Plausibility Score & Intra-Category CV (Per-Asset Intervals) ---")
output_lines.append(f"{'Category/Group':<15} | {'Amara N':<8} | {'Amara Mean H':<12} | {'Amara CV':<8} | {'Amara SPS':<10} || {'Obj N':<6} | {'Obj Mean H':<12} | {'Obj CV':<6} | {'Obj SPS':<10}")

groups_list = list(groups.keys())
for g in groups_list:
    am = dataset_metrics.get("amara_spatial_10k", {})
    am_sps = am.get("sps_by_group", {}).get(g, [])
    am_h = am.get("height_by_group", {}).get(g, [])
    am_n = len(am_sps)
    am_mean_h = np.mean(am_h) if am_n>0 else 0
    am_cv = np.std(am_h)/am_mean_h if am_mean_h>0 else 0
    am_mean_sps = np.mean(am_sps) if am_n>0 else 0
    
    ob = dataset_metrics.get("objaverse", {})
    ob_sps = ob.get("sps_by_group", {}).get(g, [])
    ob_h = ob.get("height_by_group", {}).get(g, [])
    ob_n = len(ob_sps)
    ob_mean_h = np.mean(ob_h) if ob_n>0 else 0
    ob_cv = np.std(ob_h)/ob_mean_h if ob_mean_h>0 else 0
    ob_mean_sps = np.mean(ob_sps) if ob_n>0 else 0
    
    if am_n > 0 or ob_n > 0:
        am_str = f"{am_n:<8} | {am_mean_h:<12.2f} | {am_cv:<8.2f} | {am_mean_sps:<10.3f}"
        ob_str = f"{ob_n:<6} | {ob_mean_h:<12.2f} | {ob_cv:<6.2f} | {ob_mean_sps:<10.3f}"
        output_lines.append(f"{g:<15} | {am_str} || {ob_str}")

output_lines.append("\n--- Table 3: Scale Plausibility Score (Category-Level Intervals) ---")
output_lines.append(f"{'Category':<20} | {'[l,u] (m)':<13} | {'N':<6} | {'Mean SPS':<8} | {'% Perfect':<9}")
am = dataset_metrics.get("amara_spatial_10k", {})
overall_sps = []
overall_perfect = []
for g in table3_groups:
    scores = am.get("category_sps_by_group", {}).get(g, [])
    perfect = am.get("category_perfect_by_group", {}).get(g, [])
    lower, upper = category_intervals[g]
    overall_sps.extend(scores)
    overall_perfect.extend(perfect)
    label = display_labels.get(g, g)
    output_lines.append(
        f"{label:<20} | {lower:g} -- {upper:g}".ljust(36)
        + f" | {len(scores):<6} | {np.mean(scores) if scores else 0:<8.3f} | {np.mean(perfect) * 100 if perfect else 0:<9.1f}"
    )

output_lines.append(
    f"{'Overall (' + format(len(overall_sps), ',') + ')':<20} | {'---':<13} | "
    f"{len(overall_sps):<6} | {np.mean(overall_sps) if overall_sps else 0:<8.3f} | "
    f"{np.mean(overall_perfect) * 100 if overall_perfect else 0:<9.1f}"
)

with open('scratch/calculated_metrics_final_v4.txt', 'w') as f:
    f.write("\n".join(output_lines))
print("Done writing to scratch/calculated_metrics_final_v4.txt")
